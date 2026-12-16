"""Breed classification: dataset, the three fine-tuned networks, and our training / evaluation loops."""
import math

import numpy as np
import timm
import torch
import torch.nn as nn
import torchvision

from . import config
from .common import Timer, accuracy, load_json, load_splits, macro_f1, n_params, save_json, size_mb

MODELS = {
    # name: (family, library id) -- one CNN, one transformer, one modern CNN of our choice
    "resnet50": ("CNN", "torchvision resnet50 IMAGENET1K_V2"),
    "swin_tiny": ("transformer", "timm swin_tiny_patch4_window7_224.ms_in1k"),
    "convnext_tiny": ("CNN (transformer-style design)", "timm convnext_tiny.fb_in1k"),
}


# ---------------------------------------------------------------- data
def normalise(x):
    """uint8 N x H x W x 3 -> float N x 3 x H x W, scaled to 0..1 and normalised with the ImageNet mean / std."""
    x = x.permute(0, 3, 1, 2).float() / 255
    mean = torch.tensor(config.MEAN, device=x.device).view(1, 3, 1, 1)
    std = torch.tensor(config.STD, device=x.device).view(1, 3, 1, 1)
    return (x - mean) / std


def augment(x, strength, gen):
    """Random-resized crop + horizontal flip + colour jitter, a different draw for every image.

    x: float N x 3 x H x W in 0..1 (before normalisation). strength 0 = no change, 1 = default.
    The crop keeps 60-100 % of the area (strength 1) with aspect ratio 3/4 to 4/3, then is
    stretched back to H x W. Done on the GPU for the whole batch at once.
    """
    n, dev = len(x), x.device
    u = lambda lo, hi: lo + (hi - lo) * torch.rand(n, device=dev, generator=gen)
    area = u(max(0.2, 1 - 0.4 * strength), 1.0)
    ratio = torch.exp(u(math.log(3 / 4), math.log(4 / 3)))
    w, h = (area * ratio).sqrt().clamp(max=1), (area / ratio).sqrt().clamp(max=1)  # crop size, as a fraction
    flip = torch.where(torch.rand(n, device=dev, generator=gen) < 0.5, -1.0, 1.0)
    theta = torch.zeros(n, 2, 3, device=dev)
    theta[:, 0, 0], theta[:, 1, 1] = w * flip, h
    theta[:, 0, 2], theta[:, 1, 2] = u(-1, 1) * (1 - w), u(-1, 1) * (1 - h)            # crop centre
    grid = nn.functional.affine_grid(theta, list(x.shape), align_corners=False)
    x = nn.functional.grid_sample(x, grid, mode="bilinear", align_corners=False)
    j = 0.2 * strength
    grey = (0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2]).unsqueeze(1)
    x = x * u(1 - j, 1 + j).view(-1, 1, 1, 1)                                             # brightness
    x = (x - grey.mean((2, 3), keepdim=True)) * u(1 - j, 1 + j).view(-1, 1, 1, 1) + grey.mean((2, 3), keepdim=True)  # contrast
    x = grey + (x - grey) * u(1 - j, 1 + j).view(-1, 1, 1, 1)                             # saturation
    return x.clamp(0, 1)


class Batches:
    """Mini-batches of one split. The whole split is kept on the GPU as uint8 (TRAIN = 442 MB),
    so there is no loader process: each batch is sliced, augmented and normalised on the GPU."""

    def __init__(self, split, train, batch_size, aug_strength=1.0, seed=config.SEED):
        df = load_splits()[split]
        cache = np.load(config.CACHE_DIR / "images_224.npy", mmap_mode="r")
        self.images = torch.from_numpy(cache[np.sort(df.cache_index.to_numpy())]).cuda()
        assert (np.diff(df.cache_index.to_numpy()) == 1).all()   # each split is one contiguous block
        self.labels = torch.from_numpy(df.class_id.to_numpy()).cuda()
        self.train, self.bs, self.strength = train, batch_size, aug_strength
        self.gen = torch.Generator(device="cuda").manual_seed(seed)

    def __len__(self):
        n = len(self.labels)
        return n // self.bs if self.train else math.ceil(n / self.bs)   # TRAIN drops the last partial batch

    def __iter__(self):
        n = len(self.labels)
        order = torch.randperm(n, device="cuda", generator=self.gen) if self.train else torch.arange(n, device="cuda")
        for b in range(len(self)):
            idx = order[b * self.bs:(b + 1) * self.bs]
            x = self.images[idx]
            if self.train and self.strength > 0:
                x = augment(x.permute(0, 3, 1, 2).float() / 255, self.strength, self.gen)
                x = (x.permute(0, 2, 3, 1) * 255)              # back to N x H x W x 3 so normalise() applies
            yield normalise(x), self.labels[idx]


def loader(split, train, batch_size, aug_strength=1.0, seed=config.SEED):
    return Batches(split, train, batch_size, aug_strength, seed)


# ---------------------------------------------------------------- networks
def build_model(name: str, frozen_stages: int = 1, dropout: float = 0.0, pretrained: bool = True):
    """Pretrained network with a new 37-way head. The stem and the first `frozen_stages` stages are frozen.

    Early stages detect edges and textures that are useful for any photo, so they can stay
    as ImageNet learned them; later stages and the new head are fine-tuned for breeds.
    """
    if name == "resnet50":
        w = torchvision.models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        m = torchvision.models.resnet50(weights=w)
        m.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(m.fc.in_features, config.N_CLASSES))
        stem, stages = [m.conv1, m.bn1], [m.layer1, m.layer2, m.layer3, m.layer4]
    elif name == "swin_tiny":
        m = timm.create_model("swin_tiny_patch4_window7_224.ms_in1k", pretrained=pretrained,
                              num_classes=config.N_CLASSES, drop_rate=dropout)
        stem, stages = [m.patch_embed], list(m.layers)
    elif name == "convnext_tiny":
        m = timm.create_model("convnext_tiny.fb_in1k", pretrained=pretrained,
                              num_classes=config.N_CLASSES, drop_rate=dropout)
        stem, stages = [m.stem], list(m.stages)
    else:
        raise ValueError(name)
    frozen = (stem + stages[:frozen_stages]) if frozen_stages > 0 else []
    for module in frozen:
        for p in module.parameters():
            p.requires_grad = False
    m.frozen_modules = frozen
    return m


def set_train_mode(model):
    """Train mode, but frozen parts stay in eval mode so their BatchNorm statistics do not drift."""
    model.train()
    for module in model.frozen_modules:
        module.eval()


# ---------------------------------------------------------------- loops (written by us)
def warmup_cosine(step, total, warmup):
    """Learning-rate multiplier: linear rise for `warmup` steps, then half a cosine down to 0."""
    if step < warmup:
        return (step + 1) / warmup
    return 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, total - warmup)))


@torch.no_grad()
def predict(model, data):
    """Logits for every image of a loader, plus the true labels."""
    model.eval()
    out, ys = [], []
    for x, y in data:
        with torch.autocast("cuda", dtype=torch.float16):
            out.append(model(x.cuda(non_blocking=True)).float().cpu())
        ys.append(y.cpu())
    return torch.cat(out), torch.cat(ys)


def train_classifier(run: str, model_name: str, lr: float, epochs: int, patience: int, batch_size: int,
                     weight_decay: float, label_smoothing: float, warmup_epochs: float, aug_strength: float,
                     dropout: float, frozen_stages: int = 1, optimizer: str = "AdamW", seed: int = config.SEED):
    """Fine-tune one network on TRAIN, keep the epoch with the best VAL accuracy. Returns the log dict."""
    settings = {k: v for k, v in locals().items()}
    config.seed_everything(seed)
    config.ensure_dirs()
    model = build_model(model_name, frozen_stages, dropout).cuda()
    train_dl = loader("train", True, batch_size, aug_strength, seed)
    val_dl = loader("val", False, 64)

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    total_steps = epochs * len(train_dl)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: warmup_cosine(s, total_steps, int(warmup_epochs * len(train_dl))))
    loss_fn = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    scaler = torch.amp.GradScaler("cuda")                 # mixed precision: float16 maths, float32 weights

    history, best, bad_epochs, train_seconds = [], -1.0, 0, 0.0
    ckpt = config.CKPT_DIR / f"{run}.pt"
    for epoch in range(epochs):
        with Timer() as t:
            set_train_mode(model)
            seen, loss_sum, correct = 0, 0.0, 0
            for x, y in train_dl:
                x, y = x.cuda(non_blocking=True), y.cuda(non_blocking=True)
                with torch.autocast("cuda", dtype=torch.float16):
                    logits = model(x)
                    loss = loss_fn(logits, y)
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()             # backpropagation: gradient of the loss for every weight
                scaler.step(opt)                          # AdamW update of the trainable weights
                scaler.update()
                sched.step()
                seen += len(y)
                loss_sum += loss.item() * len(y)
                correct += (logits.argmax(1) == y).sum().item()
        train_seconds += t.seconds
        logits, ys = predict(model, val_dl)
        val_loss = nn.functional.cross_entropy(logits, ys).item()
        val_acc = accuracy(ys, logits.argmax(1))
        history.append(dict(epoch=epoch + 1, train_loss=loss_sum / seen, train_acc=correct / seen,
                            val_loss=val_loss, val_acc=val_acc, seconds=t.seconds))
        print(f"{run} epoch {epoch + 1}: train acc {correct / seen:.3f} val acc {val_acc:.3f} ({t.seconds:.0f}s)", flush=True)
        if val_acc > best:                                # early stopping on VAL accuracy
            best, bad_epochs = val_acc, 0
            torch.save(model.state_dict(), ckpt)
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break
    total, trainable = n_params(model)
    log = dict(run=run, settings=settings, history=history, best_val_acc=best,
               best_epoch=max(history, key=lambda h: h["val_acc"])["epoch"], train_seconds=train_seconds,
               params=total, trainable_params=trainable, size_mb=size_mb(model),
               peak_gpu_mb=torch.cuda.max_memory_allocated() / 2**20)
    save_json(log, config.LOGS_DIR / f"{run}.json")
    del model, opt
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    return log


def load_trained(run: str):
    """Rebuild a finished run's network and load its best-on-VAL weights."""
    s = load_json(config.LOGS_DIR / f"{run}.json")["settings"]
    model = build_model(s["model_name"], s["frozen_stages"], s["dropout"], pretrained=False)
    model.load_state_dict(torch.load(config.CKPT_DIR / f"{run}.pt", map_location="cpu"))
    return model.cuda().eval()


def evaluate(run: str, split: str) -> dict:
    """Accuracy, macro-F1 and predictions of a finished run on one split."""
    model = load_trained(run)
    logits, ys = predict(model, loader(split, False, 64))
    pred = logits.argmax(1).numpy()
    return dict(acc=accuracy(ys, pred), macro_f1=macro_f1(ys.numpy(), pred), pred=pred, true=ys.numpy())


@torch.no_grad()
def inference_ms(model, size=config.CLS_SIZE, batch=32, reps=10) -> float:
    """GPU time per image for a batch of 32, after a warm-up (the first calls are slow)."""
    model.eval()
    x = torch.randn(batch, 3, size, size, device="cuda")
    for _ in range(3):
        with torch.autocast("cuda", dtype=torch.float16):
            model(x)
    with Timer() as t:
        for _ in range(reps):
            with torch.autocast("cuda", dtype=torch.float16):
                model(x)
    return 1000 * t.seconds / (reps * batch)
