"""Semantic segmentation: every pixel gets one of 3 classes (0 = pet, 1 = background, 2 = border).

Data: the 256 x 256 cached images and trimaps. Network: U-Net with an ImageNet-pretrained
ResNet-34 encoder (segmentation_models_pytorch). Loss: pixel-wise cross-entropy.
The training and evaluation loops are ours.
"""
import math

import numpy as np
import segmentation_models_pytorch as smp
import torch
import torch.nn as nn

from . import config
from .classify import normalise
from .common import Timer, n_params, save_json, seg_rows, seg_scores, size_mb

CLASSES = ("pet", "background", "border")


class SegBatches:
    """Image + mask mini-batches of one split, kept on the GPU (TRAIN images 577 MB, masks 192 MB)."""

    def __init__(self, split, train, batch_size, seed=config.SEED):
        rows = seg_rows(split)                                       # images with a real pet mask
        self.images = torch.from_numpy(np.load(config.CACHE_DIR / "images_256.npy", mmap_mode="r")[rows]).cuda()
        self.masks = torch.from_numpy(np.load(config.CACHE_DIR / "trimaps_256.npy", mmap_mode="r")[rows]).cuda()
        self.train, self.bs = train, batch_size
        self.gen = torch.Generator(device="cuda").manual_seed(seed)

    def __len__(self):
        n = len(self.masks)
        return n // self.bs if self.train else math.ceil(n / self.bs)

    def __iter__(self):
        n = len(self.masks)
        order = torch.randperm(n, device="cuda", generator=self.gen) if self.train else torch.arange(n, device="cuda")
        for b in range(len(self)):
            idx = order[b * self.bs:(b + 1) * self.bs]
            x, y = self.images[idx], self.masks[idx].long()
            if self.train:
                x, y = self.augment(x, y)
            yield normalise(x), y

    def augment(self, x, y):
        """The SAME random crop and flip for an image and its mask; colour changes for the image only.

        The image is resampled with bilinear interpolation, the mask with nearest-neighbour so
        every mask pixel stays a valid class id (0, 1 or 2).
        """
        n, dev, g = len(x), x.device, self.gen
        u = lambda lo, hi: lo + (hi - lo) * torch.rand(n, device=dev, generator=g)
        s = u(0.75, 1.0)                                            # keep 56-100 % of the area
        flip = torch.where(torch.rand(n, device=dev, generator=g) < 0.5, -1.0, 1.0)
        theta = torch.zeros(n, 2, 3, device=dev)
        theta[:, 0, 0], theta[:, 1, 1] = s * flip, s
        theta[:, 0, 2], theta[:, 1, 2] = u(-1, 1) * (1 - s), u(-1, 1) * (1 - s)
        img = x.permute(0, 3, 1, 2).float()
        grid = nn.functional.affine_grid(theta, list(img.shape), align_corners=False)
        img = nn.functional.grid_sample(img, grid, mode="bilinear", align_corners=False)
        msk = nn.functional.grid_sample(y.unsqueeze(1).float(), grid, mode="nearest", align_corners=False)
        img = img * u(0.8, 1.2).view(-1, 1, 1, 1)                  # brightness
        return img.clamp(0, 255).permute(0, 2, 3, 1), msk.squeeze(1).long()


def build_unet(pretrained=True):
    return smp.Unet("resnet34", encoder_weights="imagenet" if pretrained else None, classes=len(CLASSES))


@torch.no_grad()
def pixel_confusion(model, data, keep_masks=False):
    """3 x 3 pixel confusion matrix over a whole split (row = true class, column = predicted)."""
    model.eval()
    conf = torch.zeros(3, 3, dtype=torch.int64, device="cuda")
    kept = []
    for x, y in data:
        with torch.autocast("cuda", dtype=torch.float16):
            pred = model(x).argmax(1)
        conf += torch.bincount((3 * y + pred).flatten(), minlength=9).view(3, 3)
        if keep_masks:
            kept.append(pred.to(torch.uint8).cpu())
    return conf.cpu().numpy(), (torch.cat(kept).numpy() if keep_masks else None)


def train_semantic(run, lr, epochs=20, patience=5, batch_size=16, weight_decay=1e-4, seed=config.SEED):
    """Train on TRAIN, keep the epoch with the best VAL mean IoU. Returns the log dict."""
    settings = {k: v for k, v in locals().items()}
    config.seed_everything(seed)
    config.ensure_dirs()
    model = build_unet().cuda()
    train_dl, val_dl = SegBatches("train", True, batch_size, seed), SegBatches("val", False, 32)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * len(train_dl))
    loss_fn = nn.CrossEntropyLoss()                                 # averaged over every pixel
    scaler = torch.amp.GradScaler("cuda")
    history, best, bad, train_seconds = [], -1.0, 0, 0.0
    for epoch in range(epochs):
        with Timer() as t:
            model.train()
            loss_sum, seen = 0.0, 0
            for x, y in train_dl:
                with torch.autocast("cuda", dtype=torch.float16):
                    loss = loss_fn(model(x), y)
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                sched.step()
                loss_sum, seen = loss_sum + loss.item() * len(y), seen + len(y)
        train_seconds += t.seconds
        conf, _ = pixel_confusion(model, val_dl)
        sc = seg_scores(conf)
        history.append(dict(epoch=epoch + 1, train_loss=loss_sum / seen, val_miou=sc["miou"],
                            val_pixel_acc=sc["pixel_acc"], seconds=t.seconds))
        print(f"{run} epoch {epoch + 1}: loss {loss_sum / seen:.3f} val mIoU {sc['miou']:.3f} ({t.seconds:.0f}s)", flush=True)
        if sc["miou"] > best:
            best, bad = sc["miou"], 0
            torch.save(model.state_dict(), config.CKPT_DIR / f"{run}.pt")
        else:
            bad += 1
            if bad >= patience:
                break
    total, _ = n_params(model)
    log = dict(run=run, settings=settings, history=history, best_val_miou=best,
               best_epoch=max(history, key=lambda h: h["val_miou"])["epoch"], train_seconds=train_seconds,
               params=total, size_mb=size_mb(model), peak_gpu_mb=torch.cuda.max_memory_allocated() / 2**20)
    save_json(log, config.LOGS_DIR / f"{run}.json")
    del model, opt
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    return log


def load_unet(run):
    model = build_unet(pretrained=False)
    model.load_state_dict(torch.load(config.CKPT_DIR / f"{run}.pt", map_location="cpu"))
    return model.cuda().eval()
