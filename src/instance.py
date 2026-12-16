"""Instance segmentation with torchvision's COCO-pretrained Mask R-CNN (one class: pet).

Targets come from the trimap. Our rule: the instance mask is pet + border pixels (the border
is the uncertain outline of the animal, so we count it as part of the animal), and the box is
the tightest box around that mask. Every image has exactly one pet instance.
Inputs are the same 256 x 256 images as the semantic model, and Mask R-CNN's internal
resize is set to 256 so it sees exactly those pixels.
Mask R-CNN's own multi-task loss is used (allowed by the description); the loop is ours.
"""
import math

import numpy as np
import torch
import torchvision
from pycocotools import mask as mask_utils
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor

from . import config
from .common import Timer, n_params, save_json, seg_rows, size_mb


def pet_mask(trimap):
    """Binary instance mask from a 0/1/2 trimap (0 = pet, 1 = background, 2 = border): pet + border."""
    return (trimap != 1).astype(np.uint8)


def box_from_mask(m):
    """[x1, y1, x2, y2] of the smallest box containing every 1-pixel (x2, y2 exclusive)."""
    ys, xs = np.nonzero(m)
    return [float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)]


class InstanceData:
    """Images (as float tensors 0..1) and Mask R-CNN targets for one split, in mini-batches."""

    def __init__(self, split, train, batch_size, seed=config.SEED):
        rows = seg_rows(split)                                       # images with a real pet mask
        self.images = np.load(config.CACHE_DIR / "images_256.npy", mmap_mode="r")[rows]
        self.masks = np.stack([pet_mask(t) for t in np.load(config.CACHE_DIR / "trimaps_256.npy", mmap_mode="r")[rows]])
        self.train, self.bs = train, batch_size
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        n = len(self.masks)
        return n // self.bs if self.train else math.ceil(n / self.bs)

    def __iter__(self):
        n = len(self.masks)
        order = self.rng.permutation(n) if self.train else np.arange(n)
        for b in range(len(self)):
            imgs, targets = [], []
            for i in order[b * self.bs:(b + 1) * self.bs]:
                img, m = self.images[i], self.masks[i]
                if self.train and self.rng.random() < 0.5:          # horizontal flip of image AND mask
                    img, m = img[:, ::-1], m[:, ::-1]
                imgs.append(torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).float().div(255).cuda())
                targets.append({"boxes": torch.tensor([box_from_mask(m)], device="cuda"),
                                "labels": torch.tensor([1], dtype=torch.int64, device="cuda"),   # 0 is background
                                "masks": torch.from_numpy(np.ascontiguousarray(m))[None].cuda()})
            yield imgs, targets


def build_maskrcnn(pretrained=True):
    """COCO-pretrained Mask R-CNN (ResNet-50 + FPN, v2) with new box and mask heads for 2 classes."""
    w = torchvision.models.detection.MaskRCNN_ResNet50_FPN_V2_Weights.COCO_V1 if pretrained else None
    m = torchvision.models.detection.maskrcnn_resnet50_fpn_v2(weights=w, min_size=256, max_size=256)
    m.roi_heads.box_predictor = FastRCNNPredictor(m.roi_heads.box_predictor.cls_score.in_features, 2)
    m.roi_heads.mask_predictor = MaskRCNNPredictor(m.roi_heads.mask_predictor.conv5_mask.in_channels, 256, 2)
    return m


SCORE_THRESHOLD = 0.5      # a detection counts as "pet" in the pet mask if its score is at least this


def encode(m):
    """COCO run-length encoding of a binary mask (a few hundred bytes instead of 64 KB)."""
    r = mask_utils.encode(np.asfortranarray(m.astype(np.uint8)))
    return {**r, "counts": r["counts"].decode()}


@torch.no_grad()
def detect(model, data):
    """Run the model on a split. Per image: boxes, scores, run-length-encoded masks (mask >= 0.5) and
    "pet", the union of the masks of detections scoring >= SCORE_THRESHOLD (used for pet IoU)."""
    model.eval()
    out = []
    for imgs, _ in data:
        with torch.autocast("cuda", dtype=torch.float16):
            res = model(imgs)
        for d in res:
            masks = (d["masks"][:, 0] >= 0.5).cpu().numpy()
            keep = (d["scores"] >= SCORE_THRESHOLD).cpu().numpy()
            pet = masks[keep].any(0) if keep.any() else np.zeros(masks.shape[1:] or (256, 256), bool)
            out.append(dict(boxes=d["boxes"].float().cpu(), scores=d["scores"].float().cpu(),
                            rles=[encode(m) for m in masks], pet=pet.astype(np.uint8)))
    return out


@torch.no_grad()
def inference_ms(model, data, n=8, reps=10):
    """Model-only time per image (GPU, batch of n real images, after 3 warm-up runs), without the
    CPU work of encoding masks for the AP computation."""
    model.eval()
    x = [torch.from_numpy(np.ascontiguousarray(im)).permute(2, 0, 1).float().div(255).cuda() for im in data.images[:n]]
    with torch.autocast("cuda", dtype=torch.float16):
        for _ in range(3):
            model(x)
        with Timer() as t:
            for _ in range(reps):
                model(x)
    return 1000 * t.seconds / (reps * n)


def coco_ap(dets, gt_masks):
    """Box AP and mask AP at IoU 0.50 and averaged over IoU 0.50:0.95 (COCO rules, pycocotools)."""
    images, anns, results = [], [], []
    for i, m in enumerate(gt_masks):
        h, w = m.shape
        images.append({"id": i, "height": h, "width": w})
        x1, y1, x2, y2 = box_from_mask(m)
        anns.append({"id": i + 1, "image_id": i, "category_id": 1, "iscrowd": 0, "area": float(m.sum()),
                     "bbox": [x1, y1, x2 - x1, y2 - y1], "segmentation": encode(m)})
        for b, s, rle in zip(dets[i]["boxes"], dets[i]["scores"], dets[i]["rles"]):
            x1, y1, x2, y2 = b.tolist()
            results.append({"image_id": i, "category_id": 1, "score": float(s), "bbox": [x1, y1, x2 - x1, y2 - y1],
                            "segmentation": rle})
    gt = COCO()
    gt.dataset = {"images": images, "annotations": anns, "categories": [{"id": 1, "name": "pet"}]}
    gt.createIndex()
    scores = {}
    if not results:
        return {k: 0.0 for k in ("box_ap", "box_ap50", "mask_ap", "mask_ap50")}
    dt = gt.loadRes(results)
    for kind, name in (("bbox", "box"), ("segm", "mask")):
        ev = COCOeval(gt, dt, kind)
        ev.evaluate(), ev.accumulate(), ev.summarize()
        scores[f"{name}_ap"], scores[f"{name}_ap50"] = float(ev.stats[0]), float(ev.stats[1])
    return scores


def train_maskrcnn(run, lr, epochs=8, patience=3, batch_size=4, weight_decay=1e-4, seed=config.SEED):
    """SGD with momentum on TRAIN; keep the epoch with the best VAL mask AP@[0.50:0.95]."""
    settings = {k: v for k, v in locals().items()}
    config.seed_everything(seed)
    config.ensure_dirs()
    model = build_maskrcnn().cuda()
    train_dl, val_dl = InstanceData("train", True, batch_size, seed), InstanceData("val", False, 8)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.SGD(params, lr=lr, momentum=0.9, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * len(train_dl))
    scaler = torch.amp.GradScaler("cuda")
    history, best, bad, train_seconds = [], -1.0, 0, 0.0
    for epoch in range(epochs):
        with Timer() as t:
            model.train()
            sums, seen = {}, 0
            for imgs, targets in train_dl:
                with torch.autocast("cuda", dtype=torch.float16):
                    losses = model(imgs, targets)       # dict: classifier, box_reg, mask, objectness, rpn_box_reg
                    loss = sum(losses.values())
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                sched.step()
                for k, v in losses.items():
                    sums[k] = sums.get(k, 0.0) + v.item()
                seen += 1
        train_seconds += t.seconds
        ap = coco_ap(detect(model, val_dl), val_dl.masks)
        history.append(dict(epoch=epoch + 1, train_loss=sum(sums.values()) / seen,
                            **{f"loss_{k}": v / seen for k, v in sums.items()},
                            **{f"val_{k}": v for k, v in ap.items()}, seconds=t.seconds))
        print(f"{run} epoch {epoch + 1}: loss {sum(sums.values()) / seen:.3f} val mask AP {ap['mask_ap']:.3f} "
              f"box AP {ap['box_ap']:.3f} ({t.seconds:.0f}s)", flush=True)
        if ap["mask_ap"] > best:
            best, bad = ap["mask_ap"], 0
            torch.save(model.state_dict(), config.CKPT_DIR / f"{run}.pt")
        else:
            bad += 1
            if bad >= patience:
                break
    total, trainable = n_params(model)
    log = dict(run=run, settings=settings, history=history, best_val_mask_ap=best,
               best_epoch=max(history, key=lambda h: h["val_mask_ap"])["epoch"], train_seconds=train_seconds,
               params=total, trainable_params=trainable, size_mb=size_mb(model),
               peak_gpu_mb=torch.cuda.max_memory_allocated() / 2**20)
    save_json(log, config.LOGS_DIR / f"{run}.json")
    del model, opt
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    return log


def load_maskrcnn(run):
    model = build_maskrcnn(pretrained=False)
    model.load_state_dict(torch.load(config.CKPT_DIR / f"{run}.pt", map_location="cpu"))
    return model.cuda().eval()
