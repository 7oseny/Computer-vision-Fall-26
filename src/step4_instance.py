"""Step 4: fine-tune Mask R-CNN for one class (pet) and report box / mask AP on VAL and TEST.

We try 2 learning rates (epochs chosen by early stopping on VAL mask AP@[0.50:0.95]) and keep
the better trial on VAL. The final model is then evaluated once on VAL and TEST.

Output: results/tables/instance_trials.csv, results/tables/instance_final.csv,
results/preds/instance_test_masks.npy: one binary pet mask per TEST image, the union of the
detections with score >= 0.5 (mask probability >= 0.5), used for the pet-IoU comparison.
"""
import json

import numpy as np
import torch

from . import config
from .common import save_json, save_table
from .instance import InstanceData, coco_ap, detect, inference_ms, load_maskrcnn, train_maskrcnn

LEARNING_RATES = [0.005, 0.02]

def main():
    rows = []
    for t, lr in enumerate(LEARNING_RATES, 1):
        run = f"maskrcnn_t{t}"
        path = config.LOGS_DIR / f"{run}.json"
        log = json.loads(path.read_text()) if path.exists() else train_maskrcnn(run, lr)
        h = max(log["history"], key=lambda r: r["val_mask_ap"])
        rows.append(dict(model="Mask R-CNN (ResNet-50 FPN v2)", trial=t, run=run, lr=lr, best_epoch=log["best_epoch"],
                         epochs_run=len(log["history"]), val_box_ap=h["val_box_ap"], val_box_ap50=h["val_box_ap50"],
                         val_mask_ap=h["val_mask_ap"], val_mask_ap50=h["val_mask_ap50"],
                         train_seconds=round(log["train_seconds"], 1)))
        save_table(rows, "instance_trials")
    best = max(rows, key=lambda r: r["val_mask_ap"])
    model = load_maskrcnn(best["run"])
    final = []
    for split in ("val", "test"):
        data = InstanceData(split, False, 8)
        dets = detect(model, data)
        ap = coco_ap(dets, data.masks)
        final.append(dict(run=best["run"], split=split.upper(), **ap, inference_ms_per_image=inference_ms(model, data)))
        if split == "test":
            np.save(config.PREDS_DIR / "instance_test_masks.npy", np.stack([d["pet"] for d in dets]))
            torch.save(dets[:40], config.PREDS_DIR / "instance_test_examples.pt")   # boxes/masks for the figures
    save_table(final, "instance_final")
    save_json(dict(chosen=best["run"], lr=best["lr"]), config.LOGS_DIR / "instance_choice.json")
    print(final)


if __name__ == "__main__":
    main()
