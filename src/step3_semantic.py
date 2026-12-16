"""Step 3: semantic segmentation (pet / background / border) with a U-Net, 256 x 256 inputs.

We try 3 learning rates (epochs chosen by early stopping on VAL mean IoU), keep the trial
with the best VAL mean IoU, then report it once on VAL and TEST.

Output: results/tables/semantic_trials.csv, results/tables/semantic_final.csv,
results/preds/semantic_test_masks.npy (predicted TEST masks, used in step 5 and the figures).
"""
import json

import numpy as np

from . import config
from .classify import inference_ms
from .common import save_json, save_table, seg_scores
from .segment import CLASSES, SegBatches, load_unet, pixel_confusion, train_semantic

LEARNING_RATES = [1e-4, 3e-4, 1e-3]


def main():
    rows = []
    for t, lr in enumerate(LEARNING_RATES, 1):
        run = f"unet_t{t}"
        path = config.LOGS_DIR / f"{run}.json"
        log = json.loads(path.read_text()) if path.exists() else train_semantic(run, lr)
        rows.append(dict(model="U-Net (ResNet-34 encoder)", trial=t, run=run, lr=lr, best_epoch=log["best_epoch"],
                         epochs_run=len(log["history"]), val_miou=log["best_val_miou"],
                         train_seconds=round(log["train_seconds"], 1)))
        save_table(rows, "semantic_trials")
    best = max(rows, key=lambda r: r["val_miou"])
    model = load_unet(best["run"])
    final = []
    for split in ("val", "test"):
        conf, masks = pixel_confusion(model, SegBatches(split, False, 32), keep_masks=(split == "test"))
        sc = seg_scores(conf)
        final.append(dict(run=best["run"], split=split.upper(), miou=sc["miou"], pixel_acc=sc["pixel_acc"],
                          **{f"iou_{c}": sc["iou"][i] for i, c in enumerate(CLASSES)}))
        np.save(config.PREDS_DIR / f"semantic_{split}_confusion.npy", conf)
        if masks is not None:
            np.save(config.PREDS_DIR / "semantic_test_masks.npy", masks)
    ms = inference_ms(model, size=config.SEG_SIZE, batch=16)
    for f in final:
        f["inference_ms_per_image"] = ms
    save_table(final, "semantic_final")
    save_json(dict(chosen=best["run"], lr=best["lr"]), config.LOGS_DIR / "semantic_choice.json")
    print(final)


if __name__ == "__main__":
    main()
