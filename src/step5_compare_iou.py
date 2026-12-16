"""Step 5: pet IoU of the semantic model vs Mask R-CNN on the same TEST images (3,662 with a real pet mask).

One fixed rule for both models (decided before looking at TEST):
  * ground truth pet = trimap pet pixels; trimap border pixels are ignored (they are neither
    clearly pet nor clearly background, and the two models treat them differently);
  * semantic prediction: a pixel is pet if the U-Net calls it pet OR border (Mask R-CNN was
    trained with border counted as pet, so this keeps the comparison fair);
  * Mask R-CNN prediction: union of the detections with score >= 0.5, mask probability >= 0.5;
  * IoU per image = |pred AND gt| / |pred OR gt| over the non-border pixels.
We report the mean of the per-image IoUs and the pooled IoU (all pixels of all images counted together).

Output: results/tables/pet_iou_comparison.csv, results/preds/pet_iou_per_image.csv
"""
import numpy as np
import pandas as pd

from . import config
from .common import load_splits, save_table, seg_rows


def pet_iou(pred, gt, valid):
    inter = (pred & gt & valid).sum((1, 2))
    union = ((pred | gt) & valid).sum((1, 2))
    return inter, union


def main():
    rows = seg_rows("test")                     # the TEST images with a real pet mask, in the order of the saved masks
    names = load_splits()["test"].set_index("cache_index").loc[rows, "image"].to_numpy()
    tri = np.load(config.CACHE_DIR / "trimaps_256.npy", mmap_mode="r")[rows]
    gt, valid = tri == 0, tri != 2
    sem = np.load(config.PREDS_DIR / "semantic_test_masks.npy")
    preds = {"U-Net (semantic)": (sem == 0) | (sem == 2),
             "Mask R-CNN (instance)": np.load(config.PREDS_DIR / "instance_test_masks.npy").astype(bool)}
    out, per_image = [], {"image": names}
    for name, p in preds.items():
        inter, union = pet_iou(p, gt, valid)
        iou = inter / np.maximum(union, 1)
        per_image[name] = iou
        out.append(dict(model=name, images=len(iou), mean_iou=float(iou.mean()), median_iou=float(np.median(iou)),
                         pooled_iou=float(inter.sum() / union.sum()), images_iou_below_0_5=int((iou < 0.5).sum())))
    df = pd.DataFrame(per_image)
    a, b = df.columns[1], df.columns[2]
    out.append(dict(model="U-Net better on (images)", images=int((df[a] > df[b]).sum())))
    out.append(dict(model="Mask R-CNN better on (images)", images=int((df[b] > df[a]).sum())))
    save_table(out, "pet_iou_comparison")
    df.to_csv(config.PREDS_DIR / "pet_iou_per_image.csv", index=False)
    print(pd.DataFrame(out).to_string(index=False))


if __name__ == "__main__":
    main()
