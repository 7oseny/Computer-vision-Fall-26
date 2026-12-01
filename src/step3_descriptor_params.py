"""Step 3: choose the descriptor settings on VAL, one setting at a time. Starting from the defaults,
change one setting, re-extract only that family with the chosen preprocessing and score it with 1-NN.
The best VAL accuracy wins (ties keep the default)."""
import pandas as pd

from common import TAB, accuracy, images, knn, labels, read_json, write_json
from descriptors import DEFAULTS
from step2_preprocessing import features

SWEEP = [  # (family scored, setting(s), values tried)
    ("colour", "rgb_bins", [8, 16, 32]),
    ("colour", "hue_bins", [12, 18, 36]),
    ("lbp", ("lbp_P", "lbp_R"), [(8, 1.0), (16, 2.0), (24, 3.0)]),
    ("lbp", "lbp_grid", [1, 2, 4]),
    ("glcm", "glcm_levels", [16, 32, 64]),
    ("glcm", "glcm_distances", [(1,), (1, 2, 4), (1, 2, 4, 8)]),
    ("glcm", "glcm_angles", [(0,), (0, 90), (0, 45, 90, 135)]),
    ("hog", "hog_cell", [8, 16, 32]),
    ("hog", "hog_block", [1, 2, 3]),
    ("hog", "hog_bins", [6, 9, 12]),
    ("hog_pooled", "hog_pool", [2, 4, 8]),
]

cfg = read_json("final_preprocessing.json")["config"]
tr, va, y_tr, y_va = images("train"), images("val"), labels("train"), labels("val")
chosen, rows = {}, []
for family, keys, values in SWEEP:
    keys = keys if isinstance(keys, tuple) else (keys,)
    results = []
    for v in values:
        vals = v if len(keys) == 2 else (v,)
        p = {**DEFAULTS, **dict(zip(keys, vals))}
        if p["hog_pool"] > cfg["size"] // p["hog_cell"]:              # more pooling regions than cells
            continue
        (a, _), (b, _) = features(tr, cfg, p, (family,)), features(va, cfg, p, (family,))
        acc, is_default = accuracy(y_va, knn(a[family], y_tr, b[family])), all(DEFAULTS[k] == x for k, x in zip(keys, vals))
        results.append((acc, is_default, vals))
        rows.append({"family": family, "parameter": "/".join(keys), "value": str(v), "is_default": is_default,
                     "n_features": a[family].shape[1], "val_acc_1nn": acc})
        print(rows[-1])
    chosen.update(zip(keys, max(results, key=lambda r: (r[0], r[1]))[2]))
pd.DataFrame(rows).to_csv(TAB / "table_descriptor_params.csv", index=False)
final = {**DEFAULTS, **chosen}
final["hog_pool"] = min(final["hog_pool"], cfg["size"] // final["hog_cell"])
write_json("final_descriptor_params.json", final)
print("FINAL:", final)
