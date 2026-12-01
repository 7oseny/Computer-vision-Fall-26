"""Step 2 (Table 1.1): one preprocessing change at a time, scored by 1-NN (Euclidean) on VAL with the
handcrafted descriptors fixed at their defaults. Then a greedy pass from the best size keeps a filter /
contrast / normalisation step only if it raises VAL accuracy. TEST is not used."""
import time

import numpy as np
import pandas as pd

from common import TAB, accuracy, images, knn, labels, write_json
from descriptors import DEFAULTS, FAMILIES, extract
from preprocessing import label, preprocess


def features(imgs, cfg, p=DEFAULTS, families=FAMILIES):
    """{family: (n_images, n_features)} after preprocessing, and seconds per image."""
    t0 = time.perf_counter()
    rows = [extract(preprocess(im, cfg), p, families) for im in imgs]
    return {f: np.stack([r[f] for r in rows]).astype(np.float32) for f in families}, (time.perf_counter() - t0) / len(imgs)


if __name__ == "__main__":
    tr, va, y_tr, y_va = images("train"), images("val"), labels("train"), labels("val")

    def evaluate(cfg):
        (a, t_a), (b, t_b) = features(tr, cfg), features(va, cfg)
        allf = lambda m: np.concatenate([m[f] for f in FAMILIES], axis=1)   # noqa: E731
        row = {"config": label(cfg), **cfg, "n_features": allf(a).shape[1],
               "val_acc_1nn": accuracy(y_va, knn(allf(a), y_tr, allf(b)))}
        row.update({f"val_acc_{f}": accuracy(y_va, knn(a[f], y_tr, b[f])) for f in FAMILIES})
        row["ms_per_image"] = 1000 * (t_a * len(tr) + t_b * len(va)) / (len(tr) + len(va))
        print(f"{row['config']:45s} VAL 1-NN acc {row['val_acc_1nn']:.4f}")
        return row

    base = dict(size=128, filter=None, contrast=None, normalize=False)
    changes = [("baseline", {})] + [("filter", {"filter": f}) for f in ("mean", "gaussian", "median")] \
        + [("contrast", {"contrast": c}) for c in ("equalize", "stretch")] + [("normalisation", {"normalize": True})] \
        + [("resize", {"size": s}) for s in (96, 64)]
    table = pd.DataFrame([{"step_changed": step, **evaluate({**base, **change})} for step, change in changes])
    table["delta_vs_baseline"] = table.val_acc_1nn - table.val_acc_1nn[0]
    table.to_csv(TAB / "table_1_1_preprocessing.csv", index=False)

    done = {r.config: r.val_acc_1nn for r in table.itertuples()}
    best = lambda step: table.loc[table[table.step_changed == step].val_acc_1nn.idxmax()]  # noqa: E731
    size = int(best("resize")["size"]) if best("resize").val_acc_1nn > table.val_acc_1nn[0] else 128
    cfg = {**base, "size": size}
    acc = done.get(label(cfg)) or evaluate(cfg)["val_acc_1nn"]
    greedy = [{"stage": "start (best size)", "config": label(cfg), "val_acc_1nn": acc, "kept": True}]
    for step, key in [("filter", "filter"), ("contrast", "contrast"), ("normalisation", "normalize")]:
        value = best(step)[key]
        cand = {**cfg, key: bool(value) if key == "normalize" else value}
        cand_acc = done.get(label(cand)) or evaluate(cand)["val_acc_1nn"]
        done[label(cand)] = cand_acc
        greedy.append({"stage": f"add best {step}", "config": label(cand), "val_acc_1nn": cand_acc, "kept": cand_acc > acc})
        if cand_acc > acc:
            cfg, acc = cand, cand_acc
    pd.DataFrame(greedy).to_csv(TAB / "table_1_1b_greedy.csv", index=False)
    write_json("final_preprocessing.json", {"config": cfg, "label": label(cfg), "val_acc_1nn": acc,
                                            "baseline_val_acc_1nn": table.val_acc_1nn[0]})
    print("FINAL:", label(cfg), acc)
