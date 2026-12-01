"""Step 5 (Tables 1.2, 1.3): for every feature set, 1-NN (Euclidean) on VAL and TEST, the K-NN grid on VAL
(K in {3, 5, 9, 15} x Euclidean / cosine), and the best VAL setting evaluated once on TEST.
Also the leakage check: how often is a correct 1-NN answer a near-duplicate 'sibling' photo
(image number within 3) of the query in TRAIN?"""
import json
import time

import numpy as np
import pandas as pd

from common import (FEAT, RES, SPLIT_NAMES, TAB, accuracy, confusion, distances, knn, load_features, load_splits,
                    macro_f1, standardise, vote, write_json)

FEATURE_SETS = [("Colour", "handcrafted", "colour"), ("LBP", "handcrafted", "lbp"), ("GLCM", "handcrafted", "glcm"),
                ("HOG", "handcrafted", "hog"), ("Pooled HOG", "handcrafted", "hog_pooled"),
                ("All handcrafted", "handcrafted", None), ("Backbone (Swin-T)", "backbone", None),
                ("BoVW (SIFT)", "bovw", None), ("ALL", None, None)]


def feature_set(method, family):
    """{split: X} with the ALL columns of one method / family (None = any), and {split: y}."""
    cols = [c["index"] for c in json.loads((FEAT / "feature_dictionary.json").read_text())["columns"]
            if method in (None, c["method"]) and family in (None, c["family"])]
    return {s: load_features("all", s)[0][:, cols] for s in SPLIT_NAMES}, {s: load_features("all", s)[1] for s in SPLIT_NAMES}


def grid_search(X, y):
    """VAL accuracy / macro-F1 for every (K, distance); one distance matrix per distance, reused for every K."""
    Xt, Xv = standardise(X["train"], X["val"])
    out = []
    for metric in ("euclidean", "cosine"):
        D = distances(Xv, Xt, metric)
        for k in (3, 5, 9, 15):
            p = vote(D, y["train"], k)
            out.append({"K": k, "distance": metric, "val_acc": accuracy(y["val"], p), "val_macro_f1": macro_f1(y["val"], p)})
    return out


if __name__ == "__main__":
    t12, t13, chosen = [], [], {}
    for name, method, family in FEATURE_SETS:
        X, y = feature_set(method, family)
        row = {"feature_set": name, "n_features": X["train"].shape[1]}
        for s in ("val", "test"):
            p = knn(X["train"], y["train"], X[s])
            row[f"1nn_{s}_acc"], row[f"1nn_{s}_macro_f1"] = accuracy(y[s], p), macro_f1(y[s], p)
        grid = grid_search(X, y)
        t13 += [{"feature_set": name, **g} for g in grid]
        best = min(grid, key=lambda r: (-r["val_acc"], r["K"], r["distance"] != "euclidean"))   # ties: smaller K, Euclidean
        chosen[name] = {"K": best["K"], "distance": best["distance"]}
        Xt, Xq = standardise(X["train"], X["test"])
        t0 = time.perf_counter()
        p = vote(distances(Xq, Xt, best["distance"]), y["train"], best["K"])
        row.update({"knn_K": best["K"], "knn_distance": best["distance"], "knn_val_acc": best["val_acc"],
                    "knn_val_macro_f1": best["val_macro_f1"], "knn_test_acc": accuracy(y["test"], p),
                    "knn_test_macro_f1": macro_f1(y["test"], p), "knn_predict_ms_per_image": 1000 * (time.perf_counter() - t0) / len(p)})
        np.save(RES / "confusion" / f"{name.split(' (')[0].replace(' ', '_').lower()}_test.npy", confusion(y["test"], p))
        t12.append(row)
        print(f"{name:18s} 1-NN val {row['1nn_val_acc']:.3f} test {row['1nn_test_acc']:.3f} | "
              f"K={best['K']} {best['distance']} val {best['val_acc']:.3f} test {row['knn_test_acc']:.3f}")
    pd.DataFrame(t12).to_csv(TAB / "table_1_2_feature_sets.csv", index=False)
    pd.DataFrame(t13).to_csv(TAB / "table_1_3_knn_grid.csv", index=False)
    write_json("chosen_knn_settings.json", chosen)

    num = {s: df.image.str.rsplit("_", n=1).str[1].astype(int).to_numpy() for s, df in load_splits().items()}
    rows = []
    for name, method, family in [FEATURE_SETS[0], FEATURE_SETS[5], FEATURE_SETS[6]]:
        X, y = feature_set(method, family)
        Xt, Xv, Xs = standardise(X["train"], X["val"], X["test"])
        for s, Xq in (("val", Xv), ("test", Xs)):
            nn = distances(Xq, Xt).argmin(axis=1)
            correct = y["train"][nn] == y[s]
            sibling = correct & (np.abs(num["train"][nn] - num[s]) <= 3)
            rows.append({"split_tag": "grouped30", "feature_set": name, "evaluated_on": s, "1nn_acc": correct.mean(),
                         "correct_via_sibling_within_3": sibling.mean(), "correct_without_sibling": (correct & ~sibling).mean()})
    pd.DataFrame(rows).to_csv(TAB / "split_check_grouped30.csv", index=False)
    print(pd.DataFrame(rows).round(4).to_string())
