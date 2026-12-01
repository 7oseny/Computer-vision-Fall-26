"""Step 6 (Table 1.4): mRMR on ALL, fitted on TRAIN only, k chosen on VAL from {20, 50, 100}.
Library: mrmr_selection (import name mrmr), mrmr_classif with its defaults:
  relevance  = ANOVA F-statistic of the feature against the breed (relevance='f')
  redundancy = mean absolute Pearson correlation with the features already selected (redundancy='c')
  score      = relevance / redundancy, a RATIO (the 'FCQ' variant), added greedily one feature at a time.
K-NN then uses the ORIGINAL values of the selected columns with the setting chosen for ALL in Table 1.3."""
import importlib.metadata
import json
import time

import pandas as pd
from mrmr import mrmr_classif

from common import FEAT, TAB, PeakRAM, accuracy, knn, load_features, macro_f1, read_json, write_json

cols = json.loads((FEAT / "feature_dictionary.json").read_text())["columns"]
info = {c["name"]: c for c in cols}
X, y = {}, {}
for s in ("train", "val", "test"):
    X[s], y[s] = load_features("all", s)
K, metric = read_json("chosen_knn_settings.json")["ALL"].values()
rows, selected = [], {}
for k in (20, 50, 100):
    t0 = time.perf_counter()
    with PeakRAM() as mem:
        selected[k] = mrmr_classif(X=pd.DataFrame(X["train"], columns=list(info)), y=pd.Series(y["train"]), K=k,
                                   show_progress=False, n_jobs=1)
    row = {"k": k, "knn_K": K, "knn_distance": metric, "selection_seconds": time.perf_counter() - t0, "selection_peak_mb": mem.mb}
    idx = [info[n]["index"] for n in selected[k]]
    for s in ("val", "test"):
        p = knn(X["train"][:, idx], y["train"], X[s][:, idx], K, metric)
        row[f"{s}_acc"], row[f"{s}_macro_f1"] = accuracy(y[s], p), macro_f1(y[s], p)
    row.update({f"selected_{m}": sum(info[n]["method"] == m for n in selected[k]) for m in ("handcrafted", "backbone", "bovw")})
    rows.append(row)
    print(row)
table = pd.DataFrame(rows)
best_k = int(table.sort_values(["val_acc", "k"], ascending=[False, True]).k.iloc[0])
table.assign(chosen_on_val=table.k == best_k).to_csv(TAB / "table_1_4_mrmr.csv", index=False)
write_json("mrmr_selection.json", {
    "package": "mrmr_selection", "version": importlib.metadata.version("mrmr_selection"), "function": "mrmr_classif",
    "relevance": "ANOVA F-statistic (relevance='f')",
    "redundancy": "absolute Pearson correlation, mean over selected features (redundancy='c', denominator='mean')",
    "combination": "ratio: relevance / mean redundancy", "chosen_k": best_k,
    "selected": {str(k): v for k, v in selected.items()},
    "selected_by_family": {str(k): pd.Series([info[n]["family"] for n in v]).value_counts().to_dict() for k, v in selected.items()}})
print("chosen k:", best_k)
