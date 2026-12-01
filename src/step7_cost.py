"""Step 7 (Table 1.5): cost of each method, of mRMR at each k and of K-NN at each K, plus the hardware.
memory_mb = what the step keeps (feature matrix, vocabulary, standardised TRAIN set; float32);
peak_mb   = extra RAM while it runs (for the backbone: peak GPU memory)."""
import platform
import subprocess
import time

import numpy as np
import pandas as pd
import psutil
import torch

from common import RES, TAB, PeakRAM, distances, load_features, read_json, standardise, vote, write_json

MB = 2 ** 20
c = {m: read_json(f"costs/{m}.json") for m in ("handcrafted", "backbone", "bovw")}
size = lambda m: load_features(m, "train")[0].nbytes / MB   # noqa: E731
h, b, v = c["handcrafted"], c["backbone"], c["bovw"]
G1, G2, G3 = "Method 1: handcrafted", "Method 2: backbone", "Method 3: BoVW"
rows = [{"group": G1, "item": part, "extraction_ms_per_image": ms, "n_features": h["family_dims"].get(part),
         "notes": "single CPU process"} for part, ms in h["ms_per_image_by_part"].items()]
rows += [
    {"group": G1, "item": "total (preprocess + all families)", "extraction_ms_per_image": h["ms_per_image_total"],
     "n_features": sum(h["family_dims"].values()), "memory_mb": size("handcrafted"), "peak_mb": h["extraction_peak_mb_train"],
     "notes": "single CPU process; peak = extracting all TRAIN images"},
    {"group": G2, "item": f"{b['network']} (GPU)", "extraction_ms_per_image": b["gpu_ms_per_image"], "n_features": b["feature_dim"],
     "memory_mb": size("backbone"), "peak_mb": b["gpu_peak_memory_mb"],
     "notes": f"{b['gpu']}, batch {b['batch_size']}; model {b['size_mb']:.0f} MB ({b['params'] / 1e6:.1f} M params); peak = GPU memory"},
    {"group": G2, "item": f"{b['network']} (CPU)", "extraction_ms_per_image": b["cpu_ms_per_image"], "n_features": b["feature_dim"],
     "notes": f"same network on the CPU, {b['cpu_threads']} threads, batch {b['batch_size']}, 128 VAL images"},
    {"group": G3, "item": "SIFT keypoints + descriptors", "extraction_ms_per_image": v["sift_ms_per_image"],
     "memory_mb": v["descriptor_store_mb"],
     "notes": f"{v['mean_keypoints_per_image']:.0f} keypoints per image on average; memory = all descriptors of all splits (uint8)"},
    {"group": G3, "item": f"k-means vocabulary (k={v['vocab_size']})", "selection_s": v["kmeans_seconds"],
     "memory_mb": v["vocabulary_mb"], "peak_mb": v["kmeans_peak_mb"],
     "notes": f"fitted once on {v['kmeans_sample_size']:,} TRAIN descriptors, {v['kmeans_iterations']} iterations"},
    {"group": G3, "item": "word assignment + histogram", "extraction_ms_per_image": v["assign_ms_per_image"],
     "n_features": v["vocab_size"], "memory_mb": size("bovw")}]

X_tr, y_tr = load_features("all", "train")
X_te = load_features("all", "test")[0]
rows += [{"group": "mRMR on ALL", "item": f"k = {int(r.k)}", "selection_s": r.selection_seconds, "n_features": int(r.k),
          "memory_mb": len(X_tr) * int(r.k) * 4 / MB, "peak_mb": r.selection_peak_mb,
          "notes": f"fitted on TRAIN ({X_tr.shape[1]} columns), single process; memory = selected TRAIN columns"}
         for r in pd.read_csv(TAB / "table_1_4_mrmr.csv").itertuples()]

Xt, Xq = standardise(X_tr, X_te)
for metric in ("euclidean", "cosine"):
    for k in (1, 3, 5, 9, 15):
        times, peaks = [], []
        for _ in range(3):                                   # median of 3 runs, all TEST queries at once
            with PeakRAM() as mem:
                t0 = time.perf_counter()
                vote(distances(Xq, Xt, metric), y_tr, k)
                times.append(1000 * (time.perf_counter() - t0) / len(Xq))
            peaks.append(mem.mb)
        rows.append({"group": "K-NN on ALL", "item": f"K = {k}, {metric}", "prediction_ms_per_image": float(np.median(times)),
                     "n_features": X_tr.shape[1], "memory_mb": Xt.nbytes / MB, "peak_mb": float(np.max(peaks)),
                     "notes": f"memory = standardised TRAIN set the classifier keeps; peak = all {len(Xq):,} "
                              "TEST queries at once (distance matrix in float64)"})
pd.DataFrame(rows).to_csv(TAB / "table_1_5_cost.csv", index=False)

ps = lambda cmd: subprocess.run(["powershell", "-NoProfile", "-Command", cmd], capture_output=True, text=True).stdout.strip()  # noqa: E731
gpu = torch.cuda.is_available()
write_json("hardware.json", {
    "cpu": ps("(Get-CimInstance Win32_Processor).Name"), "cores_physical": str(psutil.cpu_count(logical=False)),
    "cores_logical": str(psutil.cpu_count()), "ram_gb": round(psutil.virtual_memory().total / 2 ** 30, 1),
    "gpu": torch.cuda.get_device_name(0) if gpu else "none",
    "gpu_memory_gb": round(torch.cuda.get_device_properties(0).total_memory / 2 ** 30, 1) if gpu else 0,
    "os": platform.platform(), "python": platform.python_version(), "numpy": np.__version__, "torch": torch.__version__})
print(pd.DataFrame(rows).to_string())
