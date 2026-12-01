"""Step 4: the three feature methods for TRAIN / VAL / TEST, then ALL and the feature dictionary.
  Method 2  frozen ImageNet Swin-Tiny (timm), classification layer removed -> 768 numbers per image.
  Method 3  SIFT bag of visual words; k-means vocabulary on TRAIN, size chosen on VAL from {100, 200, 500}.
  Method 1  handcrafted descriptors with the preprocessing and settings chosen in steps 2 and 3.
Writes features/<method>/X_*.npy + y_*.npy, features/all/, features/feature_dictionary.json, results/costs/*.json."""
import json
import time

import cv2
import numpy as np
import pandas as pd
import timm
import torch
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits

from common import (BACKBONE, FEAT, RES, SEED, SPLIT_NAMES, TAB, PeakRAM, accuracy, images, knn, labels,
                    load_features, read_json, save_features)
from descriptors import FAMILIES, extract, names
from preprocessing import label, preprocess
from step2_preprocessing import features

cost = lambda name, d: (RES / "costs" / f"{name}.json").write_text(json.dumps(d, indent=2))   # noqa: E731


# ------------------------------------------------------------ Method 2: backbone
def load_swin(device):
    return timm.create_model(BACKBONE, pretrained=True, num_classes=0).eval().requires_grad_(False).to(device)


@torch.no_grad()
def swin_features(model, imgs, device, batch=16):
    """224x224 uint8 RGB -> [0, 1] -> ImageNet mean / std -> network -> (N, 768); also seconds per image."""
    mean = torch.tensor(model.pretrained_cfg["mean"], device=device).view(1, 3, 1, 1)
    std = torch.tensor(model.pretrained_cfg["std"], device=device).view(1, 3, 1, 1)
    sync = torch.cuda.synchronize if device == "cuda" else (lambda: None)
    sync()
    out, t0 = [], time.perf_counter()
    for i in range(0, len(imgs), batch):
        x = torch.from_numpy(np.ascontiguousarray(imgs[i:i + batch])).to(device).permute(0, 3, 1, 2).float() / 255.0
        out.append(model((x - mean) / std).float().cpu().numpy())
    sync()
    return np.concatenate(out), (time.perf_counter() - t0) / len(imgs)


# ------------------------------------------------------------ Method 3: bag of visual words
sift = cv2.SIFT_create()


def sift_descriptors(img):
    """Keypoints and (n, 128) SIFT descriptors on the 224 px greyscale image (values 0..255, stored as uint8)."""
    kps, des = sift.detectAndCompute(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY), None)
    return kps, (np.zeros((0, 128)) if des is None else des).astype(np.uint8)


def histogram(des, vocab):
    """Each descriptor -> nearest word (squared Euclidean); word counts divided by their total (L1)."""
    if len(des) == 0:
        return np.zeros(len(vocab), np.float32)
    d = des.astype(np.float32)
    words = np.argmin((d ** 2).sum(1)[:, None] + (vocab ** 2).sum(1)[None, :] - 2.0 * d @ vocab.T, axis=1)
    counts = np.bincount(words, minlength=len(vocab)).astype(np.float32)
    return counts / counts.sum()


if __name__ == "__main__":
    y = {s: labels(s) for s in SPLIT_NAMES}

    # ------------------------------------------------------------ run Method 2 on every photo
    model = load_swin("cuda")
    swin_features(model, images("val")[:64], "cuda")                    # warm-up (GPU kernels)
    torch.cuda.reset_peak_memory_stats()
    X, ms = {}, []
    for s in SPLIT_NAMES:
        X[s], sec = swin_features(model, images(s), "cuda")
        ms.append(sec * len(X[s]))
    save_features("backbone", X, y)
    cpu = load_swin("cpu")                                              # same network on the CPU, for an honest cost
    swin_features(cpu, images("val")[:16], "cpu")
    X_cpu, sec_cpu = swin_features(cpu, images("val")[:128], "cpu")
    n_params, cfg = sum(p.numel() for p in model.parameters()), model.pretrained_cfg
    info = {"network": BACKBONE, "weights": f"timm/{BACKBONE} ({cfg.get('hf_hub_id', '')})", "params": n_params,
            "size_mb": n_params * 4 / 2 ** 20, "feature_dim": model.num_features, "mean": list(cfg["mean"]),
            "std": list(cfg["std"]), "input_size": list(cfg["input_size"]),
            "gpu_ms_per_image": 1000 * sum(ms) / sum(map(len, X.values())),
            "gpu_peak_memory_mb": torch.cuda.max_memory_allocated() / 2 ** 20, "gpu": torch.cuda.get_device_name(0),
            "batch_size": 16, "cpu_ms_per_image": 1000 * sec_cpu, "cpu_threads": torch.get_num_threads(),
            "cpu_gpu_max_abs_diff": float(abs(X_cpu - X["val"][:128]).max())}
    cost("backbone", info)
    print(info)

    # ------------------------------------------------------------ run Method 3 on every photo
    t0 = time.perf_counter()
    desc = {s: [sift_descriptors(im)[1] for im in images(s)] for s in SPLIT_NAMES}
    sift_ms = 1000 * (time.perf_counter() - t0) / sum(map(len, desc.values()))
    rng = np.random.default_rng(SEED)
    sample = np.concatenate([d[rng.choice(len(d), 200, replace=False)] if len(d) > 200 else d for d in desc["train"]])
    rows, vocabs = [], {}
    for k in (100, 200, 500):
        # one thread: with several, k-means adds partial sums in a random order and the result changes run to run
        km = KMeans(n_clusters=k, init="k-means++", n_init=1, max_iter=300, tol=1e-4, algorithm="lloyd", random_state=SEED)
        t0 = time.perf_counter()
        with PeakRAM() as mem, threadpool_limits(limits=1, user_api="openmp"):
            km.fit(sample.astype(np.float32))
        t_km, vocabs[k] = time.perf_counter() - t0, km.cluster_centers_.astype(np.float32)
        t0 = time.perf_counter()
        H_tr, H_va = (np.stack([histogram(d, vocabs[k]) for d in desc[s]]) for s in ("train", "val"))
        t_assign = (time.perf_counter() - t0) / (len(H_tr) + len(H_va))
        rows.append({"vocab_size": k, "val_acc_1nn": accuracy(y["val"], knn(H_tr, y["train"], H_va)), "kmeans_seconds": t_km,
                     "kmeans_iterations": int(km.n_iter_), "kmeans_peak_mb": mem.mb, "assign_ms_per_image": 1000 * t_assign})
        print(rows[-1])
    table = pd.DataFrame(rows)
    table.to_csv(TAB / "table_bovw_vocabulary.csv", index=False)
    best = table.sort_values(["val_acc_1nn", "vocab_size"], ascending=[False, True]).iloc[0]
    k = int(best.vocab_size)
    save_features("bovw", {s: np.stack([histogram(d, vocabs[k]) for d in desc[s]]) for s in SPLIT_NAMES}, y)
    np.save(FEAT / "bovw" / "vocabulary.npy", vocabs[k])
    cost("bovw", {"vocab_size": k, "sift_ms_per_image": sift_ms, "assign_ms_per_image": float(best.assign_ms_per_image),
                  "kmeans_seconds": float(best.kmeans_seconds), "kmeans_peak_mb": float(best.kmeans_peak_mb),
                  "kmeans_iterations": int(best.kmeans_iterations), "kmeans_sample_size": len(sample),
                  "kmeans": "sklearn.cluster.KMeans (Lloyd, k-means++ init, n_init=1, seed 42, 1 thread)",
                  "descriptor_store_mb": sum(d.nbytes for s in desc for d in desc[s]) / 2 ** 20,
                  "vocabulary_mb": vocabs[k].nbytes / 2 ** 20,
                  "mean_keypoints_per_image": float(np.mean([len(d) for s in desc for d in desc[s]]))})

    # ------------------------------------------------------------ run Method 1 on every photo
    pre, p = read_json("final_preprocessing.json")["config"], read_json("final_descriptor_params.json")
    X, ms, peak = {}, [], {}
    for s in SPLIT_NAMES:
        with PeakRAM() as mem:
            mats, sec = features(images(s), pre, p)
        X[s], peak[s] = np.concatenate([mats[f] for f in FAMILIES], axis=1), mem.mb
        ms.append(1000 * sec)
    save_features("handcrafted", X, y)
    sample_imgs, by_part = images("val")[:300], {}           # time preprocessing and each family on its own
    t0 = time.perf_counter()
    pre_imgs = [preprocess(im, pre) for im in sample_imgs]
    by_part["preprocessing"] = 1000 * (time.perf_counter() - t0) / len(pre_imgs)
    for f in FAMILIES:
        t0 = time.perf_counter()
        for im in pre_imgs:
            extract(im, p, (f,))
        by_part[f] = 1000 * (time.perf_counter() - t0) / len(pre_imgs)
    cost("handcrafted", {"preprocessing": pre, "params": p, "family_dims": {f: m.shape[1] for f, m in mats.items()},
                         "ms_per_image_total": float(np.mean(ms)), "extraction_peak_mb_train": peak["train"],
                         "ms_per_image_by_part": by_part})

    # ------------------------------------------------------------ ALL + feature dictionary
    hand_pre = (f"original image resized to 224x224 (INTER_AREA, cached), then to {pre['size']}x{pre['size']}; "
                f"filter={pre['filter']}, contrast={pre['contrast']}, intensity normalisation={pre['normalize']}; "
                "greyscale (cv2) for LBP, GLCM and HOG")
    methods = {
        "handcrafted": (hand_pre, f"{pre['size']}x{pre['size']}", [(f, n, c) for f in FAMILIES for n, c in names(p, pre["size"])[f]]),
        "backbone": (f"original image resized to 224x224 (INTER_AREA), scaled to [0,1], ImageNet normalisation "
                     f"mean={info['mean']} std={info['std']}", "224x224",
                     [("backbone", f"swin_dim{i:03d}", f"dimension {i} of the {info['feature_dim']}-d global-average-pooled "
                       f"output of the last stage (after LayerNorm) of frozen {BACKBONE}") for i in range(info["feature_dim"])]),
        "bovw": ("original image resized to 224x224 (INTER_AREA), greyscale (cv2)", "224x224",
                 [("bovw", f"bovw_word{i:03d}", f"fraction of the image's SIFT descriptors whose nearest visual word "
                   f"(k-means centre {i} of a k={k} vocabulary fitted on TRAIN) is word {i}; L1-normalised") for i in range(k)]),
    }
    columns, summary = [], {}
    for m, (prep, res, entries) in methods.items():
        summary[m] = {"n_features": len(entries), "first_index": len(columns), "last_index": len(columns) + len(entries) - 1,
                      "preprocessing": prep, "resolution": res}
        columns += [{"index": len(columns) + j, "index_in_method": j, "name": n, "method": m, "family": f, "computed": c,
                     "preprocessing": prep, "resolution": res} for j, (f, n, c) in enumerate(entries)]
    save_features("all", {s: np.concatenate([load_features(m, s)[0] for m in methods], axis=1) for s in SPLIT_NAMES}, y)
    schema = {"index": "column index in the ALL matrix (features/all/X_<split>.npy)",
              "index_in_method": "column index in the method's own matrix (features/<method>/X_<split>.npy)",
              "name": "unique short name of the feature", "method": "handcrafted | backbone | bovw",
              "family": "colour | lbp | glcm | hog | hog_pooled (handcrafted), backbone, or bovw",
              "computed": "one-sentence description of how the value is computed",
              "preprocessing": "image preprocessing applied before the descriptor",
              "resolution": "image size the descriptor was computed on"}
    (FEAT / "feature_dictionary.json").write_text(json.dumps({"schema": schema, "methods": summary, "columns": columns}, indent=1))
    print({m: s["n_features"] for m, s in summary.items()}, "ALL:", len(columns), "| handcrafted:", label(pre))
