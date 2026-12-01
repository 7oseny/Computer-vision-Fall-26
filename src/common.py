"""Shared pieces: paths, the TRAIN/VAL/TEST split, the 224 px image cache, feature files,
1-NN / K-NN from scratch (NumPy only) and the metrics."""
import json
import os
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import psutil

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT.parent / "Project" / "data"          # Oxford-IIIT Pet (images/, annotations/), shared with the original project
os.environ["HF_HOME"] = str(RAW.parent / ".cache" / "hf")   # reuse the downloaded Swin-T weights (C: drive is full)
CACHE = ROOT / "data" / "images_224.npy"
SPLITS, FEAT, RES = ROOT / "splits", ROOT / "features", ROOT / "results"
TAB, FIG = RES / "tables", RES / "figures"
for d in (CACHE.parent, SPLITS, FEAT, TAB, FIG, RES / "costs", RES / "confusion"):
    d.mkdir(parents=True, exist_ok=True)
SEED, N_CLASSES, SPLIT_NAMES = 42, 37, ("train", "val", "test")
BACKBONE = "swin_tiny_patch4_window7_224.ms_in1k"


# ------------------------------------------------------------------ data
def read_list(name):
    """annotations/<name>.txt: '<image> <class 1..37> <species 1=cat 2=dog> <breed id>'."""
    df = pd.read_csv(RAW / "annotations" / f"{name}.txt", sep=" ", comment="#", header=None,
                     names=["image", "class_id", "species", "breed_id"])
    return pd.DataFrame({"image": df.image, "class_id": df.class_id - 1, "breed": df.image.str.rsplit("_", n=1).str[0],
                         "species": np.where(df.species == 1, "cat", "dog")})


def make_splits(val_fraction=0.2, block=30):
    """Official test list = TEST. trainval is split per breed (stratified) into TRAIN / VAL, ~20 % VAL.
    Photos numbered in the same block of 30 stay together: neighbouring numbers are often the same pet,
    and splitting them would leak near-duplicates into VAL. Per breed, 500 random block orders are
    tried and the prefix of blocks closest to the 20 % target goes to VAL."""
    tv, rng, val = read_list("trainval"), np.random.default_rng(SEED), []
    tv["group"] = tv.image.str.rsplit("_", n=1).str[1].astype(int) // block
    for _, g in tv.groupby("class_id"):
        target, sizes, best = val_fraction * len(g), g.groupby("group").size(), (np.inf, None)
        for _ in range(500):
            order = rng.permutation(sizes.index.to_numpy())
            cum = np.cumsum(sizes.loc[order].to_numpy())
            j = int(np.argmin(np.abs(cum - target)))
            if abs(cum[j] - target) < best[0]:
                best = (abs(cum[j] - target), order[:j + 1])
        val += list(g.index[g.group.isin(best[1])])
    is_val = tv.index.isin(val)
    tv = tv.drop(columns="group")
    splits = {"train": tv[~is_val], "val": tv[is_val], "test": read_list("test")}
    start = 0                                    # one global order (train, val, test) indexes the image cache
    for s, df in splits.items():
        splits[s] = df.reset_index(drop=True).assign(cache_index=np.arange(start, start + len(df)))
        start += len(df)
    return splits


def load_splits():
    return {s: pd.read_csv(SPLITS / f"{s}.csv") for s in SPLIT_NAMES}


def read_image(name):
    """Original photo as RGB uint8 (IMREAD_COLOR also turns grey / RGBA files into 3 channels)."""
    bgr = cv2.imdecode(np.fromfile(RAW / "images" / f"{name}.jpg", np.uint8), cv2.IMREAD_COLOR)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def images(split):
    """224x224 RGB images of one split (each split is one contiguous block of the cache)."""
    idx = load_splits()[split].cache_index
    return np.load(CACHE, mmap_mode="r")[idx.min(): idx.max() + 1]


def labels(split):
    return load_splits()[split].class_id.to_numpy()


def class_names():
    return pd.concat(load_splits().values()).drop_duplicates("class_id").sort_values("class_id").breed.tolist()


# ------------------------------------------------------------ feature files
def save_features(method, X, y):
    (FEAT / method).mkdir(exist_ok=True)
    for s in X:
        np.save(FEAT / method / f"X_{s}.npy", X[s].astype(np.float32))
        np.save(FEAT / method / f"y_{s}.npy", y[s].astype(np.int64))


def load_features(method, split):
    return np.load(FEAT / method / f"X_{split}.npy"), np.load(FEAT / method / f"y_{split}.npy")


def read_json(name):
    return json.loads((RES / name).read_text())


def write_json(name, obj):
    (RES / name).write_text(json.dumps(obj, indent=2))


# -------------------------------------------------- nearest neighbours (NumPy only)
def standardise(X_train, *others):
    """Mean 0 / std 1 per feature using TRAIN statistics only (constant features stay 0)."""
    mean, std = X_train.mean(axis=0), X_train.std(axis=0)
    std = np.where(std < 1e-12, 1.0, std)
    return [((X - mean) / std).astype(np.float32) for X in (X_train, *others)]


def distances(Q, X, metric="euclidean"):
    """(n_query, n_train) distances, all pairs at once with matrix algebra (no loop over pairs)."""
    Q, X = Q.astype(np.float64), X.astype(np.float64)
    if metric == "euclidean":                 # |q - x|^2 = |q|^2 + |x|^2 - 2 q.x
        return np.sqrt(np.maximum((Q ** 2).sum(1)[:, None] + (X ** 2).sum(1)[None, :] - 2.0 * Q @ X.T, 0.0))
    Qn = Q / np.maximum(np.linalg.norm(Q, axis=1, keepdims=True), 1e-12)
    Xn = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
    return 1.0 - Qn @ Xn.T                    # cosine: 1 - cos(angle)


def vote(D, y_train, k):
    """K-NN majority vote; a tie goes to the tied class whose member is nearest. K = 1 is 1-NN."""
    if k == 1:
        return y_train[np.argmin(D, axis=1)]
    rows = np.arange(len(D))[:, None]
    nn = np.argpartition(D, k - 1, axis=1)[:, :k]
    nn = nn[rows, np.argsort(D[rows, nn], axis=1)]                  # k nearest, nearest first
    lab = y_train[nn]
    votes = (lab[:, :, None] == np.arange(N_CLASSES)).sum(axis=1)
    top = votes == votes.max(axis=1, keepdims=True)
    return lab[rows[:, 0], np.argmax(top[rows, lab], axis=1)]


def knn(X_train, y_train, X_query, k=1, metric="euclidean"):
    Xt, Xq = standardise(X_train, X_query)
    return vote(distances(Xq, Xt, metric), y_train, k)


def accuracy(y, p):
    return float(np.mean(y == p))


def confusion(y, p):
    cm = np.zeros((N_CLASSES, N_CLASSES), np.int64)
    np.add.at(cm, (y, p), 1)                  # row = true breed, column = predicted
    return cm


def macro_f1(y, p):
    """F1 = 2TP / (2TP + FP + FN) per breed, averaged so every breed counts equally."""
    cm = confusion(y, p)
    return float(np.mean(2 * np.diag(cm) / np.maximum(cm.sum(0) + cm.sum(1), 1)))


# ---------------------------------------------------------------- cost
class PeakRAM:
    """with PeakRAM() as m: ...  -> m.mb = highest extra RAM of this process during the block.
    A thread samples the process RAM every 5 ms, so a spike shorter than that can be missed."""
    def __enter__(self):
        self.proc = psutil.Process()
        self.start = self.peak = self.proc.memory_info().rss
        self.running, self.thread = True, threading.Thread(target=self.watch)
        self.thread.start()
        return self

    def watch(self):
        while self.running:
            self.peak = max(self.peak, self.proc.memory_info().rss)
            time.sleep(0.005)

    def __exit__(self, *exc):
        self.running = False
        self.thread.join()
        self.mb = (max(self.peak, self.proc.memory_info().rss) - self.start) / 2 ** 20
