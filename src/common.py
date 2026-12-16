"""Helpers shared by all steps: splits, metrics, saving results, measuring cost."""
import json
import time

import numpy as np
import pandas as pd

from . import config

SPLITS = ("train", "val", "test")


# ---------------------------------------------------------------- data splits
def load_splits() -> dict:
    """The Milestone 1 index files. cache_index is the row of each image in the cached arrays."""
    return {s: pd.read_csv(config.SPLITS_DIR / f"{s}.csv") for s in SPLITS}


def seg_rows(split) -> np.ndarray:
    """Cache rows of a split used for segmentation. 14 trimaps of the dataset are entirely background
    (annotation errors: no pet pixel at all), so they have no pet to segment or box and are left out of
    every segmentation run and score (6 TRAIN, 1 VAL, 7 TEST images)."""
    rows = load_splits()[split].cache_index.to_numpy()
    tri = np.load(config.CACHE_DIR / "trimaps_256.npy", mmap_mode="r")
    return rows[np.array([(tri[r] != 1).any() for r in rows])]


def class_names() -> list:
    df = pd.concat(load_splits().values())
    return df.drop_duplicates("class_id").sort_values("class_id")["breed"].tolist()


# ---------------------------------------------------------------- classification metrics
def confusion(y_true, y_pred, n: int) -> np.ndarray:
    """n x n matrix: row = true class, column = predicted class."""
    m = np.zeros((n, n), dtype=np.int64)
    np.add.at(m, (np.asarray(y_true), np.asarray(y_pred)), 1)
    return m


def accuracy(y_true, y_pred) -> float:
    return float(np.mean(np.asarray(y_true) == np.asarray(y_pred)))


def macro_f1(y_true, y_pred, n: int = config.N_CLASSES) -> float:
    """F1 per class (harmonic mean of precision and recall), then the plain average over classes."""
    m = confusion(y_true, y_pred, n)
    tp = np.diag(m).astype(float)
    precision = np.divide(tp, m.sum(0), out=np.zeros(n), where=m.sum(0) > 0)
    recall = np.divide(tp, m.sum(1), out=np.zeros(n), where=m.sum(1) > 0)
    f1 = np.divide(2 * precision * recall, precision + recall, out=np.zeros(n), where=(precision + recall) > 0)
    return float(f1.mean())


# ---------------------------------------------------------------- segmentation metrics
def seg_scores(conf: np.ndarray) -> dict:
    """IoU of each class, mean IoU and pixel accuracy from a pixel confusion matrix.

    IoU_c = pixels correctly called c / pixels that are c OR were called c
          = conf[c, c] / (row sum + column sum - conf[c, c]).
    """
    tp = np.diag(conf).astype(float)
    union = conf.sum(0) + conf.sum(1) - tp
    iou = np.divide(tp, union, out=np.full(len(tp), np.nan), where=union > 0)
    return {"iou": iou, "miou": float(np.nanmean(iou)), "pixel_acc": float(tp.sum() / conf.sum())}


# ---------------------------------------------------------------- saving
def save_json(obj, path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))


def load_json(path):
    return json.loads(path.read_text())


def save_table(rows, name: str) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    config.TABLES_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(config.TABLES_DIR / f"{name}.csv", index=False)
    return df


# ---------------------------------------------------------------- cost
def n_params(model) -> tuple:
    """(all parameters, trainable parameters)."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def size_mb(model) -> float:
    """Size of the weights in float32 (what the saved checkpoint holds), in MB (10^6 bytes)."""
    return sum(t.numel() * 4 for t in model.state_dict().values() if t.is_floating_point()) / 1e6


class Timer:
    """with Timer() as t: ...  then t.seconds. Waits for the GPU so the time is real."""
    def __enter__(self):
        _sync()
        self.start = time.perf_counter()
        return self

    def __exit__(self, *exc):
        _sync()
        self.seconds = time.perf_counter() - self.start


def _sync():
    import torch
    if torch.cuda.is_available():
        torch.cuda.synchronize()
