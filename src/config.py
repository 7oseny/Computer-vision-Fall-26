"""Paths, seeds and the settings shared by every Milestone 2 experiment.

Import this module before torch / timm: it points the download caches (pretrained
weights) and temporary files at the project's .cache folder.
"""
import os
import random
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent

# The Oxford-IIIT Pet files (images/ and annotations/). Put them in ./data, or set PET_DATA.
DATA_DIR = Path(os.environ.get("PET_DATA", ROOT / "data"))
if not (DATA_DIR / "images").exists() and (ROOT.parent / "Project" / "data" / "images").exists():
    DATA_DIR = ROOT.parent / "Project" / "data"          # the Milestone 1 copy on the team laptop
IMAGES_DIR = DATA_DIR / "images"
TRIMAPS_DIR = DATA_DIR / "annotations" / "trimaps"

SPLITS_DIR = ROOT / "splits"                 # the exact Milestone 1 TRAIN / VAL / TEST index files
CACHE_DIR = ROOT / "cache"                   # resized image and mask arrays (rebuilt by step0)
CKPT_DIR = ROOT / "checkpoints"              # best-on-VAL weights of every run
RESULTS_DIR = ROOT / "results"
TABLES_DIR = RESULTS_DIR / "tables"
FIGURES_DIR = RESULTS_DIR / "figures"
LOGS_DIR = RESULTS_DIR / "logs"              # one JSON per training run: settings, curves, timings
PREDS_DIR = RESULTS_DIR / "preds"            # saved predictions (labels, masks)
M1_DIR = ROOT / "m1_results"                 # Milestone 1 numbers used in the comparisons

for _var, _sub in [("TORCH_HOME", "torch"), ("HF_HOME", "hf"), ("TMP", "tmp"), ("TEMP", "tmp")]:
    os.environ[_var] = str(ROOT / ".cache" / _sub)
    (ROOT / ".cache" / _sub).mkdir(parents=True, exist_ok=True)
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

SEED = 42
N_CLASSES = 37
CLS_SIZE = 224                               # classifier input (required by the description)
SEG_SIZE = 256                               # segmentation input (required by the description)

# ImageNet statistics: every pretrained network here was trained on images normalised this way.
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)

# Shared classifier protocol: the same for all three networks (only the learning rate is tried).
CLS_PROTOCOL = dict(
    epochs=15,              # epoch budget
    patience=4,             # early stopping: stop after 4 epochs without a better VAL accuracy
    batch_size=32,
    optimizer="AdamW",
    weight_decay=0.05,
    label_smoothing=0.1,
    warmup_epochs=1,        # learning rate rises linearly for 1 epoch, then follows a cosine curve
    aug_strength=1.0,       # 1.0 = random-resized-crop scale 0.6-1, flip, colour jitter 0.2
    dropout=0.0,
)


def seed_everything(seed: int = SEED) -> None:
    """Fix every random number generator so a run can be repeated."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    import torch
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def ensure_dirs() -> None:
    for d in (CACHE_DIR, CKPT_DIR, TABLES_DIR, FIGURES_DIR, LOGS_DIR, PREDS_DIR):
        d.mkdir(parents=True, exist_ok=True)
