# Milestone 2: fine-tuned classifiers and segmentation on Oxford-IIIT Pet

CSE480/482 Machine Vision, Fall 26. Milestone 2 replaces Milestone 1's frozen features with
fine-tuned networks, adds semantic and instance segmentation, and compares everything on the
same TEST photos.

* **Classification (37 breeds):** ResNet-50, Swin-Tiny and ConvNeXt-Tiny, all ImageNet-pretrained,
  fine-tuned with one shared protocol (4 learning rates each), then a 20-trial random search over
  7 hyperparameters for the best one.
* **Semantic segmentation (pet / background / border):** U-Net with a pretrained ResNet-34 encoder, 256 × 256.
* **Instance segmentation:** COCO-pretrained Mask R-CNN (ResNet-50 FPN v2) with new heads for one class (pet).
* **Comparison:** pet-mask IoU of both segmenters on the same TEST images; accuracy vs cost of every model of both milestones.

The training and evaluation loops are our own (no high-level trainer).

## Setup

Python 3.11 and an NVIDIA GPU (6 GB is enough).

```
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu128
```

Data: download the Oxford-IIIT Pet images and annotations into `data/` (`data/images/`,
`data/annotations/trimaps/`), or set the `PET_DATA` environment variable to their folder.
The TRAIN / VAL / TEST split is Milestone 1's, unchanged: `splits/{train,val,test}.csv`
(2,936 / 744 / 3,669 photos, breed-stratified, seed 42). Pretrained weights download on first use into `.cache/`.

## Run

```
python run_all.py          # all steps, in order (about 3 to 4 hours on an RTX 3060 Laptop GPU)
python run_all.py 6 7      # only rebuild the tables and figures from saved results
python -m pytest -q tests  # unit tests (CPU, seconds)
```

| Step | Module | Output |
|---|---|---|
| 0 | `src/step0_cache.py` | resized photos (224, 256) and masks (256) in `cache/` |
| 1 | `src/step1_classifiers.py` | 3 networks × 4 learning rates → `results/tables/classifier_trials.csv` |
| 2 | `src/step2_search.py` | random search on the best network → `search_trials.csv`, `search_final.csv` |
| 3 | `src/step3_semantic.py` | U-Net → `semantic_trials.csv`, `semantic_final.csv` |
| 4 | `src/step4_instance.py` | Mask R-CNN → `instance_trials.csv`, `instance_final.csv` |
| 5 | `src/step5_compare_iou.py` | pet-IoU comparison → `pet_iou_comparison.csv` |
| 6 | `src/step6_tables.py` | Tables 2.1 – 2.4, `accuracy_vs_cost.csv` |
| 7 | `src/step7_figures.py` | all figures in `results/figures/` |

Every run writes its settings, per-epoch curves, timings and memory to `results/logs/<run>.json`.
`notebooks/demo.ipynb` reproduces Table 2.2 in a few minutes, also from a fresh clone: the chosen U-Net checkpoint is in the repo
(`checkpoints/unet_t2.pt`), and the notebook downloads the data and builds `cache/` if they are missing.

## Protocol

* Weights are fitted on TRAIN only. Every choice (learning rate, epoch, network, search trial, segmentation
  checkpoint) is made on VAL. TEST is evaluated once, at the end, for the reported numbers.
* Seed 42 everywhere (Python, NumPy, PyTorch, batch order, augmentation).
* Hardware: NVIDIA RTX 3060 Laptop GPU (6 GB), Intel i7-11800H, 16 GB RAM, Windows 11.

## Layout

```
src/        pipeline code          tests/      unit tests          splits/   Milestone 1 split
results/    tables, figures, logs  notebooks/  demo notebook       report/   report source and PDF
m1_results/ Milestone 1 numbers used in the comparisons
```

Who did what: section 8 of the report (`report/m2_report.pdf`).
