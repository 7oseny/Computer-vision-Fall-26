# Milestone 1, simplest version

The same Milestone 1 pipeline as `../Project` (Oxford-IIIT Pet, 37 breeds) with the same splits, features,
tables and numbers, written with as little code as possible.

| Folder | Contents |
|---|---|
| `src/common.py` | paths, the TRAIN / VAL / TEST split, image cache, feature files, 1-NN / K-NN and metrics (NumPy only) |
| `src/preprocessing.py` | filters, histogram equalisation, contrast stretch, intensity normalisation, resizing |
| `src/descriptors.py` | colour, LBP, GLCM, HOG, pooled HOG (from scratch) and the name of every feature |
| `src/step1_data.py` ... `step8_figures.py` | the pipeline, run in order (see below) |
| `tests/test_core.py` | checks against scipy / scikit-image / scikit-learn / OpenCV or hand-worked cases |
| `splits/`, `features/`, `results/` | index files, cached feature matrices + `feature_dictionary.json`, tables / figures / costs |
| `notebooks/demo.ipynb` | reproduces Table 1.3 from the cached features in about a minute |
| `report/m1_report.pdf` | the Milestone 1 report (copied from the original project) |
| `docs/checklist.md` | every requirement of the description and where it is met |

The photos are read from `../Project/data` (not copied) and the Swin-T weights from `../Project/.cache/hf`;
both paths are set at the top of `src/common.py`. Use the original project's Python environment.

## Run (from this folder)

```powershell
..\Project\.venv\Scripts\python src\run_all.py         # every step, about 20 minutes
..\Project\.venv\Scripts\python src\run_all.py 5       # from step 5 on (needs only the cached features)
..\Project\.venv\Scripts\python -m pytest -q           # tests
..\Project\.venv\Scripts\jupyter nbconvert --to notebook --execute --inplace notebooks\demo.ipynb
```

| Step | Does | Writes |
|---|---|---|
| 1 data | split + 224 px image cache | `splits/*.csv`, `data/images_224.npy` |
| 2 preprocessing | Table 1.1: one change at a time, 1-NN on VAL | `table_1_1_*.csv`, `final_preprocessing.json` |
| 3 descriptor settings | each setting tried on VAL | `table_descriptor_params.csv`, `final_descriptor_params.json` |
| 4 features | backbone, BoVW, handcrafted, ALL, dictionary | `features/`, `results/costs/` |
| 5 K-NN | Tables 1.2 / 1.3, confusion matrices, leakage check | `table_1_2_*.csv`, `table_1_3_*.csv`, `split_check_*.csv` |
| 6 mRMR | Table 1.4 | `table_1_4_mrmr.csv`, `mrmr_selection.json` |
| 7 cost | Table 1.5 + hardware | `table_1_5_cost.csv`, `hardware.json` |
| 8 figures | every figure | `results/figures/*.png` |
