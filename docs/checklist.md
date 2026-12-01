# Milestone 1 requirements checklist

Every requirement of the project description, where it is met.

| Requirement | Where |
|---|---|
| **Data and splits** | |
| trainval split into TRAIN / VAL, stratified by breed; official test = TEST | `src/common.py` `make_splits` (also grouped in blocks of 30 photo numbers so near-duplicates stay on one side) |
| Splits saved as index files, sizes stated | `splits/train.csv`, `val.csv`, `test.csv` (2,936 / 744 / 3,669) |
| Scaling, vocabulary, mRMR, classifiers fitted on TRAIN only; TEST never used for a decision | `common.standardise` (TRAIN stats), step 4 k-means on TRAIN, step 6 mRMR on TRAIN; every choice made on VAL |
| **1) Preprocessing (from scratch)** | |
| Mean, Gaussian, median filters | `src/preprocessing.py` `mean_filter`, `gaussian_filter`, `median_filter` |
| Histogram equalisation, contrast stretching (own histogram code) | `preprocessing.histogram`, `equalize`, `stretch` |
| Per-image intensity normalisation | `preprocessing.normalize` |
| Resizing 128 / 96 / 64 | `preprocessing.preprocess`; compared in Table 1.1 |
| One change at a time, descriptor and classifier fixed; final choice by VAL accuracy | `src/step2_preprocessing.py` -> `results/tables/table_1_1_preprocessing.csv`, `table_1_1b_greedy.csv`, `results/final_preprocessing.json` |
| Example images and histograms before / after | `results/figures/fig_1_1a_preprocessing_examples.png`, `fig_1_1b_resizing.png` |
| **2) Method 1: handcrafted (no ready-made descriptor functions)** | |
| Family A: mean, std, skewness, kurtosis per RGB and HSV channel; RGB histograms; hue histogram | `src/descriptors.py` `moments`, `rgb_histograms`, `hue_histogram`, `colour`, `family_a` |
| Family B: uniform LBP on the full image and a grid; GLCM contrast, homogeneity, energy, correlation, entropy | `descriptors.lbp_codes`, `lbp`, `glcm`, `glcm_props`, `glcm_features`, `family_b` |
| Family C: HOG with block normalisation; pooled HOG | `descriptors.cell_histograms`, `hog_blocks`, `hog`, `hog_pooled`, `family_c` |
| Settings chosen (bins, radius, neighbours, grid, distances, angles, cell, block, orientations) | `src/step3_descriptor_params.py` -> `table_descriptor_params.csv`, `final_descriptor_params.json`, `fig_1_8_descriptor_settings.png` |
| Separate, tested functions | `tests/test_core.py` (LBP and GLCM against scikit-image, moments against scipy, HOG hand-worked cases) |
| **3) Method 2: pretrained transformer** | |
| Frozen ImageNet Swin-Tiny, 224 x 224, ImageNet normalisation, no classification layer, one vector per image | `src/step4_features.py` `load_swin` (`num_classes=0`), `swin_features` |
| Cached once; network and weights stated | `features/backbone/`, `results/costs/backbone.json` |
| **4) Method 3: bag of visual words** | |
| SIFT (OpenCV) on 224 x 224 images | `step4_features.sift_descriptors` |
| k-means on at most 200 TRAIN descriptors per image; size chosen on VAL from {100, 200, 500} | `step4_features.py` -> `table_bovw_vocabulary.csv` |
| Nearest word per descriptor, L1-normalised histogram | `step4_features.histogram` |
| **5) Feature matrix and dictionary** | |
| .npy matrices + labels for TRAIN / VAL / TEST, per method and ALL | `features/{handcrafted,backbone,bovw,all}/X_*.npy`, `y_*.npy` |
| JSON dictionary: index, name, method, how computed, preprocessing, resolution; schema described | `features/feature_dictionary.json` (its `schema` field) |
| Extraction time per image per method | `results/costs/*.json`, Table 1.5 |
| **6) mRMR** | |
| Library mrmr_selection `mrmr_classif`; package, version, relevance, redundancy, ratio vs difference stated | `src/step6_mrmr.py` docstring, `results/mrmr_selection.json` |
| Fitted on TRAIN, applied to ALL, k from {20, 50, 100} on VAL, original values fed to the classifier | `step6_mrmr.py` -> `table_1_4_mrmr.csv` |
| **7) Nearest neighbours (NumPy only)** | |
| Standardised with TRAIN statistics; vectorised distances (no loop over pairs) | `common.standardise`, `common.distances` |
| 1-NN Euclidean; K-NN majority vote, ties broken by the nearest neighbour | `common.vote`, `common.knn` |
| Grid on VAL over K {3, 5, 9, 15} x {Euclidean, cosine} per feature set; chosen setting evaluated once on TEST | `src/step5_knn.py` -> `table_1_2_feature_sets.csv`, `table_1_3_knn_grid.csv`, `chosen_knn_settings.json` |
| **8) Required results** | |
| Tables 1.1 to 1.5 | `results/tables/table_1_1_*.csv` ... `table_1_5_cost.csv` (cost: `src/step7_cost.py`, hardware in `results/hardware.json`) |
| Figures: preprocessing examples and accuracy; colour / LBP / GLCM by breed; VAL vs K; VAL vs k (mRMR); confusion matrices; HOG / LBP / keypoint visualisations | `results/figures/fig_1_1a` ... `fig_1_7` (`src/step8_figures.py`) |
| **Submission** | |
| src/, tests/, features/, results/, notebooks/, report/ | this folder |
| Report PDF | `report/m1_report.pdf` (copied from the original project; the numbers are identical) |
| Demonstration notebook reproducing one table in a few minutes | `notebooks/demo.ipynb` (Table 1.3, about a minute) |
| Tag m1-final | the original project's git repository |

Extra (not required): leakage check `results/tables/split_check_grouped30.csv`, accuracy-versus-cost `fig_1_9_accuracy_vs_cost.png`.
