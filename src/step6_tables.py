"""Step 6: assemble the required Tables 2.1-2.4 (CSV) from the saved runs.

Table 2.1  the three fine-tuned classifiers (best trial of each on VAL), the tuned winner, and the
           best Milestone 1 K-NN: accuracy, macro-F1 (VAL and TEST), parameters, size, training
           and inference time; TEST confusion matrices are saved next to it.
Table 2.2  semantic segmentation: every trial on VAL + the chosen model on VAL and TEST.
Table 2.3  Mask R-CNN: every trial on VAL + the chosen model on VAL and TEST.
Table 2.4  random search on the winner: every trial, the chosen setting, its TEST result once.
Also: results/tables/accuracy_vs_cost.csv, every configuration of both milestones (for the figure).
"""
import json

import numpy as np
import pandas as pd

from . import config
from .classify import MODELS, evaluate, inference_ms, load_trained
from .common import confusion, load_json, save_table

T = config.TABLES_DIR


def table_2_1():
    trials = pd.read_csv(T / "classifier_trials.csv")
    best = trials.loc[trials.groupby("model").best_val_acc.idxmax()].set_index("model")
    search = load_json(config.LOGS_DIR / "search_choice.json")
    runs = [(m, best.loc[m, "run"], "fine-tuned, best of 4 learning rates") for m in MODELS]
    runs.append((search["model"], search["chosen"]["run"], "fine-tuned, after the random search (step 2)"))
    rows = []
    for model, run, note in runs:
        log = load_json(config.LOGS_DIR / f"{run}.json")
        val, test = evaluate(run, "val"), evaluate(run, "test")
        np.save(config.PREDS_DIR / f"{run}_test_confusion.npy", confusion(test["true"], test["pred"], config.N_CLASSES))
        ms = inference_ms(load_trained(run))
        rows.append(dict(model=model, family=MODELS[model][0], run=run, note=note, lr=log["settings"]["lr"],
                         val_acc=val["acc"], val_macro_f1=val["macro_f1"], test_acc=test["acc"],
                         test_macro_f1=test["macro_f1"], params_m=log["params"] / 1e6,
                         trainable_params_m=log["trainable_params"] / 1e6, size_mb=log["size_mb"],
                         train_seconds=log["train_seconds"], epochs_run=len(log["history"]),
                         best_epoch=log["best_epoch"], inference_ms_per_image=ms, peak_gpu_mb=log["peak_gpu_mb"]))
    # Milestone 1: frozen Swin-Tiny features + cosine K-NN (K = 3). No training: "fit" = extracting TRAIN features.
    m1 = pd.read_csv(config.M1_DIR / "table_1_2_feature_sets.csv").set_index("feature_set").loc["Backbone (Swin-T)"]
    bb = json.loads((config.M1_DIR / "backbone.json").read_text())
    rows.append(dict(model="M1: frozen Swin-Tiny + K-NN", family="transformer features + K-NN", run="m1-final",
                     note=f"K = {m1.knn_K}, {m1.knn_distance}; nothing trained (TRAIN features stored)",
                     val_acc=m1.knn_val_acc, val_macro_f1=m1.knn_val_macro_f1, test_acc=m1.knn_test_acc,
                     test_macro_f1=m1.knn_test_macro_f1, params_m=bb["params"] / 1e6, trainable_params_m=0.0,
                     size_mb=bb["size_mb"] * 2**20 / 1e6, train_seconds=2936 * bb["gpu_ms_per_image"] / 1000,
                     inference_ms_per_image=bb["gpu_ms_per_image"] + m1.knn_predict_ms_per_image))
    return save_table(rows, "table_2_1_classifiers")


def table_2_2():
    trials = pd.read_csv(T / "semantic_trials.csv")
    final = pd.read_csv(T / "semantic_final.csv")
    logs = {r: load_json(config.LOGS_DIR / f"{r}.json") for r in trials.run}
    rows = [dict(stage="trial (VAL)", run=r.run, lr=r.lr, best_epoch=r.best_epoch, miou=r.val_miou,
                 train_seconds=r.train_seconds, params_m=logs[r.run]["params"] / 1e6) for r in trials.itertuples()]
    chosen_log = logs[final.run.iloc[0]]
    for f in final.itertuples():
        rows.append(dict(stage=f"chosen ({f.split})", run=f.run, lr=chosen_log["settings"]["lr"],
                         best_epoch=chosen_log["best_epoch"], miou=f.miou, iou_pet=f.iou_pet,
                         iou_background=f.iou_background, iou_border=f.iou_border, pixel_acc=f.pixel_acc,
                         train_seconds=chosen_log["train_seconds"], inference_ms_per_image=f.inference_ms_per_image,
                         params_m=chosen_log["params"] / 1e6, size_mb=chosen_log["size_mb"]))
    return save_table(rows, "table_2_2_semantic")


def table_2_3():
    trials = pd.read_csv(T / "instance_trials.csv")
    final = pd.read_csv(T / "instance_final.csv")
    rows = [dict(stage="trial (VAL)", run=r.run, lr=r.lr, best_epoch=r.best_epoch, box_ap=r.val_box_ap,
                 box_ap50=r.val_box_ap50, mask_ap=r.val_mask_ap, mask_ap50=r.val_mask_ap50,
                 train_seconds=r.train_seconds) for r in trials.itertuples()]
    log = load_json(config.LOGS_DIR / f"{final.run.iloc[0]}.json")
    for f in final.itertuples():
        rows.append(dict(stage=f"chosen ({f.split})", run=f.run, lr=log["settings"]["lr"], best_epoch=log["best_epoch"],
                         box_ap=f.box_ap, box_ap50=f.box_ap50, mask_ap=f.mask_ap, mask_ap50=f.mask_ap50,
                         train_seconds=log["train_seconds"], inference_ms_per_image=f.inference_ms_per_image,
                         params_m=log["params"] / 1e6, size_mb=log["size_mb"]))
    return save_table(rows, "table_2_3_instance")


def table_2_4():
    trials = pd.read_csv(T / "search_trials.csv")
    final = pd.read_csv(T / "search_final.csv").iloc[0]
    trials["chosen"] = trials.run == final.run
    trials["test_acc"] = np.where(trials.chosen, final.test_acc, np.nan)
    trials["test_macro_f1"] = np.where(trials.chosen, final.test_macro_f1, np.nan)
    return save_table(trials.to_dict("records"), "table_2_4_search")


def accuracy_vs_cost(t21):
    """Every configuration of both milestones: accuracy (VAL; TEST where measured) and cost."""
    rows = []
    m1 = pd.read_csv(config.M1_DIR / "table_1_2_feature_sets.csv")
    cost = pd.read_csv(config.M1_DIR / "table_1_5_cost.csv")
    ext = {"Colour": "colour", "LBP": "lbp", "GLCM": "glcm", "HOG": "hog", "Pooled HOG": "hog_pooled"}
    ms = {r["item"]: r["extraction_ms_per_image"] for _, r in cost.iterrows() if pd.notna(r["extraction_ms_per_image"])}
    swin = json.loads((config.M1_DIR / "backbone.json").read_text())["gpu_ms_per_image"]
    hand = ms["total (preprocess + all families)"]                  # all 702 handcrafted columns, preprocessing included
    bovw = ms["SIFT keypoints + descriptors"] + ms["word assignment + histogram"]
    for r in m1.itertuples():
        e = {"Backbone (Swin-T)": swin, "All handcrafted": hand, "BoVW (SIFT)": bovw,
             "ALL": hand + swin + bovw}.get(r.feature_set)            # ALL = the three methods side by side
        if e is None:
            e = ms[ext[r.feature_set]] + ms["preprocessing"]
        rows.append(dict(milestone="M1", config=f"K-NN on {r.feature_set}", val_acc=r.knn_val_acc,
                         test_acc=r.knn_test_acc, inference_ms_per_image=e + r.knn_predict_ms_per_image,
                         train_seconds=np.nan))
    step1 = t21[t21.note.str.contains("best of 4")]
    net_ms = dict(zip(step1.model, step1.inference_ms_per_image))      # inference cost depends on the network only
    test_of = dict(zip(step1.run, step1.test_acc))
    for r in pd.read_csv(T / "classifier_trials.csv").itertuples():
        rows.append(dict(milestone="M2", config=f"{r.model} lr={r.lr:g}", val_acc=r.best_val_acc,
                         test_acc=test_of.get(r.run, np.nan), train_seconds=r.train_seconds,
                         inference_ms_per_image=net_ms[r.model]))
    search_model = load_json(config.LOGS_DIR / "search_choice.json")["model"]
    tuned_ms = float(t21[t21.note.str.contains("random search")].inference_ms_per_image.iloc[0])
    for r in pd.read_csv(T / "search_trials.csv").itertuples():
        rows.append(dict(milestone="M2 search", config=f"{search_model} search trial {r.trial}", val_acc=r.best_val_acc,
                         train_seconds=r.train_seconds, inference_ms_per_image=tuned_ms))
    return save_table(rows, "accuracy_vs_cost")


def main():
    t21 = table_2_1()
    print(t21.to_string(index=False))
    for f in (table_2_2, table_2_3, table_2_4):
        print(f().to_string(index=False))
    accuracy_vs_cost(t21)


if __name__ == "__main__":
    main()
