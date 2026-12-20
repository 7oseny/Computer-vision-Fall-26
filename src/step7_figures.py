"""Step 7: every required figure, saved as PNG in results/figures/.

fig_aug_examples        what the augmentation does to a few TRAIN images
fig_curves_classifiers  training and validation curves of the 12 classifier trials
fig_curves_search       validation curves of the random-search trials
fig_curves_segmentation training loss and VAL score per epoch for U-Net and Mask R-CNN trials
fig_search_hparams      VAL accuracy against each tuned hyperparameter
fig_confusion           TEST confusion matrices (best fine-tuned model and the M1 K-NN)
fig_pred_classification TEST images with true and predicted breed
fig_pred_segmentation   TEST images: ground truth, U-Net and Mask R-CNN side by side
fig_accuracy_vs_cost    accuracy against inference cost, every configuration of both milestones
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from . import config
from .common import class_names, load_json, load_splits

T, F = config.TABLES_DIR, config.FIGURES_DIR
COLOURS = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9", "#D55E00", "#000000"]   # colour-blind safe
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.25, "lines.linewidth": 1.6})


def save(fig, name):
    F.mkdir(parents=True, exist_ok=True)
    fig.savefig(F / f"{name}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def logs(prefix):
    return {p.stem: json.loads(p.read_text()) for p in sorted(config.LOGS_DIR.glob(f"{prefix}*.json"))
            if "choice" not in p.stem}


def fig_aug_examples():
    from .classify import Batches
    b = Batches("train", True, 6, aug_strength=1.0)
    x = b.images[:6]
    plt_rows = [x.cpu().numpy()]
    for _ in range(2):
        from .classify import augment
        a = augment(x.permute(0, 3, 1, 2).float() / 255, 1.0, b.gen)
        plt_rows.append((a.permute(0, 2, 3, 1) * 255).byte().cpu().numpy())
    fig, ax = plt.subplots(3, 6, figsize=(9, 4.6))
    for r, row in enumerate(plt_rows):
        for c in range(6):
            ax[r, c].imshow(row[c]); ax[r, c].axis("off")
        ax[r, 0].set_title(["original", "augmented (draw 1)", "augmented (draw 2)"][r], loc="left", fontsize=8)
    save(fig, "fig_aug_examples")


def fig_curves_classifiers():
    L = logs("resnet50_t") | logs("swin_tiny_t") | logs("convnext_tiny_t")
    fig, ax = plt.subplots(2, 3, figsize=(11, 5.5), sharey="row")
    for c, model in enumerate(["resnet50", "swin_tiny", "convnext_tiny"]):
        for k, (run, lg) in enumerate([(r, l) for r, l in L.items() if r.startswith(model)]):
            h = pd.DataFrame(lg["history"])
            lab = f"lr {lg['settings']['lr']:g}"
            ax[0, c].plot(h.epoch, h.train_loss, color=COLOURS[k], ls="--")
            ax[0, c].plot(h.epoch, h.val_loss, color=COLOURS[k], label=lab)
            ax[1, c].plot(h.epoch, h.train_acc, color=COLOURS[k], ls="--")
            ax[1, c].plot(h.epoch, h.val_acc, color=COLOURS[k], label=lab)
        ax[0, c].set_title(model)
        ax[1, c].set_xlabel("epoch")
        ax[1, c].legend(fontsize=7, title="solid = VAL, dashed = TRAIN", title_fontsize=7)
    ax[0, 0].set_ylabel("loss"); ax[1, 0].set_ylabel("accuracy")
    save(fig, "fig_curves_classifiers")


def fig_curves_search():
    L = logs("search_t")
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    best = max(L, key=lambda r: L[r]["best_val_acc"])
    for run, lg in L.items():
        h = pd.DataFrame(lg["history"])
        kw = dict(color=COLOURS[0], lw=2.2, label=f"chosen ({run})") if run == best else dict(color="#999999", lw=0.8)
        ax[0].plot(h.epoch, h.val_acc, **kw)
        ax[1].plot(h.epoch, h.train_loss, **kw)
    ax[0].set(xlabel="epoch", ylabel="VAL accuracy", title="random-search trials")
    ax[1].set(xlabel="epoch", ylabel="TRAIN loss")
    ax[0].legend(fontsize=7)
    save(fig, "fig_curves_search")


def fig_curves_segmentation():
    fig, ax = plt.subplots(2, 2, figsize=(10, 6))
    for k, (run, lg) in enumerate(logs("unet_t").items()):
        h = pd.DataFrame(lg["history"])
        lab = f"lr {lg['settings']['lr']:g}"
        ax[0, 0].plot(h.epoch, h.train_loss, color=COLOURS[k], label=lab)
        ax[0, 1].plot(h.epoch, h.val_miou, color=COLOURS[k], label=lab)
    ax[0, 0].set(title="U-Net: TRAIN loss (pixel cross-entropy)", ylabel="loss")
    ax[0, 1].set(title="U-Net: VAL mean IoU", ylabel="mean IoU")
    for k, (run, lg) in enumerate(logs("maskrcnn_t").items()):
        h = pd.DataFrame(lg["history"])
        lab = f"lr {lg['settings']['lr']:g}"
        ax[1, 0].plot(h.epoch, h.train_loss, color=COLOURS[k], label=lab)
        ax[1, 1].plot(h.epoch, h.val_mask_ap, color=COLOURS[k], label=f"{lab} mask AP")
        ax[1, 1].plot(h.epoch, h.val_box_ap, color=COLOURS[k], ls=":", label=f"{lab} box AP")
    ax[1, 0].set(title="Mask R-CNN: TRAIN loss (sum of its 5 losses)", ylabel="loss", xlabel="epoch")
    ax[1, 1].set(title="Mask R-CNN: VAL AP@[0.50:0.95]", ylabel="AP", xlabel="epoch")
    for a in ax.flat:
        a.legend(fontsize=7)
    save(fig, "fig_curves_segmentation")


def fig_search_hparams():
    df = pd.read_csv(T / "search_trials.csv")
    hp = [("lr", "learning rate", True), ("weight_decay", "weight decay", True), ("label_smoothing", "label smoothing", False),
          ("dropout", "dropout", False), ("aug_strength", "augmentation strength", False),
          ("frozen_stages", "frozen stages", False), ("batch_size", "batch size", False)]
    fig, ax = plt.subplots(2, 4, figsize=(12, 5.4), sharey=True)
    best = df.best_val_acc.idxmax()
    for a, (col, name, log) in zip(ax.flat, hp):
        a.scatter(df[col], df.best_val_acc, s=22, color=COLOURS[0])
        a.scatter(df.loc[best, col], df.loc[best, "best_val_acc"], s=60, facecolor="none", edgecolor=COLOURS[5], lw=1.6,
                  label="chosen")
        a.set_xlabel(name)
        if log:
            a.set_xscale("log")
    ax[0, 0].set_ylabel("VAL accuracy"); ax[1, 0].set_ylabel("VAL accuracy")
    ax[0, 0].legend(fontsize=7)
    ax.flat[-1].axis("off")
    save(fig, "fig_search_hparams")


def fig_confusion():
    t21 = pd.read_csv(T / "table_2_1_classifiers.csv")
    ft = t21[t21.run != "m1-final"]
    mats = [(f"{r.model} ({r.run}), TEST acc {r.test_acc:.1%}", np.load(config.PREDS_DIR / f"{r.run}_test_confusion.npy"))
            for r in ft.itertuples()]                         # the three networks of step 1, then the tuned winner
    mats.append(("M1: frozen Swin-Tiny + K-NN, TEST acc {:.1%}".format(t21[t21.run == "m1-final"].test_acc.iloc[0]),
                 np.load(config.M1_DIR / "backbone_knn_test_confusion.npy")))
    names = class_names()
    fig, ax = plt.subplots(2, 3, figsize=(16, 11.5))
    for a, (title, m) in zip(ax.flat, mats):
        rate = m / m.sum(1, keepdims=True)
        im = a.imshow(rate, cmap="Blues", vmin=0, vmax=1)
        a.set_title(title, fontsize=9)
        a.set_xticks(range(37)); a.set_yticks(range(37))
        a.set_xticklabels(names, rotation=90, fontsize=4); a.set_yticklabels(names, fontsize=4)
        a.set_xlabel("predicted breed", fontsize=8); a.set_ylabel("true breed", fontsize=8)
        a.grid(False)
    for a in ax.flat[len(mats):]:
        a.axis("off")
    fig.colorbar(im, ax=ax, shrink=0.6, label="share of the true breed's TEST images")
    save(fig, "fig_confusion")


def fig_pred_classification():
    t21 = pd.read_csv(T / "table_2_1_classifiers.csv")
    ft = t21[t21.run != "m1-final"]
    run = ft.loc[ft.val_acc.idxmax()].run
    from .classify import evaluate
    ev = evaluate(run, "test")
    test = load_splits()["test"]
    imgs = np.load(config.CACHE_DIR / "images_224.npy", mmap_mode="r")
    names = class_names()
    rng = np.random.default_rng(0)
    right = rng.choice(np.flatnonzero(ev["pred"] == ev["true"]), 6, replace=False)
    wrong = rng.choice(np.flatnonzero(ev["pred"] != ev["true"]), 6, replace=False)
    fig, ax = plt.subplots(2, 6, figsize=(12, 5))
    for a, i in zip(ax.flat, np.r_[right, wrong]):
        a.imshow(imgs[test.cache_index.iloc[i]]); a.axis("off")
        ok = ev["pred"][i] == ev["true"][i]
        a.set_title(f"true: {names[ev['true'][i]]}\npred: {names[ev['pred'][i]]}", fontsize=7,
                    color="#000000" if ok else "#B00020")
    fig.suptitle(f"{run} on TEST: top row correct, bottom row wrong", fontsize=9)
    save(fig, "fig_pred_classification")


def fig_pred_segmentation():
    from .common import seg_rows
    rows = seg_rows("test")                     # same order as the saved TEST masks
    imgs = np.load(config.CACHE_DIR / "images_256.npy", mmap_mode="r")
    tri = np.load(config.CACHE_DIR / "trimaps_256.npy", mmap_mode="r")
    sem = np.load(config.PREDS_DIR / "semantic_test_masks.npy", mmap_mode="r")
    dets = torch.load(config.PREDS_DIR / "instance_test_examples.pt", weights_only=False)
    iou = pd.read_csv(config.PREDS_DIR / "pet_iou_per_image.csv")
    palette = np.array([[230, 159, 0], [40, 40, 40], [86, 180, 233]], dtype=np.uint8)   # pet, background, border
    pick = [0, 5, 11, 17, 23, 31]
    fig, ax = plt.subplots(len(pick), 4, figsize=(9, 2.3 * len(pick)))
    for r, i in enumerate(pick):
        img = imgs[rows[i]]
        ax[r, 0].imshow(img)
        ax[r, 1].imshow(palette[tri[rows[i]]])
        ax[r, 2].imshow(palette[sem[i]])
        ax[r, 3].imshow(img)
        d = dets[i]
        keep = d["scores"] >= 0.5
        if keep.any():
            m = d["pet"].astype(bool)
            ax[r, 3].imshow(np.ma.masked_where(~m, m), cmap="autumn", alpha=0.45)
            for (x1, y1, x2, y2), s in zip(d["boxes"][keep].tolist(), d["scores"][keep].tolist()):
                ax[r, 3].add_patch(plt.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, ec="#E69F00", lw=1.5))
                ax[r, 3].text(x1, y1, f"pet {s:.2f}", color="white", fontsize=6, va="bottom", backgroundcolor="#E69F00")
        ax[r, 2].set_title(f"pet IoU {iou.iloc[i, 1]:.2f}", fontsize=7)
        ax[r, 3].set_title(f"pet IoU {iou.iloc[i, 2]:.2f}", fontsize=7)
        for a in ax[r]:
            a.axis("off")
    for a, t in zip(ax[0], ["TEST image", "ground truth\n(orange pet, blue border)", "U-Net prediction", "Mask R-CNN prediction"]):
        a.set_title(t + "\n" + a.get_title(), fontsize=8)
    save(fig, "fig_pred_segmentation")


def fig_accuracy_vs_cost():
    df = pd.read_csv(T / "accuracy_vs_cost.csv")
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    for k, (ms, g) in enumerate(df.groupby("milestone", sort=False)):
        ax[0].scatter(g.inference_ms_per_image, g.val_acc, s=24, color=COLOURS[k], label=ms)
        g2 = g.dropna(subset=["train_seconds"])
        if len(g2):
            ax[1].scatter(g2.train_seconds / 60, g2.val_acc, s=24, color=COLOURS[k], label=ms)
    ax[0].set(xscale="log", xlabel="inference time per image (ms, log scale)", ylabel="VAL accuracy",
              title="accuracy vs prediction cost, both milestones")
    ax[1].set(xlabel="training time (minutes, GPU)", ylabel="VAL accuracy", title="M2: accuracy vs training cost")
    ax[0].legend(fontsize=7); ax[1].legend(fontsize=7)
    save(fig, "fig_accuracy_vs_cost")


def main():
    for f in (fig_aug_examples, fig_curves_classifiers, fig_curves_search, fig_curves_segmentation, fig_search_hparams,
              fig_confusion, fig_pred_classification, fig_pred_segmentation, fig_accuracy_vs_cost):
        f()
        print("saved", f.__name__)


if __name__ == "__main__":
    main()
