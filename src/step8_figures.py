"""Step 8: every Milestone 1 figure -> results/figures/*.png"""
import json

import cv2
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from matplotlib.patches import Circle  # noqa: E402

import descriptors as d  # noqa: E402
from common import FIG, RES, TAB, class_names, load_splits, read_json  # noqa: E402
from preprocessing import histogram, preprocess  # noqa: E402
from step4_features import sift_descriptors  # noqa: E402

plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.dpi": 200, "savefig.bbox": "tight"})
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
BREEDS = ["Abyssinian", "Persian", "beagle", "pug"]
val = load_splits()["val"]
cache = np.load(RES.parent / "data" / "images_224.npy", mmap_mode="r")
ex = {b: np.asarray(cache[val[val.breed == b].iloc[0].cache_index]) for b in BREEDS}      # first VAL photo of each breed
pre, p = read_json("final_preprocessing.json")["config"], read_json("final_descriptor_params.json")
t12 = pd.read_csv(TAB / "table_1_2_feature_sets.csv").set_index("feature_set")


def save(fig, name):
    fig.savefig(FIG / name)
    plt.close(fig)
    print("saved", name)


def off(ax):
    ax.set_xticks([])
    ax.set_yticks([])


def image_and_histogram_grid(columns, name, title, percent):
    """2 example photos; per column: the image after a step, and its grey-level histogram below it."""
    fig, axes = plt.subplots(4, len(columns), figsize=(2.1 * len(columns) + 0.5, 7.6), gridspec_kw={"height_ratios": [3, 1.3, 3, 1.3]})
    for r, img in enumerate([ex["Abyssinian"], ex["beagle"]]):
        for c, (head, cfg) in enumerate(columns):
            out = preprocess(img, cfg)
            axes[2 * r, c].imshow(out, interpolation="nearest")
            off(axes[2 * r, c])
            axes[0, c].set_title(head)
            h = histogram(cv2.cvtColor(out, cv2.COLOR_RGB2GRAY))
            axes[2 * r + 1, c].fill_between(np.arange(256), 100 * h / h.sum() if percent else h, step="mid", color=C[0])
            axes[2 * r + 1, c].set_xlim(0, 255)
    fig.suptitle(title, x=0.01, ha="left")
    fig.tight_layout()
    save(fig, name)


base = dict(size=128, filter=None, contrast=None, normalize=False)
image_and_histogram_grid([("Baseline 128 px", base)] + [(t, {**base, **ch}) for t, ch in [
    ("Mean filter", {"filter": "mean"}), ("Gaussian filter", {"filter": "gaussian"}), ("Median filter", {"filter": "median"}),
    ("Hist. equalisation", {"contrast": "equalize"}), ("Contrast stretch", {"contrast": "stretch"}),
    ("Intensity norm.", {"normalize": True})]], "fig_1_1a_preprocessing_examples.png",
    "Effect of each preprocessing step (top: image, bottom: grey-level histogram)", False)
image_and_histogram_grid([("before (224 x 224 cache)" if s == 224 else f"after: {s} x {s}", {**base, "size": s})
                          for s in (224, 128, 96, 64)], "fig_1_1b_resizing.png",
                         "Resizing (histograms as % of pixels, so sizes are comparable)", True)

# 1-NN VAL accuracy for each preprocessing change
t = pd.read_csv(TAB / "table_1_1_preprocessing.csv").iloc[::-1]
fig, ax = plt.subplots(figsize=(7, 3.8))
ax.barh(t.config, 100 * t.val_acc_1nn, color=["#184f95" if c == read_json("final_preprocessing.json")["label"] else C[0] for c in t.config])
ax.axvline(100 * t.val_acc_1nn.iloc[-1], color="grey", linestyle="--", linewidth=1)
for i, v in enumerate(100 * t.val_acc_1nn):
    ax.text(v + 0.15, i, f"{v:.1f}%", va="center", fontsize=8)
ax.set_xlabel("VAL accuracy, 1-NN on all handcrafted features (%)")
ax.set_title("One preprocessing change at a time (darker = chosen, dashed = baseline)", loc="left")
save(fig, "fig_1_2_preprocessing_val_accuracy.png")

# colour / LBP histograms and GLCM statistics of 4 breeds
fig, axes = plt.subplots(4, 4, figsize=(12, 9.6), gridspec_kw={"width_ratios": [1, 1.6, 1.6, 1.6]})
glcm_rows = []
for r, breed in enumerate(BREEDS):
    img = preprocess(ex[breed], pre)
    g = d.grey(img)
    axes[r, 0].imshow(img, interpolation="nearest")
    off(axes[r, 0])
    axes[r, 0].set_ylabel(breed, rotation=0, ha="right", va="center", fontsize=10)
    for ch, row, col in zip("RGB", d.rgb_histograms(img, p["rgb_bins"]).reshape(3, -1), ["#e34948", "#008300", "#2a78d6"]):
        axes[r, 1].plot(row, color=col, marker="o", markersize=4, label=ch)
    axes[r, 2].bar(np.arange(p["hue_bins"]) * 360 / p["hue_bins"], d.hue_histogram(img, p["hue_bins"]),
                   width=360 / p["hue_bins"] * 0.8, align="edge", color=C[0])
    axes[r, 3].bar(np.arange(p["lbp_P"] + 2), d.lbp(g, {**p, "lbp_grid": 1}), color=C[0], width=0.7)
    q = d.quantize(g, p["glcm_levels"])
    stats = np.mean([d.glcm_props(d.glcm(q, p["glcm_levels"], 1, a)) for a in p["glcm_angles"]], axis=0)
    glcm_rows.append({"breed": breed, **dict(zip(["contrast", "homogeneity", "energy", "correlation", "entropy"], stats))})
axes[0, 1].set_title(f"RGB histograms ({p['rgb_bins']} bins)")
axes[0, 2].set_title(f"Hue histogram ({p['hue_bins']} bins, coloured pixels)")
axes[0, 3].set_title(f"Uniform LBP codes (P={p['lbp_P']}, R={p['lbp_R']:g}; last = non-uniform)")
axes[0, 1].legend(ncol=3, fontsize=8)
fig.tight_layout()
save(fig, "fig_1_3a_colour_lbp_by_breed.png")
g = pd.DataFrame(glcm_rows).set_index("breed")
g.round(4).to_csv(TAB / "glcm_examples_by_breed.csv")
ax = (g / g.max()).T.plot.bar(figsize=(8, 3.2), color=C, rot=0)
ax.set_ylabel("value / largest of the 4")
ax.set_title(f"GLCM statistics (distance 1, mean over the angles, {p['glcm_levels']} grey levels)", loc="left")
save(ax.figure, "fig_1_3b_glcm_by_breed.png")

# HOG, LBP and keypoint visualisations
fig, axes = plt.subplots(3, 4, figsize=(12, 9.3))
for r, breed in enumerate(["Abyssinian", "beagle", "pug"]):
    g = d.grey(preprocess(ex[breed], pre))
    hist, cell, segs = d.cell_histograms(g, p["hog_cell"], p["hog_bins"]), p["hog_cell"], []
    for (cy, cx, o), v in np.ndenumerate(hist / hist.max()):          # one line per bin, along the edge (gradient + 90 deg)
        th = np.deg2rad((o + 0.5) * 180 / p["hog_bins"] + 90)
        centre, half = np.array([(cx + 0.5) * cell - 0.5, (cy + 0.5) * cell - 0.5]), cell / 2 * 0.95 * v * np.array([np.cos(th), np.sin(th)])
        segs.append([centre - half, centre + half])
    kps, _ = sift_descriptors(ex[breed])
    axes[r, 0].imshow(ex[breed])
    axes[r, 1].imshow(g, cmap="gray", alpha=0.35)
    axes[r, 1].add_collection(LineCollection(segs, linewidths=1.6, colors=C[1]))
    im = axes[r, 2].imshow(d.lbp_codes(g, p["lbp_P"], p["lbp_R"]), cmap="Blues", vmin=0, vmax=p["lbp_P"] + 1)
    axes[r, 3].imshow(ex[breed])
    for kp in kps:
        axes[r, 3].add_patch(Circle(kp.pt, kp.size / 2, fill=False, color=C[1], linewidth=0.6))
    axes[r, 3].set_xlabel(f"{len(kps)} SIFT keypoints")
    axes[r, 0].set_ylabel(breed, rotation=0, ha="right", fontsize=10)
    for ax in axes[r]:
        off(ax)
fig.colorbar(im, ax=axes[:, 2], fraction=0.04, label="LBP code")
for ax, head in zip(axes[0], ["Image (224 px)", f"HOG ({pre['size']} px, {p['hog_cell']} px cells)",
                              f"LBP code map ({pre['size']} px)", "SIFT keypoints (circle = scale)"]):
    ax.set_title(head)
save(fig, "fig_1_7_hog_lbp_keypoints.png")

# descriptor settings, one at a time
t = pd.read_csv(TAB / "table_descriptor_params.csv")
keys = list(dict.fromkeys(t.family + ": " + t.parameter))
fig, axes = plt.subplots(3, 4, figsize=(12, 7.8))
for ax in axes.ravel()[len(keys):]:
    ax.set_visible(False)
for ax, key in zip(axes.ravel(), keys):
    sub = t[t.family + ": " + t.parameter == key]
    ax.bar(sub.value.astype(str), 100 * sub.val_acc_1nn, color=[C[1] if v == sub.val_acc_1nn.max() else C[0] for v in sub.val_acc_1nn])
    ax.set_title(key, loc="left", fontsize=9)
    ax.tick_params(axis="x", labelsize=7)
fig.suptitle("Descriptor settings, one at a time: VAL 1-NN accuracy (%) of that family alone, orange = best", x=0.01, ha="left")
fig.tight_layout()
save(fig, "fig_1_8_descriptor_settings.png")

# VAL accuracy versus K for every feature set
grid = pd.read_csv(TAB / "table_1_3_knn_grid.csv")
fig, axes = plt.subplots(3, 3, figsize=(11, 8), sharex=True)
for ax, name in zip(axes.ravel(), dict.fromkeys(grid.feature_set)):
    for i, metric in enumerate(("euclidean", "cosine")):
        s = grid[(grid.feature_set == name) & (grid.distance == metric)]
        ax.plot(s.K, 100 * s.val_acc, marker="o", color=C[i], label=metric.capitalize())
    ax.plot(1, 100 * t12.loc[name, "1nn_val_acc"], "s", color="grey", label="1-NN (Euclidean)")
    ax.plot(t12.loc[name, "knn_K"], 100 * t12.loc[name, "knn_val_acc"], "o", markersize=13, mfc="none", mec="k", label="chosen setting")
    ax.set_title(name, loc="left")
    ax.set_xticks([1, 3, 5, 9, 15])
axes[0, 0].legend(fontsize=7)
fig.supxlabel("K (neighbours)")
fig.supylabel("VAL accuracy (%)")
fig.tight_layout()
save(fig, "fig_1_4_val_accuracy_vs_K.png")

# VAL accuracy versus k for mRMR
t = pd.read_csv(TAB / "table_1_4_mrmr.csv")
fig, ax = plt.subplots(figsize=(5.5, 3.3))
ax.plot(t.k, 100 * t.val_acc, marker="o", color=C[0])
ax.axhline(100 * t12.loc["ALL", "knn_val_acc"], color="grey", linestyle="--", linewidth=1,
           label=f"all {t12.loc['ALL', 'n_features']} features")
ax.set_xticks(t.k)
ax.set(xlabel="k = number of features selected by mRMR", ylabel="VAL accuracy (%)")
ax.set_title(f"mRMR on ALL (K-NN K={t.knn_K[0]}, {t.knn_distance[0]})", loc="left")
ax.legend()
save(fig, "fig_1_5_mrmr_val_accuracy_vs_k.png")


# confusion matrices (rows normalised: share of each true breed's TEST images)
def confusion_plot(ax, key, labels=True):
    cm = np.load(RES / "confusion" / f"{key}_test.npy")
    im = ax.imshow(cm / np.maximum(cm.sum(1, keepdims=True), 1), cmap="Blues", vmin=0, vmax=1)
    ax.set_title(f"{pretty[key]}  (TEST acc {np.trace(cm) / cm.sum():.1%})", loc="left")
    off(ax)
    if labels:
        ax.set_xticks(range(37), class_names(), rotation=90, fontsize=5.5)
        ax.set_yticks(range(37), class_names(), fontsize=5.5)
        ax.set(xlabel="predicted breed", ylabel="true breed")
    return im


pretty = {n.split(" (")[0].replace(" ", "_").lower(): n for n in t12.index}
for key in pretty:
    fig, ax = plt.subplots(figsize=(7.2, 6.6))
    fig.colorbar(confusion_plot(ax, key), ax=ax, fraction=0.04, label="share of the true breed's TEST images")
    save(fig, f"fig_1_6_confusion_{key}.png")
fig, axes = plt.subplots(2, 2, figsize=(10, 9.5))
for ax, key in zip(axes.ravel(), ["all_handcrafted", "backbone", "bovw", "all"]):
    im = confusion_plot(ax, key, labels=False)
fig.colorbar(im, ax=axes, fraction=0.03, label="share of the true breed's TEST images (rows sum to 1)")
save(fig, "fig_1_6_confusion_overview.png")

# accuracy versus cost
cost = {m: json.loads((RES / "costs" / f"{m}.json").read_text()) for m in ("handcrafted", "backbone", "bovw")}
hand, bovw = cost["handcrafted"]["ms_per_image_total"], cost["bovw"]["sift_ms_per_image"] + cost["bovw"]["assign_ms_per_image"]
gpu = cost["backbone"]["gpu_ms_per_image"]
fig, ax = plt.subplots(figsize=(6.4, 3.8))
for lab, name, ms in [("All handcrafted", "All handcrafted", hand), ("BoVW (SIFT)", "BoVW (SIFT)", bovw),
                      ("Backbone, GPU", "Backbone (Swin-T)", gpu), ("Backbone, CPU", "Backbone (Swin-T)", cost["backbone"]["cpu_ms_per_image"]),
                      ("ALL (backbone on GPU)", "ALL", hand + bovw + gpu)]:
    acc = 100 * t12.loc[name, "knn_test_acc"]
    ax.plot(ms, acc, "o", markersize=9, color=C[1] if "CPU" in lab else C[0])
    ax.annotate(f"{lab}: {acc:.1f}%", (ms, acc), textcoords="offset points", xytext=(8, 6), fontsize=8)
ax.set(xscale="log", ylim=(0, 100), xlabel="feature extraction time per image (ms, log scale)", ylabel="TEST accuracy, tuned K-NN (%)")
ax.set_title("Milestone 1: accuracy versus cost", loc="left")
save(fig, "fig_1_9_accuracy_vs_cost.png")
