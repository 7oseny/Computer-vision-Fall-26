"""Builds report/m2_report.html and report/m2_report.pdf from results/ (run after the pipeline).

    python report/build_m2_report.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import diagrams  # noqa: E402
from report_lib import CSS, figure, table, to_pdf  # noqa: E402
from src import config  # noqa: E402
from src.common import class_names, load_splits  # noqa: E402

T, L, P = config.TABLES_DIR, config.LOGS_DIR, config.PREDS_DIR
F = "../results/figures/"
REPO = "https://github.com/7oseny/Computer-vision-Fall-26"
MEMBERS = [("Ahmed Ayman", "23P0300", "B. The three classifiers and their cost (Table 2.1, block diagrams, confusion matrices)"),
           ("Abdallah Mohamed Elhoseny Metwally", "24P0155", "C. Hyperparameter search and accuracy vs cost (Table 2.4, search figures, demo notebook)"),
           ("Mohammed Sayem Ahmed", "23P0368", "E. Instance segmentation and the pet-IoU comparison (Table 2.3, comparison figure)"),
           ("Rana Ali Othman Ali", "17P8243", "A. Data and training core (caches, batches, augmentation, training loop, tests, reproducibility)"),
           ("Amr Nour El Din Kamal El Shayal", "20P4885", "D. Semantic segmentation (Table 2.2, U-Net, segmentation curves)")]
NICE = {"resnet50": "ResNet-50", "swin_tiny": "Swin-Tiny", "convnext_tiny": "ConvNeXt-Tiny"}


def pct(x, d=1):
    return f"{100 * x:.{d}f}%"


def load():
    d = {n: pd.read_csv(T / f"{n}.csv") for n in (
        "table_2_1_classifiers", "table_2_2_semantic", "table_2_3_instance", "table_2_4_search",
        "classifier_trials", "search_final", "pet_iou_comparison", "accuracy_vs_cost")}
    d["search_choice"] = json.loads((L / "search_choice.json").read_text())
    d["hardware"] = json.loads((config.M1_DIR / "hardware.json").read_text())
    d["logs"] = {p.stem: json.loads(p.read_text()) for p in L.glob("*.json") if "choice" not in p.stem}
    d["splits"] = load_splits()
    d["per_image"] = pd.read_csv(P / "pet_iou_per_image.csv")
    for k in ("table_2_1_classifiers", "classifier_trials", "search_final"):
        d[k]["model"] = d[k]["model"].replace(NICE)               # readable network names in the text and tables
    return d


# ============================================================== header and summary
def header(d):
    t21 = d["table_2_1_classifiers"]
    best = t21[t21.note.str.contains("random search")].iloc[0]        # the final model, chosen on VAL only
    m1 = t21[t21.run == "m1-final"].iloc[0]
    sem = d["table_2_2_semantic"].set_index("stage").loc["chosen (TEST)"]
    ins = d["table_2_3_instance"].set_index("stage").loc["chosen (TEST)"]
    pi = d["pet_iou_comparison"].set_index("model")
    names = ", ".join(n for n, _, _ in MEMBERS)
    kpi = lambda v, l: f'<div class="kpi"><div class="v">{v}</div><div class="l">{l}</div></div>'
    return f"""
<h1>Milestone 2: Fine-tuned Networks and Segmentation on Oxford-IIIT Pet</h1>
<div class="sub">CSE480/482 Machine Vision, Fall 26 · {names}<br>Code: <a href="{REPO}">{REPO}</a> (tag <code>m2-final</code>)</div>
<div class="kpis">
{kpi(pct(best.test_acc), f"breed accuracy on TEST of the final model ({best.model}, chosen on VAL), vs {pct(m1.test_acc)} in Milestone 1")}
{kpi(f"{sem.miou:.3f}", "U-Net TEST mean IoU (pet / background / border)")}
{kpi(f"{ins.mask_ap50:.3f}", f"Mask R-CNN TEST mask AP@0.50 (AP@[.5:.95] {ins.mask_ap:.3f})")}
{kpi(f"{pi.loc['U-Net (semantic)', 'mean_iou']:.3f} / {pi.loc['Mask R-CNN (instance)', 'mean_iou']:.3f}", "pet IoU on TEST: U-Net / Mask R-CNN")}
</div>"""


def summary(d):
    t21 = d["table_2_1_classifiers"]
    step1 = t21[t21.note.str.contains("best of 4")].sort_values("val_acc", ascending=False)
    tuned = t21[t21.note.str.contains("random search")].iloc[0]
    m1 = t21[t21.run == "m1-final"].iloc[0]
    base = step1.iloc[0]
    sem = d["table_2_2_semantic"].set_index("stage").loc["chosen (TEST)"]
    ins = d["table_2_3_instance"].set_index("stage").loc["chosen (TEST)"]
    pi = d["pet_iou_comparison"].set_index("model")
    u, m = pi.loc["U-Net (semantic)"], pi.loc["Mask R-CNN (instance)"]
    winner = "U-Net" if u.mean_iou > m.mean_iou else "Mask R-CNN"
    gain = tuned.test_acc - base.test_acc
    order = ", ".join(f"{r.model} {pct(r.val_acc)}" for r in step1.itertuples())
    return f"""
<h2>1. Summary</h2>
<ul>
<li><b>Fine-tuning beats Milestone 1.</b> All three ImageNet-pretrained networks, fine-tuned with one shared protocol,
are more accurate than Milestone 1's best pipeline (frozen Swin-Tiny features + K-NN, {pct(m1.test_acc)} TEST accuracy).
VAL accuracy of the best trial of each network: {order}. The VAL winner, {base.model}, reaches {pct(base.test_acc)} on TEST
(macro-F1 {base.test_macro_f1:.3f}). On TEST the order changes ({', '.join(f"{r.model} {pct(r.test_acc)}" for r in step1.sort_values('test_acc', ascending=False).itertuples())}),
but all three lie within {100 * (step1.test_acc.max() - step1.test_acc.min()):.1f} points, inside the ±0.8-point uncertainty of a TEST accuracy:
the three architectures are statistically tied.</li>
<li><b>Random search.</b> 20 trials over 7 hyperparameters on {base.model}, judged on VAL. The chosen trial reaches
{pct(tuned.val_acc)} VAL and {pct(tuned.test_acc)} TEST accuracy ({'+' if gain >= 0 else ''}{100 * gain:.1f} points vs step 1 on TEST,
{'within' if abs(gain) < 0.008 else 'larger than'} the ±0.8-point TEST noise).</li>
<li><b>Semantic segmentation.</b> A U-Net with a pretrained ResNet-34 encoder reaches TEST mean IoU {sem.miou:.3f}
(pet {sem.iou_pet:.3f}, background {sem.iou_background:.3f}, border {sem.iou_border:.3f}; pixel accuracy {pct(sem.pixel_acc)}).
The thin, uncertain border class is the hardest.</li>
<li><b>Instance segmentation.</b> COCO-pretrained Mask R-CNN with new one-class heads: TEST box AP@0.50 {ins.box_ap50:.3f},
mask AP@0.50 {ins.mask_ap50:.3f}; the strict AP@[.5:.95] is {ins.box_ap:.3f} (box) and {ins.mask_ap:.3f} (mask).</li>
<li><b>Which segmenter draws the better pet?</b> On the same 3,662 TEST images, with border pixels ignored, the mean pet IoU is
{u.mean_iou:.3f} for the U-Net and {m.mean_iou:.3f} for Mask R-CNN: the {winner} is better on average; the U-Net wins on
{int(pi.loc['U-Net better on (images)', 'images'])} images and Mask R-CNN on {int(pi.loc['Mask R-CNN better on (images)', 'images'])}.</li>
<li><b>Cost.</b> Fine-tuning costs minutes of GPU training per network instead of none (Milestone 1 only extracted features),
but prediction stays a few milliseconds per image; Figure 11 plots accuracy against cost for every configuration of both milestones.</li>
</ul>"""


# ============================================================== data and protocol
def section_data(d):
    s = d["splits"]
    sizes = pd.DataFrame([dict(split=k.upper(), images=len(v),
                               per_breed=f"{v.groupby('class_id').size().min()}–{v.groupby('class_id').size().max()}")
                          for k, v in s.items()])
    fitted = pd.DataFrame([
        ("network weights, BatchNorm statistics", "TRAIN", "—"),
        ("epoch to keep (early stopping), learning rate of each network", "VAL", "step 1"),
        ("winning network of step 1", "VAL", "step 1"),
        ("random-search trial", "VAL", "step 2"),
        ("U-Net and Mask R-CNN learning rate and epoch", "VAL", "steps 3, 4"),
        ("every number in the TEST columns", "TEST, evaluated once at the end", "steps 2–6"),
        ("input normalisation (mean / std)", "ImageNet values, not fitted on our data", "—")],
        columns=["what", "fitted / chosen on", "where"])
    hw = d["hardware"]
    logs = d["logs"]
    budget = pd.DataFrame([
        ("step 1: 3 networks × 4 learning rates", sum(v["train_seconds"] for k, v in logs.items() if k.rsplit("_t", 1)[0] in NICE)),
        ("step 2: random search, 20 trials", sum(v["train_seconds"] for k, v in logs.items() if k.startswith("search_t"))),
        ("step 3: U-Net, 3 trials", sum(v["train_seconds"] for k, v in logs.items() if k.startswith("unet_t"))),
        ("step 4: Mask R-CNN, 2 trials", sum(v["train_seconds"] for k, v in logs.items() if k.startswith("maskrcnn_t")))],
        columns=["stage", "training seconds"])
    budget["minutes"] = budget["training seconds"] / 60
    total_h = budget["training seconds"].sum() / 3600
    return f"""
<h2>2. Data and splits</h2>
<p><b>Data.</b> Oxford-IIIT Pet: 7,349 photos of 37 breeds, each with a breed label and a trimap
(1 = pet, 2 = background, 3 = border). We use <b>exactly Milestone 1's split</b> (the same index files in <code>splits/</code>):
the official test list is TEST; the official trainval list is split into TRAIN and VAL, stratified by breed, with image
numbers grouped in blocks of 30 so near-duplicate photos of one animal do not straddle TRAIN and VAL.</p>
{table(sizes, rename={'per_breed': 'images per breed (min–max)'})}
<p><b>How the index files are used.</b> <code>splits/train.csv</code>, <code>val.csv</code> and <code>test.csv</code> (columns
<code>image</code>, <code>class_id</code>, <code>breed</code>, <code>species</code>, <code>cache_index</code>) are copied unchanged from
Milestone 1 and are the only place any step takes its images from (<code>src/common.py: load_splits</code>). <code>cache_index</code> is the
row of each photo in the cached image and trimap arrays, so every classifier and segmenter sees exactly the same photos in the same split.</p>
<p><b>Inputs.</b> Classification uses 224 × 224 photos (the pretraining size). Segmentation uses 256 × 256 photos (area interpolation)
and 256 × 256 trimaps resized with <b>nearest-neighbour</b> so every pixel keeps a valid class. All resized arrays are cached once
(<code>step0_cache.py</code>).</p>
<p><b>A defect in the masks.</b> 14 trimaps are entirely background (annotation errors: not a single pet pixel, e.g.
<code>keeshond_7</code>, <code>saint_bernard_108</code>). They have no pet to segment or box, so they are left out of every
segmentation training and evaluation: 6 TRAIN, 1 VAL and 7 TEST images, leaving 2,930 / 743 / 3,662. Classification uses all images
(their breed labels are correct).</p>
<h2>3. Protocol</h2>
<p><b>What was fitted on which split.</b> TRAIN only trains weights; every choice is made on VAL; TEST is used once.</p>
{table(fitted)}
<p><b>Seeds and hardware.</b> Seed 42 for Python, NumPy, PyTorch, batch order and augmentation. {hw['gpu']} ({hw['gpu_memory_gb']:.0f} GB),
{hw['cpu']}, {hw['ram_gb']} GB RAM, PyTorch {hw['torch']}. GPU arithmetic is not bit-exact between runs, so a rerun can differ in the
last digits.</p>
<p><b>Time budget.</b> Total training time of all runs: {total_h:.1f} GPU hours.</p>
{table(budget, digits={'training seconds': 0, 'minutes': 1})}
<p><b>Reproducing the results.</b></p>{section_repro()}"""


# ============================================================== methods
def section_methods(d):
    proto = config.CLS_PROTOCOL
    return f"""
<h2 class="page-break">4. Methods</h2>
<p>The block diagrams, sizes and frozen / fine-tuned / new parts of every network are in Section 5.</p>
<h3>4.1 Classification: one protocol for three networks</h3>
<p>Each network starts from ImageNet-1k weights; its 1000-class layer is replaced by a new linear layer with 37 outputs
(after an optional dropout). The stem and the first stage are <b>frozen</b>: they detect edges, colours and textures that are
useful for any photo, freezing them saves memory and reduces over-fitting on 2,936 TRAIN photos. Frozen BatchNorm layers stay in
evaluation mode so their statistics do not drift. Everything else is <b>fine-tuned</b>.</p>
<p>All three networks share the same protocol, so differences come from the architectures:
AdamW (weight decay {proto['weight_decay']}), cross-entropy with label smoothing {proto['label_smoothing']}, batch {proto['batch_size']},
{proto['warmup_epochs']} warm-up epoch then cosine decay of the learning rate, at most {proto['epochs']} epochs with early stopping
after {proto['patience']} epochs without a better VAL accuracy (the best epoch is kept), mixed precision (float16) with gradient scaling.
Augmentation on TRAIN only, on the GPU: random-resized crop (60–100 % of the area, aspect 3/4–4/3), horizontal flip, brightness /
contrast / saturation × 0.8–1.2. The only setting tried per network is the learning rate: 3e-5, 1e-4, 3e-4, 1e-3 (4 trials,
limit 8). The training and evaluation loops are our own (<code>src/classify.py</code>).</p>
<p><b>Why these three.</b> They are about the same size (24–28 M parameters) and pretrained on the same ImageNet-1k data, and
represent three design families: a classic residual CNN (ResNet-50), a hierarchical vision transformer with windowed
self-attention (Swin-Tiny, also Milestone 1's frozen backbone, so the gain from fine-tuning is directly visible) and a CNN
modernised with transformer design choices (ConvNeXt-Tiny).</p>

<h3>4.2 Random search on the step-1 winner</h3>
<p>Seven hyperparameters are drawn independently for each of 20 trials (limit 30): learning rate log-uniform 1e-5–1e-3, weight decay
log-uniform 1e-3–0.3, label smoothing 0–0.2, head dropout 0–0.5, augmentation strength 0.25–1.5, frozen stages 0–3, batch size
16/32/48; the rest of the protocol is unchanged. Random search tests a new value of every hyperparameter in every trial, so the few
that matter are explored at 20 values instead of the 2–3 a grid of the same cost allows. Scale-like settings are drawn on a log
scale because their effect depends on the order of magnitude. The trial with the best VAL accuracy is evaluated on TEST once.</p>

<h3>4.3 Semantic segmentation: U-Net</h3>
<p>Three classes per pixel: pet, background, border (trimap values minus 1). U-Net with a ResNet-34 encoder pretrained on ImageNet
(<code>segmentation_models_pytorch</code>); the decoder upsamples back to 256 × 256 and concatenates the encoder map of the same size at
each step (skip connections), so fine outline detail lost in the 8 × 8 bottleneck is restored. Loss: pixel-wise cross-entropy.
AdamW, cosine schedule, batch 16, at most 20 epochs, early stopping on VAL mean IoU (patience 5), learning rates 1e-4, 3e-4, 1e-3.
Augmentation: the <b>same</b> random crop and flip for the photo (bilinear) and its mask (nearest-neighbour), brightness on the photo only.</p>

<h3>4.4 Instance segmentation: Mask R-CNN</h3>
<p>torchvision's Mask R-CNN (ResNet-50 + FPN, v2) pretrained on COCO, whose 80 classes include cat and dog. The box predictor and the
mask predictor are replaced by new ones for two classes (0 = background, 1 = pet). Targets come from the trimap with one rule:
<b>instance mask = pet + border pixels</b> (the border is the animal's outline) and the box is the tightest box around that mask; each
photo holds one pet. The same 256 × 256 photos as the U-Net are used, with the model's internal resize fixed at 256. The model's own
multi-task loss is used (RPN objectness and box, classification, box regression, mask); the loop is ours. SGD with momentum 0.9,
cosine schedule, batch 4, horizontal flips, at most 8 epochs with early stopping on VAL mask AP@[.5:.95], learning rates 0.005 and
0.02. torchvision keeps the stem and first ResNet stage frozen by default. Box and mask AP are computed with pycocotools.</p>

<h3>4.5 Comparing the two segmenters</h3>
<p>Fixed before looking at TEST: ground-truth pet = trimap pet pixels; <b>border pixels are ignored</b> (left out of intersection and
union) because they are uncertain and the two models treat them differently; the U-Net's pet = pixels predicted pet or border (matching
Mask R-CNN's training rule); Mask R-CNN's pet = union of the masks (probability ≥ 0.5) of detections scoring ≥ 0.5 (empty if none).
We report the mean per-image IoU over the 3,662 TEST images with a real mask, the pooled IoU, and how many images each model wins.</p>"""


# ============================================================== network architectures
def section_architectures(d):
    t21 = d["table_2_1_classifiers"].set_index("run")
    ch = d["search_choice"]["chosen"]
    un, mr = d["logs"]["unet_t2"], d["logs"]["maskrcnn_t1"]
    m = lambda run: f"{t21.loc[run, 'params_m']:.1f} / {t21.loc[run, 'trainable_params_m']:.1f}"
    nets = pd.DataFrame([
        ("Swin-Tiny, frozen (Milestone 1 backbone, the K-NN baseline in Table 2.1)", "3 × 224 × 224", "768-number feature vector", m("m1-final"),
         "ImageNet-1k (timm)", "everything", "nothing", "none: K-NN on the features"),
        ("ResNet-50 (step 1)", "3 × 224 × 224", "37 breed probabilities", m("resnet50_t1"),
         "ImageNet-1k (torchvision V2)", "stem + stage 1", "stages 2–4", "dropout + linear 2048 → 37"),
        ("Swin-Tiny (step 1)", "3 × 224 × 224", "37 breed probabilities", m("swin_tiny_t1"),
         "ImageNet-1k (timm)", "patch embedding + stage 1", "stages 2–4, final norm", "dropout + linear 768 → 37"),
        ("ConvNeXt-Tiny (step 1)", "3 × 224 × 224", "37 breed probabilities", m("convnext_tiny_t2"),
         "ImageNet-1k (timm)", "stem + stage 1", "stages 2–4, head norm", "dropout + linear 768 → 37"),
        ("ResNet-50 tuned (step 2, final model)", "3 × 224 × 224", "37 breed probabilities", m("search_t16"),
         "ImageNet-1k (torchvision V2)", f"stem + stages 1–{ch['frozen_stages']}", f"stages {ch['frozen_stages'] + 1}–4",
         f"dropout {ch['dropout']:.2f} + linear 2048 → 37"),
        ("U-Net, ResNet-34 encoder", "3 × 256 × 256", "3 class scores per pixel (256 × 256)", f"{un['params'] / 1e6:.1f} / {un['params'] / 1e6:.1f}",
         "encoder: ImageNet-1k", "nothing", "encoder", "decoder + 3-class segmentation head"),
        ("Mask R-CNN, ResNet-50 FPN v2", "3 × 256 × 256", "boxes, scores, 28 × 28 masks per detection", f"{mr['params'] / 1e6:.1f} / {mr['trainable_params'] / 1e6:.1f}",
         "COCO (torchvision)", "stem + stage 1 (torchvision default)", "stages 2–4, FPN, RPN, box and mask heads", "box predictor + mask predictor for 2 classes (background, pet)")],
        columns=["network", "input", "output", "params / trainable (M)", "pretrained on", "frozen", "fine-tuned", "new (head attached)"])
    dg = diagrams.classifiers()
    return f"""
<h2 class="page-break">5. Network architectures</h2>
<p>Every network used in Milestone 2, with what is pretrained, frozen, fine-tuned and new. The block diagrams below give each block's
output size and number of parameters.</p>
{table(nets)}
<div class="caption"><b>Network summary.</b> Networks used in Milestone 2. Trainable = parameters updated during training (frozen ones are excluded).</div>
{dg['resnet50']}{dg['swin_tiny']}{dg['convnext_tiny']}{diagrams.LEGEND}
<div class="caption"><b>Figure 1.</b> Classifier block diagrams with output sizes and parameters per block, as trained in step 1
(stem + stage 1 frozen). The tuned model of step 2 freezes {ch['frozen_stages']} stage(s) instead. Milestone 1's frozen backbone is the
Swin-Tiny diagram with every block frozen and no head: the pooled 768 numbers after “norm + avg pool” are its feature vector.</div>
{diagrams.unet()}
<div class="caption"><b>Figure 2.</b> U-Net block diagram. Every layer is trained; the encoder starts from ImageNet weights.</div>
{diagrams.maskrcnn()}
<div class="caption"><b>Figure 3.</b> Mask R-CNN block diagram (orange: the two new predictors).</div>"""


# ============================================================== results
def section_classifiers(d):
    t21 = d["table_2_1_classifiers"].copy()
    m1 = t21[t21.run == "m1-final"].iloc[0]
    step1 = t21[t21.note.str.contains("best of 4")]
    best = step1.loc[step1.val_acc.idxmax()]
    fastest = step1.loc[step1.inference_ms_per_image.idxmin()]
    cheapest = step1.loc[step1.train_seconds.idxmin()]
    trials = d["classifier_trials"]
    worst = trials.loc[trials.best_val_acc.idxmin()]
    n_early = int((trials.epochs_run < config.CLS_PROTOCOL["epochs"]).sum())
    show = t21[["model", "note", "lr", "val_acc", "test_acc", "test_macro_f1", "params_m", "trainable_params_m", "size_mb",
                "train_seconds", "inference_ms_per_image"]]
    names = class_names()
    cm_new = np.load(P / f"{best.run}_test_confusion.npy")
    cm_old = np.load(config.M1_DIR / "backbone_knn_test_confusion.npy")
    off = cm_old.copy(); np.fill_diagonal(off, 0)
    pairs = np.dstack(np.unravel_index(np.argsort(off.ravel())[::-1][:4], off.shape))[0]
    pair_txt = "; ".join(f"{names[i]} → {names[j]}: {cm_old[i, j]} → {cm_new[i, j]}" for i, j in pairs)
    off_new = cm_new.copy(); np.fill_diagonal(off_new, 0)
    n_better = int(sum(cm_new[i, j] < cm_old[i, j] for i, j in pairs))
    i, j = np.unravel_index(off_new.argmax(), off_new.shape)
    errs = ", ".join(f"{r.model} {int(np.load(P / f'{r.run}_test_confusion.npy').sum() - np.trace(np.load(P / f'{r.run}_test_confusion.npy')))}" for r in step1.itertuples())
    return f"""
<h2 class="page-break">6. Results</h2>
<h3>6.1 Classification. Table 2.1: classifiers on TEST with their cost</h3>
{table(show, pct_cols=('val_acc', 'test_acc'), digits={'lr': 5, 'params_m': 1, 'trainable_params_m': 1, 'size_mb': 0, 'train_seconds': 0, 'inference_ms_per_image': 2, 'test_macro_f1': 3},
       rename={'lr': 'chosen lr', 'val_acc': 'VAL acc', 'test_acc': 'TEST acc', 'test_macro_f1': 'TEST macro-F1', 'params_m': 'params (M)',
               'trainable_params_m': 'trainable (M)', 'size_mb': 'size (MB)', 'train_seconds': 'train (s)', 'inference_ms_per_image': 'inference (ms/img)'},
       highlight=lambda r: r.model == best.model and 'best of 4' in r.note)}
<div class="caption"><b>Table 2.1.</b> Each fine-tuned network's best learning rate on VAL (step 1, “chosen lr”), the tuned winner (step 2) and the
best Milestone 1 pipeline. Training time = sum of the epochs actually run (Milestone 1: extracting the TRAIN features, nothing is learned).
Inference = GPU, batch 32, after warm-up, per image. Size = float32 weights. One TEST image = 0.03 points; the 95 % interval of a TEST
accuracy near 93 % is about ±0.8 points.</div>
<p><b>Interpretation.</b> Every fine-tuned network beats Milestone 1's frozen-feature K-NN ({pct(m1.test_acc)}): the best,
{best.model}, by {100 * (best.test_acc - m1.test_acc):.1f} points. Milestone 1 compared new photos with stored TRAIN features made for
ImageNet's classes; fine-tuning adapts all deeper layers to the small differences between our 37 breeds. The three architectures end
within {100 * (step1.val_acc.max() - step1.val_acc.min()):.1f} VAL points of each other, about the size of the noise
(one VAL image = 0.13 points), and on TEST the order even reverses ({', '.join(f"{r.model} {pct(r.test_acc)}" for r in step1.sort_values('test_acc', ascending=False).itertuples())}).
We still report the network chosen on VAL, as the protocol requires; picking by TEST would make its score optimistic. On this data and
budget the architecture family matters less than pretraining and the learning rate: the worst trial overall ({worst.model} at lr {worst.lr:g}, {pct(worst.best_val_acc)} VAL) shows that too large a step
damages the pretrained features. On cost, {cheapest.model} trains fastest ({cheapest.train_seconds:.0f} s) and {fastest.model} predicts
fastest ({fastest.inference_ms_per_image:.2f} ms per image); all are a few milliseconds per photo, so any could serve in real time.</p>
{figure(F + 'fig_curves_classifiers.png', '<b>Figure 4.</b> TRAIN (dashed) and VAL (solid) loss and accuracy of the 12 step-1 trials.')}
<p><b>Interpretation.</b> The smallest learning rate (3e-5) starts slowest (after one epoch the new head has barely moved) but ends
highest for ResNet-50 and Swin-Tiny; medium rates (1e-4, 3e-4) are good after one epoch but peak lower; the largest rate (1e-3) is
noisy and peaks lowest, because its large steps disturb the pretrained features. Every run reaches 98–100 % TRAIN accuracy while VAL
stays near 85–94 %: the network can memorise 2,936 photos, and augmentation, label smoothing and early stopping (which ended
{n_early} of the 12 runs before the 15-epoch budget) keep that over-fitting in check.</p>
{figure(F + 'fig_confusion.png', '<b>Figure 5.</b> TEST confusion matrices (row-normalised): the three fine-tuned networks (step 1), the tuned winner (step 2) and Milestone 1.')}
<p><b>Interpretation.</b> All five matrices are dominated by the diagonal. Off-diagonal TEST images: {errs}, against
{int(off.sum())} for Milestone 1 (the differences are just their TEST accuracies again: one image = 0.03 points).
Below, the step-1 winner ({best.model}) is compared with Milestone 1 ({int(off_new.sum())} vs {int(off.sum())} errors). Milestone 1's four largest confusions, and their counts before → after
fine-tuning: {pair_txt}. {n_better} of the 4 shrink, most strongly the spotted cats (Abyssinian / Bengal / Egyptian Mau), whose coat
patterns fine-tuned features separate better. The largest remaining confusion is {names[i]} → {names[j]} ({cm_new[i, j]} images), which
grew: these two terrier breeds are nearly identical in build and coat and are confused even by people, so the network trades errors
between them rather than resolving them. Remaining errors are between visually similar breeds, a property of the breeds rather than of
the pipeline.</p>
{figure(F + 'fig_pred_classification.png', '<b>Figure 6.</b> TEST photos with true and predicted breed: correct (top) and wrong (bottom, red).')}
<p><b>Interpretation.</b> The wrong predictions are mostly plausible look-alikes, photos where the animal is small, partly hidden or
unusually lit, i.e. cases where even a person would hesitate between two breeds.</p>"""


def section_search(d):
    t24 = d["table_2_4_search"].copy()
    fin = d["search_final"].iloc[0]
    ch = d["search_choice"]["chosen"]
    show = t24[["trial", "lr", "weight_decay", "label_smoothing", "dropout", "aug_strength", "frozen_stages", "batch_size",
                "best_val_acc", "best_epoch", "train_seconds", "chosen", "test_acc", "test_macro_f1"]]
    good = t24[t24.best_val_acc >= t24.best_val_acc.quantile(0.75)]
    bad = t24[t24.best_val_acc <= t24.best_val_acc.quantile(0.25)]
    corr = {c: np.corrcoef(np.log10(t24[c]) if c in ("lr", "weight_decay") else t24[c], t24.best_val_acc)[0, 1]
            for c in ("lr", "weight_decay", "label_smoothing", "dropout", "aug_strength", "frozen_stages", "batch_size")}
    top = sorted(corr, key=lambda c: -abs(corr[c]))[:2]
    return f"""
<h3>6.2 Hyperparameter tuning. Table 2.4: random search on {fin.model}</h3>
{table(show, pct_cols=('best_val_acc', 'test_acc'), digits={'test_macro_f1': 3, 'lr': 6, 'weight_decay': 4, 'label_smoothing': 3, 'dropout': 3, 'aug_strength': 2, 'train_seconds': 0},
       rename={'best_val_acc': 'VAL acc', 'best_epoch': 'best epoch', 'train_seconds': 'train (s)', 'test_acc': 'TEST acc',
               'label_smoothing': 'label smooth.', 'aug_strength': 'aug.', 'frozen_stages': 'frozen', 'batch_size': 'batch',
               'weight_decay': 'w. decay', 'test_macro_f1': 'TEST macro-F1'},
       highlight=lambda r: bool(r.chosen))}
<div class="caption"><b>Table 2.4.</b> All 20 trials, chosen on VAL accuracy (highlighted); TEST accuracy and macro-F1 are evaluated only for the chosen trial, once.
Step-1 baseline: {fin.baseline_run}, VAL {pct(fin.baseline_val_acc)}.</div>
<p><b>Interpretation.</b> VAL accuracy spans {pct(t24.best_val_acc.min())}–{pct(t24.best_val_acc.max())}. The chosen trial
(lr {ch['lr']:.2g}, weight decay {ch['weight_decay']:.2g}, {ch['frozen_stages']} frozen stage(s), batch {ch['batch_size']}) reaches
{pct(fin.val_acc)} VAL vs {pct(fin.baseline_val_acc)} for the step-1 setting, and {pct(fin.test_acc)} TEST accuracy
(macro-F1 {fin.test_macro_f1:.3f}). The difference to the step-1 setting is a few VAL images, and picking the best of 20 trials
favours a lucky draw, so the honest reading is that step 1's simple protocol was already close to the best this budget finds.
The best quarter of the trials have learning rates {good.lr.min():.1e}–{good.lr.max():.1e}, the worst quarter
{bad.lr.min():.1e}–{bad.lr.max():.1e}. The two hyperparameters most correlated with VAL accuracy are {top[0]} (r = {corr[top[0]]:+.2f})
and {top[1]} (r = {corr[top[1]]:+.2f}); the others show no clear trend in these ranges.</p>
{figure(F + 'fig_search_hparams.png', '<b>Figure 7.</b> VAL accuracy of each trial against each hyperparameter (chosen trial circled).')}
<p><b>Interpretation.</b> A clear trend in a panel means the setting matters; a flat cloud means it hardly matters in the range searched.
The learning-rate panel shows the strongest structure, as in step 1.</p>
{figure(F + 'fig_curves_search.png', '<b>Figure 8.</b> VAL accuracy and TRAIN loss per epoch of the 20 search trials (chosen trial in blue).')}
<p><b>Interpretation.</b> Every trial drives the TRAIN loss down and reaches near-100 % TRAIN accuracy; what separates them is VAL
accuracy, which is set mainly by the learning rate (the trials sampled above about 2e-4 plateau lowest). Early stopping ends every
trial before the budget, so the 20 trials cost about {t24.train_seconds.sum() / 60:.0f} minutes of training in total.</p>"""


def section_segmentation(d):
    t22 = d["table_2_2_semantic"].copy()
    t23 = d["table_2_3_instance"].copy()
    s = t22.set_index("stage")
    val, test = s.loc["chosen (VAL)"], s.loc["chosen (TEST)"]
    i = t23.set_index("stage")
    iv, it = i.loc["chosen (VAL)"], i.loc["chosen (TEST)"]
    pi = d["pet_iou_comparison"].copy()
    pim = pi.set_index("model")
    u, m = pim.loc["U-Net (semantic)"], pim.loc["Mask R-CNN (instance)"]
    per = d["per_image"]
    empty = int((np.load(P / "instance_test_masks.npy").reshape(len(per), -1).sum(1) == 0).sum())
    return f"""
<h3>6.3 Semantic segmentation. Table 2.2: semantic segmentation (U-Net)</h3>
{table(t22, digits={'lr': 4, 'train_seconds': 0, 'params_m': 1, 'size_mb': 0, 'inference_ms_per_image': 2},
       rename={'miou': 'mean IoU', 'iou_pet': 'IoU pet', 'iou_background': 'IoU bg', 'iou_border': 'IoU border', 'pixel_acc': 'pixel acc',
               'train_seconds': 'train (s)', 'inference_ms_per_image': 'ms/img', 'params_m': 'params (M)', 'size_mb': 'MB', 'best_epoch': 'best ep.'})}
<div class="caption"><b>Table 2.2.</b> Trials on VAL, then the chosen model on VAL and TEST.</div>
<p><b>Interpretation.</b> TEST mean IoU is {test.miou:.3f} ({val.miou:.3f} on VAL: no sign of over-fitting to the VAL choice).
Background ({test.iou_background:.3f}) and pet ({test.iou_pet:.3f}) are segmented well; the border ({test.iou_border:.3f}) is much harder:
it is a band a few pixels wide whose position is uncertain by definition, a 1-pixel shift of the predicted outline turns many border pixels
into errors, and it holds few pixels so the averaged loss pays it little attention. Pixel accuracy ({pct(test.pixel_acc)}) is far higher
than mean IoU because it is dominated by the large, easy background, which is why mean IoU is the main metric.</p>
<h3>6.4 Instance segmentation. Table 2.3: instance segmentation (Mask R-CNN)</h3>
{table(t23, digits={'lr': 3, 'train_seconds': 0, 'params_m': 1, 'size_mb': 0, 'inference_ms_per_image': 2},
       rename={'box_ap': 'box AP', 'box_ap50': 'box AP50', 'mask_ap': 'mask AP', 'mask_ap50': 'mask AP50', 'train_seconds': 'train (s)',
               'inference_ms_per_image': 'ms/img', 'params_m': 'params (M)', 'size_mb': 'MB', 'best_epoch': 'best ep.'})}
<div class="caption"><b>Table 2.3.</b> AP = AP@[0.50:0.95] (COCO), AP50 = AP@0.50. Trials on VAL, then the chosen model on VAL and TEST.</div>
<p><b>Interpretation.</b> At IoU 0.50 the detector is nearly perfect (TEST box AP50 {it.box_ap50:.3f}, mask AP50 {it.mask_ap50:.3f}):
every photo holds one large pet and the COCO pretraining already knows cats and dogs. The strict AP@[.5:.95] is lower
(box {it.box_ap:.3f}, mask {it.mask_ap:.3f}) because at thresholds of 0.85–0.95 almost every pixel must match; masks are predicted at
28 × 28 inside each box and then stretched, so fur outlines are smoothed. Mask AP is {'higher' if it.mask_ap > it.box_ap else 'lower'} than
box AP here: a box is fixed by four extreme points, so a missed tail tip, ear or paw moves it a lot, while the same thin parts are only a
few pixels of a large mask. VAL and TEST agree (mask AP {iv.mask_ap:.3f} vs {it.mask_ap:.3f}).</p>
{figure(F + 'fig_curves_segmentation.png', '<b>Figure 9.</b> TRAIN loss and VAL score per epoch: U-Net (top) and Mask R-CNN (bottom).')}
<p><b>Interpretation.</b> Both models reach most of their VAL score in the first epochs, again thanks to pretraining (U-Net VAL mean IoU
above 0.75 after one epoch, Mask R-CNN mask AP about 0.79). The U-Net never triggered early stopping: VAL mean IoU still crept up by
about 0.001 per epoch at the end of the 20-epoch budget, so a longer run might add a little. The largest U-Net learning rate (1e-3) stays
2 points lower throughout. Mask R-CNN's VAL mask AP flattens after about 5 epochs.</p>
<h3>6.5 Pet IoU: U-Net vs Mask R-CNN on the same TEST images</h3>
{table(pi, digits={'mean_iou': 3, 'median_iou': 3, 'pooled_iou': 3},
       rename={'mean_iou': 'mean IoU', 'median_iou': 'median IoU', 'pooled_iou': 'pooled IoU', 'images_iou_below_0_5': 'images IoU < 0.5'})}
<div class="caption"><b>Table 6.5.</b> Pet-class IoU per image, border pixels ignored (rule in Section 4.5), the 3,662 TEST images with a real mask.</div>
<p><b>Interpretation.</b> Mean pet IoU is {u.mean_iou:.3f} for the U-Net and {m.mean_iou:.3f} for Mask R-CNN
(pooled {u.pooled_iou:.3f} vs {m.pooled_iou:.3f}). The U-Net predicts every pixel at full resolution with skip connections, so it follows
fur outlines more closely; Mask R-CNN's 28 × 28 mask per box is smoother, but everything it predicts lies inside a detected box, so it
rarely adds stray pet pixels far from the animal. Mask R-CNN found no pet above score 0.5 on {empty} TEST images (IoU 0 there).
Images with IoU below 0.5: {int(u.images_iou_below_0_5)} (U-Net) and {int(m.images_iou_below_0_5)} (Mask R-CNN), typically pets that fill
the frame, are partly hidden, or blend with a similar background. The U-Net is also far cheaper: {test.inference_ms_per_image:.1f} ms per
image vs {it.inference_ms_per_image:.0f} ms for the two-stage Mask R-CNN ({test.params_m:.1f} M vs {it.params_m:.1f} M parameters).
For one pet per photo the U-Net is the better choice; Mask R-CNN's strength, separating several animals, is not needed here.</p>
{figure(F + 'fig_pred_segmentation.png', '<b>Figure 10.</b> TEST photos: ground truth, U-Net prediction and Mask R-CNN prediction (box, score, mask) with each pet IoU.', half=True)}
<p><b>Interpretation.</b> On typical photos both masks match the animal; the differences are at the outline (ears, tails, fur) where the
U-Net is sharper, and on cluttered photos where the U-Net may label background patches as pet while Mask R-CNN stays within its box.</p>"""


HAND = ("Colour", "LBP", "GLCM", "HOG", "handcrafted")


def section_cost(d):
    a = d["accuracy_vs_cost"]
    m1 = a[a.milestone == "M1"]
    m2 = a[a.milestone != "M1"]
    return f"""
<h3>6.6 Accuracy vs cost, both milestones</h3>
{figure(F + 'fig_accuracy_vs_cost.png', '<b>Figure 11.</b> VAL accuracy against inference time per image (left) and training time (right), every configuration of both milestones.')}
<p><b>Interpretation.</b> Milestone 1's handcrafted features are cheap but weak (best VAL {pct(m1[m1.config.str.contains('|'.join(HAND))].val_acc.max())});
the frozen Swin features lift K-NN to {pct(m1.val_acc.max())} at about 3 ms per image; adding the handcrafted and BoVW columns to them (ALL) costs about
{m1[m1.config == 'K-NN on ALL'].inference_ms_per_image.iloc[0]:.0f} ms per image and lowers VAL to {pct(m1[m1.config == 'K-NN on ALL'].val_acc.iloc[0])}. Fine-tuned networks reach up to
{pct(m2.val_acc.max())} VAL ({int((m2.val_acc > m1.val_acc.max()).sum())} of {len(m2)} Milestone 2 configurations beat Milestone 1's best;
the rest are the largest learning rates) and predict in 1–1.6 ms per image, faster than Milestone 1, which also had to search all TRAIN
features. The price is one to three minutes of GPU training per run. Within Milestone 2 more cost does not buy accuracy, so a deployment
would pick the cheapest network within the noise of the best: ResNet-50, the fastest at inference.</p>"""


def section_discussion(d):
    t21 = d["table_2_1_classifiers"]
    m1 = t21[t21.run == "m1-final"].iloc[0]
    step1 = t21[t21.note.str.contains("best of 4")]
    t22 = d["table_2_2_semantic"].set_index("stage").loc["chosen (TEST)"]
    t23 = d["table_2_3_instance"].set_index("stage").loc["chosen (TEST)"]
    hours = sum(v["train_seconds"] for v in d["logs"].values()) / 3600
    return f"""
<h2>7. Discussion</h2>
<p><b>What worked.</b> Pretraining is the biggest factor everywhere: fine-tuned classifiers beat Milestone 1's frozen features, and both
segmenters reach most of their final quality in the first epochs. Keeping the data on the GPU with GPU augmentation made each classifier
epoch take 8–15 s on a laptop GPU, which made 32 classifier runs plus the segmentation runs affordable.</p>
<p><b>What did not matter much, and why.</b> The architecture family: the three classifiers have the same size and the same ImageNet
pretraining, and with 744 VAL images a difference under about 1–2 points cannot be told apart from noise. Beyond the learning rate, most
hyperparameters of the search: step 1's protocol already used sensible values for them, so the search could only move the score by a few
VAL images.</p>
<p><b>Accuracy versus cost.</b> Milestone 2 moves the cost from prediction to training. Milestone 1 trained nothing but needed
{m1.inference_ms_per_image:.1f} ms per photo (Swin features plus a search over all TRAIN features); the fine-tuned networks cost 1–3 GPU
minutes of training each ({hours:.1f} GPU hours for every run of this milestone) and answer in
{step1.inference_ms_per_image.min():.1f}–{step1.inference_ms_per_image.max():.1f} ms with about 3 points more accuracy. Paying more did
not buy accuracy: the slower Swin-Tiny is not more accurate than ResNet-50, the 20 search trials did not improve TEST, and Mask R-CNN
({t23.inference_ms_per_image:.0f} ms per image) draws a slightly worse pet than the U-Net ({t22.inference_ms_per_image:.1f} ms).
The cheapest good choices are ResNet-50 for breeds and the U-Net for the pet mask.</p>
<p><b>Limitations.</b> One seed per configuration (no error bars over seeds); differences under about 1 point on TEST or 2 points on VAL
are within noise. Only the learning rate was tuned for the segmentation models. The border class is uncertain by definition, so its IoU
is a weak target. The pet-IoU comparison depends on the stated rule (border ignored, 0.5 thresholds).</p>
<p><b>Next steps.</b> Several seeds per setting; Dice or class-weighted loss for the border; test-time augmentation; a joint model that
classifies the breed from the segmented pet.</p>"""


def section_repro():
    return """
<ul>
<li>Code, tests and this report: the repository above, tag <code>m2-final</code>. <code>python run_all.py</code> runs steps 0–7 in order
(each step resumes from saved runs); <code>python run_all.py 6 7</code> rebuilds every table and figure from saved results;
<code>python report/build_m2_report.py</code> rebuilds this report.</li>
<li>Every run saves its settings, per-epoch curves, timings and peak GPU memory to <code>results/logs/&lt;run&gt;.json</code>.</li>
<li><code>notebooks/demo.ipynb</code> reproduces Table 2.2 in a few minutes, also from a fresh clone: the chosen U-Net checkpoint is in the repository (<code>checkpoints/unet_t2.pt</code>) and the notebook downloads the data and builds the cache if they are missing.</li>
<li><code>python -m pytest -q tests</code>: unit tests of the metrics, masks and boxes from trimaps, AP, pet IoU, the learning-rate schedule,
the augmentation and the three networks.</li>
</ul>"""


def section_contributions():
    rows = "".join(f"<tr><td>{i}</td><td>{n}</td><td>{s}</td><td>{r}</td></tr>" for i, (n, s, r) in enumerate(MEMBERS, 1))
    return f"""
<h2>8. Individual contributions</h2>
<table><tr><th>#</th><th>Name</th><th>Student ID</th><th>Part of Milestone 2</th></tr>{rows}</table>
<p class="small">Each member also wrote the report sections and interpretive paragraphs of their part; the summary and discussion were written together.</p>
<h2>Appendix: augmentation</h2>
{figure(F + 'fig_aug_examples.png', '<b>Figure A1.</b> TRAIN photos and two random augmentations of each (crop, flip, colour jitter).')}
<p><b>Interpretation.</b> Each augmented copy still clearly shows the same breed, but the crop, the side the animal faces and the colours
change every time, so the network cannot memorise exact pixels of the 2,936 TRAIN photos; this is one of the three guards against
over-fitting seen in Figure 4.</p>"""


def main():
    d = load()
    body = "".join([header(d), summary(d), section_data(d), section_methods(d), section_architectures(d), section_classifiers(d),
                    section_search(d), section_segmentation(d), section_cost(d), section_discussion(d), section_contributions()])
    page = f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>Milestone 2 report</title><style>{CSS}</style></head><body>{body}</body></html>"
    out = Path(__file__).resolve().parent
    (out / "m2_report.html").write_text(page, encoding="utf-8")
    to_pdf(out / "m2_report.html", out / "m2_report.pdf", config.ROOT / ".cache" / "edge_profile")
    print("wrote", out / "m2_report.html", "and .pdf")


if __name__ == "__main__":
    main()
