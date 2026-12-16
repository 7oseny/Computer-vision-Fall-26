"""Architecture block diagrams (SVG) for the report: input/output sizes, parameters per block, and
which blocks are frozen, fine-tuned or new. Parameter counts are read from the real models."""
import html

import segmentation_models_pytorch as smp
import torchvision

from src.classify import build_model
from src.instance import build_maskrcnn

STYLE = {"frozen": ("#e6f0fc", "#2a78d6"), "tuned": ("#fdf1d8", "#b07b00"), "new": ("#fdebe3", "#eb6834"),
         "io": ("#f4f3ef", "#898781")}


def count(*modules):
    return sum(p.numel() for m in modules for p in m.parameters())


def svg(blocks, title):
    """blocks: list of (name, shape text, params or None, status). Drawn left to right, wrapping after 6."""
    w, h, gap, per_row = 118, 62, 16, 6
    rows = (len(blocks) + per_row - 1) // per_row
    width, height = per_row * (w + gap), rows * (h + 34) + 34
    out = [f'<svg viewBox="0 0 {width} {height}" width="100%" xmlns="http://www.w3.org/2000/svg" '
           f'font-family="Segoe UI, sans-serif" font-size="10">',
           '<defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" '
           'orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="#52514e"/></marker></defs>',
           f'<text x="2" y="13" font-weight="600" font-size="11">{html.escape(title)}</text>']
    for i, (name, shape, params, status) in enumerate(blocks):
        r, c = divmod(i, per_row)
        x, y = c * (w + gap) + 2, r * (h + 34) + 24
        fill, stroke = STYLE[status]
        out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="5" fill="{fill}" stroke="{stroke}" stroke-width="1.3"/>')
        out.append(f'<text x="{x + w / 2}" y="{y + 18}" text-anchor="middle" font-weight="600">{html.escape(name)}</text>')
        out.append(f'<text x="{x + w / 2}" y="{y + 34}" text-anchor="middle" fill="#52514e">{html.escape(shape)}</text>')
        if params is not None:
            out.append(f'<text x="{x + w / 2}" y="{y + 50}" text-anchor="middle" fill="#52514e">{f"{params / 1e6:.2f} M params" if params >= 1e5 else f"{params / 1e3:.1f} K params"}</text>')
        if i + 1 < len(blocks):
            if c + 1 < per_row:
                out.append(f'<line x1="{x + w}" y1="{y + h / 2}" x2="{x + w + gap - 2}" y2="{y + h / 2}" stroke="#52514e" marker-end="url(#ah)"/>')
            else:
                out.append(f'<path d="M{x + w / 2},{y + h} V{y + h + 17} H{w / 2 + 2} V{y + h + 32}" fill="none" stroke="#52514e" marker-end="url(#ah)"/>')
    out.append("</svg>")
    return "".join(out)


LEGEND = ('<div class="small"><span style="color:#2a78d6">■</span> frozen (ImageNet / COCO weights kept) &nbsp; '
          '<span style="color:#b07b00">■</span> pretrained, fine-tuned &nbsp; '
          '<span style="color:#eb6834">■</span> new, trained from scratch &nbsp; '
          '<span style="color:#898781">■</span> input / output</div>')


def classifiers(frozen_stages=1):
    out = {}
    m = build_model("resnet50", frozen_stages, pretrained=False)
    st = lambda k: "frozen" if k < frozen_stages else "tuned"
    out["resnet50"] = svg([("input", "3 × 224 × 224", None, "io"),
                           ("stem: 7×7 conv + pool", "64 × 56 × 56", count(m.conv1, m.bn1), "frozen"),
                           ("stage 1 (3 blocks)", "256 × 56 × 56", count(m.layer1), st(0)),
                           ("stage 2 (4 blocks)", "512 × 28 × 28", count(m.layer2), st(1)),
                           ("stage 3 (6 blocks)", "1024 × 14 × 14", count(m.layer3), st(2)),
                           ("stage 4 (3 blocks)", "2048 × 7 × 7", count(m.layer4), st(3)),
                           ("global avg pool", "2048", 0, "tuned"),
                           ("head: dropout + linear", "2048 → 37", count(m.fc), "new"),
                           ("softmax", "37 breed probabilities", None, "io")],
                          "ResNet-50 (bottleneck residual CNN)")
    m = build_model("swin_tiny", frozen_stages, pretrained=False)
    out["swin_tiny"] = svg([("input", "3 × 224 × 224", None, "io"),
                            ("4×4 patch embedding", "56 × 56 × 96", count(m.patch_embed), "frozen"),
                            ("stage 1 (2 blocks)", "56 × 56 × 96", count(m.layers[0]), st(0)),
                            ("merge + stage 2 (2)", "28 × 28 × 192", count(m.layers[1]), st(1)),
                            ("merge + stage 3 (6)", "14 × 14 × 384", count(m.layers[2]), st(2)),
                            ("merge + stage 4 (2)", "7 × 7 × 768", count(m.layers[3]), st(3)),
                            ("norm + avg pool", "768", count(m.norm), "tuned"),
                            ("head: dropout + linear", "768 → 37", count(m.head), "new"),
                            ("softmax", "37 breed probabilities", None, "io")],
                           "Swin-Tiny (shifted-window self-attention, 7 × 7 windows)")
    m = build_model("convnext_tiny", frozen_stages, pretrained=False)
    out["convnext_tiny"] = svg([("input", "3 × 224 × 224", None, "io"),
                                ("stem: 4×4 conv, /4", "96 × 56 × 56", count(m.stem), "frozen"),
                                ("stage 1 (3 blocks)", "96 × 56 × 56", count(m.stages[0]), st(0)),
                                ("stage 2 (3 blocks)", "192 × 28 × 28", count(m.stages[1]), st(1)),
                                ("stage 3 (9 blocks)", "384 × 14 × 14", count(m.stages[2]), st(2)),
                                ("stage 4 (3 blocks)", "768 × 7 × 7", count(m.stages[3]), st(3)),
                                ("avg pool + norm", "768", count(m.head.norm), "tuned"),
                                ("head: dropout + linear", "768 → 37", count(m.head.fc), "new"),
                                ("softmax", "37 breed probabilities", None, "io")],
                               "ConvNeXt-Tiny (7×7 depthwise convolutions, LayerNorm, inverted bottlenecks)")
    return out


def unet():
    m = smp.Unet("resnet34", encoder_weights=None, classes=3)
    e = m.encoder
    return svg([("input", "3 × 256 × 256", None, "io"),
                ("encoder stem", "64 × 128 × 128", count(e.conv1, e.bn1), "tuned"),
                ("encoder stage 1", "64 × 64 × 64", count(e.layer1), "tuned"),
                ("encoder stage 2", "128 × 32 × 32", count(e.layer2), "tuned"),
                ("encoder stage 3", "256 × 16 × 16", count(e.layer3), "tuned"),
                ("encoder stage 4", "512 × 8 × 8", count(e.layer4), "tuned"),
                ("decoder: 5 up-blocks", "+ skips → 16 × 256²", count(m.decoder), "new"),
                ("segmentation head", "3 × 256 × 256", count(m.segmentation_head), "new"),
                ("argmax per pixel", "pet / bg / border", None, "io")],
               "U-Net with a ResNet-34 encoder (ImageNet); skip connections from each encoder stage to the decoder")


def maskrcnn():
    m = build_maskrcnn(pretrained=False)
    b, rh = m.backbone, m.roi_heads
    trunk = b.body
    frozen = [trunk.conv1, trunk.layer1]                           # torchvision default: trainable_backbone_layers=3
    tuned = [trunk.layer2, trunk.layer3, trunk.layer4]
    return svg([("input", "3 × 256 × 256", None, "io"),
                ("stem + stage 1", "256 × 64 × 64", count(*frozen), "frozen"),
                ("ResNet-50 stages 2–4", "/8 … /32", count(*tuned), "tuned"),
                ("FPN", "5 maps × 256 ch", count(b.fpn), "tuned"),
                ("RPN", "anchors → proposals", count(m.rpn), "tuned"),
                ("RoIAlign", "7² / 14² per box", 0, "tuned"),
                ("box head", "conv + FC → 1024", count(rh.box_head), "tuned"),
                ("box predictor", "2 classes + box deltas", count(rh.box_predictor), "new"),
                ("mask head", "256 × 14 × 14", count(rh.mask_head), "tuned"),
                ("mask predictor", "2 × 28 × 28", count(rh.mask_predictor), "new"),
                ("output", "boxes, scores, masks", None, "io")],
               "Mask R-CNN, ResNet-50 FPN v2 (COCO-pretrained), new box and mask predictors for background + pet")
