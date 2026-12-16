"""Checks of the parts we wrote ourselves. Run from the project folder:  python -m pytest -q tests"""
import numpy as np
import pytest
import torch
from sklearn.metrics import f1_score

from src import config
from src.classify import augment, build_model, warmup_cosine
from src.common import accuracy, confusion, load_splits, macro_f1, seg_scores
from src.instance import box_from_mask, pet_mask
from src.step5_compare_iou import pet_iou


def test_splits_are_the_milestone_1_splits():
    s = load_splits()
    assert [len(s[k]) for k in ("train", "val", "test")] == [2936, 744, 3669]
    assert not set(s["train"].image) & set(s["val"].image)
    assert not set(s["test"].image) & (set(s["train"].image) | set(s["val"].image))


def test_classification_metrics_match_sklearn():
    rng = np.random.default_rng(0)
    y, p = rng.integers(0, 37, 500), rng.integers(0, 37, 500)
    assert accuracy(y, p) == pytest.approx((y == p).mean())
    assert macro_f1(y, p) == pytest.approx(f1_score(y, p, average="macro", labels=range(37), zero_division=0))
    m = confusion(y, p, 37)
    assert m.sum() == 500 and np.trace(m) == (y == p).sum()


def test_iou_of_a_known_case():
    # true: 2 pet pixels, 2 background; predicted: 1 pet correct, 1 pet called background, 1 background called pet
    conf = np.array([[1, 1, 0], [1, 1, 0], [0, 0, 0]])
    s = seg_scores(conf)
    assert s["iou"][0] == pytest.approx(1 / 3) and s["iou"][1] == pytest.approx(1 / 3)
    assert np.isnan(s["iou"][2]) and s["miou"] == pytest.approx(1 / 3) and s["pixel_acc"] == 0.5


def test_mask_and_box_from_trimap():
    tri = np.ones((6, 8), dtype=np.uint8)          # 1 = background
    tri[1:4, 2:5] = 0                               # pet
    tri[4, 2:5] = 2                                 # border, merged into the pet instance
    m = pet_mask(tri)
    assert m.sum() == 12
    assert box_from_mask(m) == [2.0, 1.0, 5.0, 5.0]


def test_pet_iou_ignores_border():
    gt = np.zeros((1, 4, 4), bool); gt[0, :2] = True
    valid = np.ones((1, 4, 4), bool); valid[0, 2] = False
    pred = np.zeros((1, 4, 4), bool); pred[0, :3] = True      # row 2 is border: ignored
    inter, union = pet_iou(pred, gt, valid)
    assert inter[0] == 8 and union[0] == 8


def test_learning_rate_schedule():
    assert warmup_cosine(0, 100, 10) == pytest.approx(0.1)
    assert warmup_cosine(10, 100, 10) == pytest.approx(1.0)
    assert warmup_cosine(100, 100, 10) == pytest.approx(0.0)


def test_augment_keeps_shape_and_range():
    x = torch.rand(4, 3, 32, 32)
    y = augment(x, 1.0, torch.Generator().manual_seed(0))
    assert y.shape == x.shape and y.min() >= 0 and y.max() <= 1
    assert not torch.equal(y, x)


@pytest.mark.parametrize("name", ["resnet50", "swin_tiny", "convnext_tiny"])
def test_models_output_37_scores_and_freeze_the_stem(name):
    m = build_model(name, frozen_stages=1, pretrained=False)
    out = m(torch.randn(2, 3, config.CLS_SIZE, config.CLS_SIZE))
    assert out.shape == (2, 37)
    assert all(not p.requires_grad for mod in m.frozen_modules for p in mod.parameters())


def test_coco_ap_perfect_and_shifted_detections():
    from src.instance import box_from_mask, coco_ap, encode
    gts = []
    for k in range(3):
        m = np.zeros((64, 64), np.uint8)
        m[10 + k:40, 5:50 - k] = 1
        gts.append(m)
    perfect = [dict(boxes=torch.tensor([box_from_mask(m)]), scores=torch.tensor([0.9]), rles=[encode(m)]) for m in gts]
    ap = coco_ap(perfect, gts)
    assert ap["box_ap"] > 0.99 and ap["mask_ap"] > 0.99
    shifted = [dict(boxes=torch.tensor([[b[0] + 12, b[1], b[2] + 12, b[3]]]), scores=torch.tensor([0.9]),
                    rles=[encode(np.roll(m, 12, 1))]) for m in gts for b in [box_from_mask(m)]]
    ap = coco_ap(shifted, gts)
    assert 0.0 < ap["mask_ap"] < 0.9 and ap["mask_ap50"] > 0.99      # still a hit at IoU 0.5, not at strict thresholds
