"""Core checks: our from-scratch code against scipy / scikit-image / scikit-learn / OpenCV, or a hand-worked case.
Those libraries are used ONLY here, as independent references. Run: python -m pytest -q"""
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
from scipy import stats
from scipy.spatial.distance import cdist
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern
from sklearn.metrics import f1_score
from sklearn.neighbors import KNeighborsClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import common as c  # noqa: E402
import descriptors as d  # noqa: E402
import preprocessing as pp  # noqa: E402

rng = np.random.default_rng(1)
smooth = cv2.resize(rng.integers(0, 256, (16, 16)).astype(np.uint8), (64, 64), interpolation=cv2.INTER_CUBIC)
rgb = rng.integers(0, 256, (64, 64, 3), dtype=np.uint8)


def test_filters_match_opencv_inside():
    inner = (slice(2, -2), slice(2, -2))
    assert np.abs(pp.mean_filter(rgb).astype(int) - cv2.blur(rgb, (3, 3))).max() <= 1
    assert np.array_equal(pp.median_filter(rgb)[inner], cv2.medianBlur(rgb, 3)[inner])
    assert np.abs(pp.gaussian_filter(rgb).astype(int) - cv2.GaussianBlur(rgb, (5, 5), 1.0, borderType=cv2.BORDER_REFLECT_101)).max() <= 1


def test_contrast_and_normalisation():
    dark = (rgb // 4).astype(np.uint8)                                 # values 0..63
    assert pp.stretch(dark).max() == 255 and pp.stretch(dark).min() == 0
    v = cv2.cvtColor(pp.equalize(dark), cv2.COLOR_RGB2HSV)[..., 2]
    assert v.max() >= 250                                              # brightness spread over 0..255
    g = cv2.cvtColor(pp.normalize(dark), cv2.COLOR_RGB2GRAY).astype(float)
    assert abs(g.mean() - 128) < 3 and abs(g.std() - 48) < 3


def test_colour_moments_and_histograms():
    x = rng.normal(size=1000)
    assert np.allclose(d.moments(x), [x.mean(), x.std(), stats.skew(x), stats.kurtosis(x)])
    assert np.allclose(d.rgb_histograms(rgb, 16).reshape(3, 16).sum(1), 1)
    red = np.zeros((4, 4, 3), np.uint8)
    red[..., 0] = 255
    assert d.hue_histogram(red, 18)[0] == 1 and not d.hue_histogram(np.full((4, 4, 3), 128, np.uint8), 18).any()


@pytest.mark.parametrize("P,R", [(8, 1.0), (16, 2.0), (24, 3.0)])
def test_lbp_matches_skimage(P, R):
    m = int(np.ceil(R)) + 1                                            # borders are handled differently
    ref = local_binary_pattern(smooth, P, R, method="uniform")
    assert np.mean(d.lbp_codes(smooth, P, R)[m:-m, m:-m] == ref[m:-m, m:-m]) > 0.99


@pytest.mark.parametrize("dist,angle", [(1, 0), (2, 45), (4, 90), (1, 135)])
def test_glcm_matches_skimage(dist, angle):
    q = d.quantize(smooth, 16)
    ref = graycomatrix(q.astype(np.uint8), [dist], [np.deg2rad(angle)], levels=16, symmetric=True, normed=True)
    ours = d.glcm(q, 16, dist, angle)
    assert np.allclose(ours, ref[:, :, 0, 0])
    for k, name in enumerate(("contrast", "homogeneity", "energy", "correlation")):
        assert d.glcm_props(ours)[k] == pytest.approx(graycoprops(ref, name)[0, 0])
    assert d.glcm_props(np.full((4, 4), 1 / 16))[4] == pytest.approx(4.0)   # 16 equal cells -> 4 bits


def test_hog():
    edge = np.zeros((32, 32), np.uint8)
    edge[16:] = 200                                                    # horizontal edge -> gradient at 90 deg
    assert np.argmax(d.cell_histograms(edge, 8, 9).sum((0, 1))) == 4   # bin 4 = 80..100 deg
    g = cv2.resize(smooth, (128, 128))
    norms = np.linalg.norm(d.hog_blocks(g, d.DEFAULTS).reshape(49, -1), axis=1)
    assert np.all((norms > 0.9) & (norms <= 1 + 1e-6))
    assert d.hog(g, d.DEFAULTS).shape == (1764,) and d.hog_pooled(g, d.DEFAULTS).shape == (144,)


@pytest.mark.parametrize("size", [64, 128])
def test_families_and_names(size):
    img = rng.integers(0, 256, (size, size, 3), dtype=np.uint8)
    f, names = d.extract(img), d.names(d.DEFAULTS, size)
    assert all(len(f[k]) == len(names[k]) for k in d.FAMILIES)
    assert np.array_equal(d.family_a(img), f["colour"])
    assert np.array_equal(d.family_b(img), np.concatenate([f["lbp"], f["glcm"]]))
    assert np.array_equal(d.family_c(img), np.concatenate([f["hog"], f["hog_pooled"]]))


def test_knn_and_metrics():
    X, Q = rng.normal(size=(50, 6)), rng.normal(size=(20, 6))
    y = rng.integers(0, 5, 50)
    assert np.allclose(c.distances(Q, X), cdist(Q, X)) and np.allclose(c.distances(Q, X, "cosine"), cdist(Q, X, "cosine"))
    Xt, Xq = c.standardise(X, Q)
    assert np.array_equal(c.knn(X, y, Q, 1), KNeighborsClassifier(1).fit(Xt, y).predict(Xq))
    D = np.array([[0.1, 0.2, 0.3, 0.4, 0.5]])                          # 3 different labels: tie -> nearest wins
    assert c.vote(D, np.array([7, 8, 9, 8, 9]), 3)[0] == 7
    assert c.vote(D, np.array([7, 8, 9, 8, 9]), 5)[0] == 8             # 8 and 9 tie with 2 votes; 8 is nearer
    p = rng.integers(0, 37, 300)
    t = rng.integers(0, 37, 300)
    assert c.macro_f1(t, p) == pytest.approx(f1_score(t, p, average="macro", labels=range(37), zero_division=0))


def test_split_is_disjoint_and_stratified():
    s = c.load_splits()
    assert not set(s["train"].image) & set(s["val"].image) and not set(s["train"].image) & set(s["test"].image)
    share = s["val"].class_id.value_counts() / (s["val"].class_id.value_counts() + s["train"].class_id.value_counts())
    assert len(share) == 37 and share.between(0.15, 0.25).all()
