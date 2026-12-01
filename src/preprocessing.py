"""Preprocessing from scratch. cv2 is used only for resizing, colour conversion and plain
2-D convolution (filter2D); kernels, median, histograms, equalisation, stretching and
normalisation are our own code. Every function takes and returns an RGB uint8 image."""
import cv2
import numpy as np


def to_uint8(x):
    return np.clip(np.rint(x), 0, 255).astype(np.uint8)


def convolve(img, kernel):
    return to_uint8(cv2.filter2D(img.astype(np.float32), -1, kernel, borderType=cv2.BORDER_REFLECT_101))


def mean_filter(img, k=3):
    return convolve(img, np.full((k, k), 1.0 / (k * k), np.float32))


def gaussian_filter(img, k=5, sigma=1.0):
    ax = np.arange(k, dtype=np.float32) - (k - 1) / 2.0
    xx, yy = np.meshgrid(ax, ax)
    kernel = np.exp(-(xx ** 2 + yy ** 2) / (2.0 * sigma ** 2))       # exp(-(x^2+y^2) / 2 sigma^2)
    return convolve(img, (kernel / kernel.sum()).astype(np.float32))


def median_filter(img, k=3):
    padded = np.pad(img, ((k // 2,) * 2, (k // 2,) * 2, (0, 0)), mode="reflect")
    windows = np.lib.stride_tricks.sliding_window_view(padded, (k, k), axis=(0, 1))
    return np.median(windows, axis=(-2, -1)).astype(np.uint8)


def histogram(channel):
    """Number of pixels at each grey value 0..255."""
    return np.bincount(channel.ravel(), minlength=256)[:256]


def equalize(img):
    """Histogram equalisation of brightness (V of HSV) only, so hues are kept:
    v -> round(255 (CDF(v) - CDF_min) / (N - CDF_min))."""
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    v = hsv[..., 2]
    cdf = np.cumsum(histogram(v))
    cdf_min = cdf[np.nonzero(cdf)[0][0]]
    if v.size != cdf_min:                                            # constant image: nothing to spread
        hsv[..., 2] = to_uint8((cdf - cdf_min) / (v.size - cdf_min) * 255.0)[v]
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)


def percentile(hist, q):
    """Smallest grey value v with at least q % of the pixels <= v."""
    return int(min(np.searchsorted(np.cumsum(hist) / hist.sum(), max(q / 100.0, 1e-12)), 255))


def stretch(img, low=2.0, high=98.0):
    """Per channel, map the 2nd..98th percentile range linearly onto 0..255."""
    out = img.copy()
    for c in range(3):
        h = histogram(img[..., c])
        lo, hi = percentile(h, low), percentile(h, high)
        if hi > lo:
            out[..., c] = to_uint8((img[..., c].astype(np.float32) - lo) * (255.0 / (hi - lo)))
    return out


def normalize(img, mean=128.0, std=48.0):
    """Per-image intensity normalisation: one a*x + b for all channels so the grey level has mean 128, std 48."""
    grey = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)
    a = std / grey.std() if grey.std() > 1e-6 else 1.0
    return to_uint8(a * img.astype(np.float32) + (mean - a * grey.mean()))


FILTERS = {"mean": mean_filter, "gaussian": gaussian_filter, "median": median_filter}
CONTRASTS = {"equalize": equalize, "stretch": stretch}


def preprocess(img, cfg):
    """cfg = {"size", "filter", "contrast", "normalize"}; order: resize -> filter -> contrast -> normalise."""
    s = cfg["size"]
    out = img if img.shape[:2] == (s, s) else cv2.resize(img, (s, s), interpolation=cv2.INTER_AREA)
    out = FILTERS[cfg["filter"]](out) if cfg.get("filter") else out
    out = CONTRASTS[cfg["contrast"]](out) if cfg.get("contrast") else out
    return normalize(out) if cfg.get("normalize") else out


def label(cfg):
    names = {"equalize": "hist. equalisation", "stretch": "contrast stretch"}
    return " + ".join([f"{cfg['size']}px"] + [f"{cfg['filter']} filter"] * bool(cfg.get("filter"))
                      + [names.get(cfg.get("contrast"), "")] * bool(cfg.get("contrast"))
                      + ["intensity norm."] * bool(cfg.get("normalize")))
