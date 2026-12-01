"""Method 1: handcrafted descriptors from scratch with NumPy (cv2 only for colour conversion).
Family A colour (moments, RGB histograms, hue histogram), family B texture (uniform LBP, GLCM),
family C gradients (HOG with block normalisation, pooled HOG). Each returns a 1-D feature vector;
each *_names() gives (name, how it is computed) for every value, for the feature dictionary."""
import cv2
import numpy as np

DEFAULTS = dict(rgb_bins=16, hue_bins=18, lbp_P=8, lbp_R=1.0, lbp_grid=4, glcm_levels=32, glcm_distances=(1, 2, 4),
                glcm_angles=(0, 45, 90, 135), hog_cell=16, hog_block=2, hog_bins=9, hog_pool=4)
FAMILIES = ("colour", "lbp", "glcm", "hog", "hog_pooled")


def grey(img):
    return cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)


def cells(n, grid):
    """grid equal slices of 0..n."""
    e = np.linspace(0, n, grid + 1).astype(int)
    return [slice(e[i], e[i + 1]) for i in range(grid)]


# ============================================================ A: colour
def moments(x):
    """mean, std, skewness E[(x-m)^3]/s^3, excess kurtosis E[(x-m)^4]/s^4 - 3."""
    x = x.astype(np.float64).ravel()
    d = x - x.mean()
    var = np.mean(d ** 2)
    s = np.sqrt(var)
    if s < 1e-8:
        return x.mean(), 0.0, 0.0, 0.0
    return x.mean(), s, np.mean(d ** 3) / s ** 3, np.mean(d ** 4) / var ** 2 - 3.0


def hsv01(img):
    return cv2.cvtColor(img, cv2.COLOR_RGB2HSV).astype(np.float32) / np.array([180.0, 255.0, 255.0], np.float32)


def rgb_histograms(img, bins):
    idx = (img.astype(np.int32) * bins) // 256
    return (np.concatenate([np.bincount(idx[..., c].ravel(), minlength=bins) for c in range(3)])
            / idx[..., 0].size).astype(np.float32)


def hue_histogram(img, bins):
    """Hue of the pixels that have a colour (S and V >= 10 %); hue of grey / black / white is meaningless."""
    hsv = hsv01(img)
    mask = (hsv[..., 1] >= 0.1) & (hsv[..., 2] >= 0.1)
    if not mask.any():
        return np.zeros(bins, np.float32)
    idx = np.minimum((hsv[..., 0][mask] * bins).astype(np.int32), bins - 1)
    return (np.bincount(idx, minlength=bins) / mask.sum()).astype(np.float32)


def colour(img, p):
    chans = np.concatenate([img.astype(np.float32) / 255.0, hsv01(img)], axis=2)       # R G B H S V in [0, 1]
    m = np.array([v for c in range(6) for v in moments(chans[..., c])], np.float32)
    return np.concatenate([m, rgb_histograms(img, p["rgb_bins"]), hue_histogram(img, p["hue_bins"])])


def colour_names(p):
    w, hw = 256 / p["rgb_bins"], 360 / p["hue_bins"]
    return ([(f"colour_{c}_{m}", f"{m} of channel {c} over all pixels ({'RGB' if c in 'RGB' else 'HSV'} scaled to [0,1])")
             for c in "RGBHSV" for m in ("mean", "std", "skewness", "kurtosis")]
            + [(f"colour_hist_{c}_bin{b:02d}", f"fraction of pixels with {c} in [{b * w:.0f}, {(b + 1) * w:.0f})")
               for c in "RGB" for b in range(p["rgb_bins"])]
            + [(f"colour_hue_bin{b:02d}", f"fraction of coloured pixels (S>=0.1, V>=0.1) with hue in "
                                          f"[{b * hw:.0f}, {(b + 1) * hw:.0f}) degrees") for b in range(p["hue_bins"])])


# ============================================================ B: texture
def lbp_codes(g, P=8, R=1.0):
    """Uniform LBP code per pixel (0..P+1). P neighbours on a circle of radius R (bilinear interpolation);
    bit = neighbour >= centre. <= 2 bit changes around the circle -> 'uniform', code = number of 1-bits;
    every other pattern -> P+1."""
    g = g.astype(np.float64)
    H, W = g.shape
    pad = int(np.ceil(R)) + 1
    gp = np.pad(g, pad, mode="edge")
    at = lambda y, x: gp[pad + y: pad + y + H, pad + x: pad + x + W]         # noqa: E731  image shifted by (y, x)
    bits = np.empty((P, H, W), np.uint8)
    for p in range(P):
        dy, dx = round(-R * np.sin(2 * np.pi * p / P), 5), round(R * np.cos(2 * np.pi * p / P), 5)
        y0, x0 = int(np.floor(dy)), int(np.floor(dx))
        fy, fx = dy - y0, dx - x0
        top = (1 - fx) * at(y0, x0) + fx * at(y0, x0 + 1)
        bottom = (1 - fx) * at(y0 + 1, x0) + fx * at(y0 + 1, x0 + 1)
        bits[p] = (1 - fy) * top + fy * bottom - g >= 0
    changes = np.abs(np.diff(bits.astype(np.int8), axis=0)).sum(0) + (bits[0] != bits[-1])
    return np.where(changes <= 2, bits.sum(0), P + 1).astype(np.int32)


def lbp(g, p):
    """Normalised code histogram of the whole image, then of each cell of a grid x grid layout."""
    codes, nb, grid = lbp_codes(g, p["lbp_P"], p["lbp_R"]), p["lbp_P"] + 2, p["lbp_grid"]
    blocks = [codes] + ([codes[r, c] for r in cells(codes.shape[0], grid) for c in cells(codes.shape[1], grid)]
                        if grid > 1 else [])
    return np.concatenate([np.bincount(b.ravel(), minlength=nb) / b.size for b in blocks]).astype(np.float32)


def lbp_names(p):
    P, R, grid = p["lbp_P"], p["lbp_R"], p["lbp_grid"]
    meaning = {0: "all neighbours darker (bright spot)", P: "all neighbours at least as bright (dark spot or flat area)",
               P + 1: "non-uniform patterns (noise / complex texture)"}
    out = [(f"lbp_full_code{k:02d}", f"fraction of all pixels with uniform LBP(P={P},R={R}) code {k}: "
            + meaning.get(k, f"uniform pattern with {k} brighter neighbours (edge / corner)")) for k in range(P + 2)]
    return out + [(f"lbp_cell_r{r}c{c}_code{k:02d}", f"fraction of pixels in grid cell (row {r}, col {c}) of a "
                   f"{grid}x{grid} grid with uniform LBP(P={P},R={R}) code {k}")
                  for r in range(grid if grid > 1 else 0) for c in range(grid) for k in range(P + 2)]


def glcm(q, levels, d, angle):
    """Symmetric normalised co-occurrence matrix: P(i, j) = share of pixel pairs (level i, level j) that are
    d pixels apart at `angle` (row offset round(sin a * d), column offset round(cos a * d))."""
    dr, dc = int(np.rint(np.sin(np.deg2rad(angle)) * d)), int(np.rint(np.cos(np.deg2rad(angle)) * d))
    H, W = q.shape
    a = q[max(0, -dr):min(H, H - dr), max(0, -dc):min(W, W - dc)]
    b = q[max(0, -dr) + dr:min(H, H - dr) + dr, max(0, -dc) + dc:min(W, W - dc) + dc]
    m = np.bincount((a * levels + b).ravel(), minlength=levels ** 2).reshape(levels, levels).astype(np.float64)
    return (m + m.T) / (m + m.T).sum()


def glcm_props(P):
    """contrast, homogeneity, energy, correlation, entropy."""
    i, j = np.indices(P.shape)
    mi, mj = np.sum(i * P), np.sum(j * P)
    si, sj = np.sqrt(np.sum(P * (i - mi) ** 2)), np.sqrt(np.sum(P * (j - mj) ** 2))
    corr = 1.0 if min(si, sj) < 1e-15 else np.sum(P * (i - mi) * (j - mj)) / (si * sj)
    nz = P[P > 0]
    return np.array([np.sum(P * (i - j) ** 2), np.sum(P / (1.0 + (i - j) ** 2)), np.sqrt(np.sum(P ** 2)), corr,
                     -np.sum(nz * np.log2(nz))])


def quantize(g, levels):
    return (g.astype(np.int32) * levels) // 256


def glcm_features(g, p):
    q, L = quantize(g, p["glcm_levels"]), p["glcm_levels"]
    return np.concatenate([glcm_props(glcm(q, L, d, a)) for d in p["glcm_distances"]
                           for a in p["glcm_angles"]]).astype(np.float32)


def glcm_names(p):
    return [(f"glcm_d{d}_a{a}_{s}", f"GLCM {s} for pixel pairs {d} px apart at {a} degrees "
             f"(grey quantised to {p['glcm_levels']} levels, symmetric)")
            for d in p["glcm_distances"] for a in p["glcm_angles"]
            for s in ("contrast", "homogeneity", "energy", "correlation", "entropy")]


# ============================================================ C: gradients
def cell_histograms(g, cell, bins):
    """(cells_y, cells_x, bins) orientation histograms. Gradients by central differences [-1, 0, 1];
    each pixel votes its magnitude, split linearly between the 2 nearest of `bins` bins over 0..180 deg."""
    g = g.astype(np.float32)
    gx, gy = np.zeros_like(g), np.zeros_like(g)
    gx[:, 1:-1], gy[1:-1, :] = g[:, 2:] - g[:, :-2], g[2:, :] - g[:-2, :]
    ny, nx = g.shape[0] // cell, g.shape[1] // cell
    mag = np.hypot(gx, gy)[:ny * cell, :nx * cell]
    pos = (np.rad2deg(np.arctan2(gy, gx)) % 180.0)[:ny * cell, :nx * cell] / (180.0 / bins) - 0.5
    lo = np.floor(pos).astype(np.int32)
    w = pos - lo
    cid = (np.arange(ny * cell) // cell)[:, None] * nx + (np.arange(nx * cell) // cell)[None, :]
    n = ny * nx * bins
    h = np.bincount((cid * bins + lo % bins).ravel(), weights=(mag * (1 - w)).ravel(), minlength=n)
    h += np.bincount((cid * bins + (lo + 1) % bins).ravel(), weights=(mag * w).ravel(), minlength=n)
    return h.reshape(ny, nx, bins)


def hog_blocks(g, p):
    """Blocks of block x block cells sliding by one cell, each L2-Hys normalised
    (L2-normalise, clip at 0.2, L2-normalise) -> (blocks_y, blocks_x, block, block, bins)."""
    b, bins = p["hog_block"], p["hog_bins"]
    win = np.lib.stride_tricks.sliding_window_view(cell_histograms(g, p["hog_cell"], bins), (b, b), axis=(0, 1))
    l2 = lambda v: v / np.sqrt(np.sum(v ** 2, axis=-1, keepdims=True) + 1e-6 ** 2)   # noqa: E731
    v = l2(np.minimum(l2(win.transpose(0, 1, 3, 4, 2).reshape(*win.shape[:2], -1)), 0.2))
    return v.reshape(*win.shape[:2], b, b, bins)


def hog(g, p):
    return hog_blocks(g, p).ravel().astype(np.float32)


def hog_pooled(g, p):
    """Average each cell's normalised copies over the blocks that contain it, then average those
    cell histograms over a pool x pool grid of regions -> pool*pool*bins values."""
    blk, b = hog_blocks(g, p), p["hog_block"]
    ny, nx = blk.shape[:2]
    acc, cnt = np.zeros((ny + b - 1, nx + b - 1, p["hog_bins"])), np.zeros((ny + b - 1, nx + b - 1, 1))
    for dy in range(b):
        for dx in range(b):
            acc[dy:dy + ny, dx:dx + nx] += blk[:, :, dy, dx]
            cnt[dy:dy + ny, dx:dx + nx] += 1
    c = acc / cnt
    return np.concatenate([c[r, s].mean(axis=(0, 1)) for r in cells(c.shape[0], p["hog_pool"])
                           for s in cells(c.shape[1], p["hog_pool"])]).astype(np.float32)


def hog_names(p, size):
    nb, bw, B, cell = size // p["hog_cell"] - p["hog_block"] + 1, 180 / p["hog_bins"], p["hog_block"], p["hog_cell"]
    return [(f"hog_blk_r{by}c{bx}_cell{cy}{cx}_bin{o}",
             f"L2-Hys normalised gradient energy at {o * bw:.0f}-{(o + 1) * bw:.0f} deg in cell ({by + cy},{bx + cx}) "
             f"of block ({by},{bx}); {cell}px cells, {B}x{B}-cell blocks")
            for by in range(nb) for bx in range(nb) for cy in range(B) for cx in range(B) for o in range(p["hog_bins"])]


def hog_pooled_names(p):
    bw, k = 180 / p["hog_bins"], p["hog_pool"]
    return [(f"hogpool_r{r}c{c}_bin{o}", f"mean normalised HOG cell histogram, orientation {o * bw:.0f}-"
             f"{(o + 1) * bw:.0f} deg, over region (row {r}, col {c}) of a {k}x{k} grid")
            for r in range(k) for c in range(k) for o in range(p["hog_bins"])]


# ============================================================ all at once
def family_a(img, p=DEFAULTS):
    return colour(img, p)


def family_b(img, p=DEFAULTS):
    return np.concatenate([lbp(grey(img), p), glcm_features(grey(img), p)])


def family_c(img, p=DEFAULTS):
    return np.concatenate([hog(grey(img), p), hog_pooled(grey(img), p)])


def extract(img, p=DEFAULTS, families=FAMILIES):
    """{family: vector} for one preprocessed RGB image (the tables score each part separately)."""
    g = grey(img)
    f = {"colour": lambda: colour(img, p), "lbp": lambda: lbp(g, p), "glcm": lambda: glcm_features(g, p),
         "hog": lambda: hog(g, p), "hog_pooled": lambda: hog_pooled(g, p)}
    return {name: f[name]() for name in families}


def names(p, size):
    return {"colour": colour_names(p), "lbp": lbp_names(p), "glcm": glcm_names(p), "hog": hog_names(p, size),
            "hog_pooled": hog_pooled_names(p)}
