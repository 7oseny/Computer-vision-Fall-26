"""Step 0: resize every image once and save the arrays the other steps read.

cache/images_224.npy   classifier input, 7,349 x 224 x 224 x 3, uint8
cache/images_256.npy   segmentation input, 7,349 x 256 x 256 x 3, uint8
cache/trimaps_256.npy  segmentation target, 7,349 x 256 x 256, values 0 = pet, 1 = background, 2 = border

Images are squashed to a square (aspect ratio not kept), exactly like Milestone 1, so the
whole pet stays in view. Images use INTER_AREA (good for shrinking). Masks use
nearest-neighbour: a mask pixel must stay 1, 2 or 3; averaging neighbours would invent
values such as 1.5 that are not a class.
Row i of every array is the image with cache_index i in splits/*.csv.
"""
import cv2
import numpy as np
import pandas as pd

from . import config
from .common import load_splits


def read_rgb(name):
    bgr = cv2.imdecode(np.fromfile(config.IMAGES_DIR / f"{name}.jpg", dtype=np.uint8), cv2.IMREAD_COLOR)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def read_trimap(name):
    return cv2.imread(str(config.TRIMAPS_DIR / f"{name}.png"), cv2.IMREAD_UNCHANGED)


def main():
    config.ensure_dirs()
    order = pd.concat(load_splits().values()).sort_values("cache_index")
    assert (order.cache_index.to_numpy() == np.arange(len(order))).all()
    n = len(order)
    out = {
        "images_224": np.lib.format.open_memmap(config.CACHE_DIR / "images_224.npy", "w+", np.uint8, (n, 224, 224, 3)),
        "images_256": np.lib.format.open_memmap(config.CACHE_DIR / "images_256.npy", "w+", np.uint8, (n, 256, 256, 3)),
        "trimaps_256": np.lib.format.open_memmap(config.CACHE_DIR / "trimaps_256.npy", "w+", np.uint8, (n, 256, 256)),
    }
    for i, name in enumerate(order.image):
        img = read_rgb(name)
        out["images_224"][i] = cv2.resize(img, (224, 224), interpolation=cv2.INTER_AREA)
        out["images_256"][i] = cv2.resize(img, (256, 256), interpolation=cv2.INTER_AREA)
        tri = cv2.resize(read_trimap(name), (256, 256), interpolation=cv2.INTER_NEAREST)
        out["trimaps_256"][i] = tri - 1                 # 1,2,3 -> 0,1,2 (class ids must start at 0)
        if i % 1000 == 0:
            print(f"{i}/{n}")
    for a in out.values():
        a.flush()
    assert set(np.unique(out["trimaps_256"][:200])) <= {0, 1, 2}
    print("cached", n, "images")


if __name__ == "__main__":
    main()
