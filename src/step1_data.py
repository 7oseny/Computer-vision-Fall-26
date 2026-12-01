"""Step 1: TRAIN / VAL / TEST index files (splits/*.csv) and every photo resized once to 224x224."""
import cv2
import numpy as np
import pandas as pd

from common import CACHE, SPLITS, make_splits, read_image

splits = make_splits()
for name, df in splits.items():
    df.to_csv(SPLITS / f"{name}.csv", index=False)
    print(f"{name}: {len(df)} images, {df.class_id.value_counts().min()}-{df.class_id.value_counts().max()} per breed")

names = pd.concat(splits.values()).image                       # cache order = cache_index
cache, sizes = np.empty((len(names), 224, 224, 3), np.uint8), []
for i, name in enumerate(names):
    img = read_image(name)
    sizes.append(img.shape[:2])
    cache[i] = cv2.resize(img, (224, 224), interpolation=cv2.INTER_AREA)   # square, so the whole pet stays in view
np.save(CACHE, cache)
pd.DataFrame(sizes, columns=["orig_h", "orig_w"]).assign(image=names.to_numpy()).to_csv(SPLITS / "original_sizes.csv", index=False)
