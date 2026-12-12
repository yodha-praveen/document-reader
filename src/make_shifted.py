import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

from src.make_synthetic import MAKERS

OUT = Path("data/shifted")


def augment_shifted(img):
    img = img.rotate(random.uniform(-6, 6), fillcolor=255)
    img = img.filter(ImageFilter.GaussianBlur(random.uniform(0.5, 1.2)))
    arr = np.asarray(img, dtype=np.float32) * random.uniform(0.75, 0.95)
    arr = arr + np.random.normal(0, random.uniform(10, 25), arr.shape)
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


if __name__ == "__main__":
    random.seed(123)
    np.random.seed(123)
    for label, maker in MAKERS.items():
        folder = OUT / label
        folder.mkdir(parents=True, exist_ok=True)
        for i in range(60):
            augment_shifted(maker()).save(folder / f"{label}_{i:04d}.png")
    print("Done")