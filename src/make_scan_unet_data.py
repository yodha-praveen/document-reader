import io
import random

import numpy as np
from PIL import Image, ImageFilter


def degrade_small(arr_u8):
    """Scan-style degradation tuned for 240x320 U-Net input."""
    h, w = arr_u8.shape
    arr = arr_u8.astype(np.float32)

    gx = np.linspace(random.uniform(0.70, 0.90), random.uniform(0.95, 1.05), w)
    gy = np.linspace(random.uniform(0.75, 0.92), random.uniform(0.95, 1.05), h)
    if random.random() < 0.5:
        gx = gx[::-1]
    if random.random() < 0.5:
        gy = gy[::-1]
    arr = arr * np.outer(gy, gx)

    out = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    out = out.filter(ImageFilter.GaussianBlur(random.uniform(0.2, 0.5)))
    arr = np.asarray(out, dtype=np.float32) + np.random.normal(0, random.uniform(4, 10), (h, w))

    buf = io.BytesIO()
    Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).save(
        buf, format="JPEG", quality=random.randint(35, 65)
    )
    buf.seek(0)
    return np.asarray(Image.open(buf).convert("L"), dtype=np.uint8)


if __name__ == "__main__":
    random.seed(101)
    np.random.seed(101)
    d = np.load("data/resumes/pages_small.npz")
    X = d["X"].copy()
    Y = d["Y"]
    for i in range(876):  # keep 876..899 held out
        if random.random() < 0.65:
            X[i] = degrade_small(X[i])
    np.savez_compressed("data/resumes_scan/pages_small.npz", X=X, Y=Y)
    print("Saved data/resumes_scan/pages_small.npz:", X.shape)