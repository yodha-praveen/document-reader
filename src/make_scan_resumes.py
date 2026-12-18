import io
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter


def scan_degrade(img):
    """Simulate a phone photo / office scan: shadow gradient, blur, grain, JPEG."""
    w, h = img.size
    arr = np.asarray(img, dtype=np.float32)

    # 1. Uneven lighting / shadow gradient
    gx = np.linspace(random.uniform(0.72, 0.90), random.uniform(0.95, 1.05), w)
    gy = np.linspace(random.uniform(0.78, 0.92), random.uniform(0.95, 1.05), h)
    if random.random() < 0.5:
        gx = gx[::-1]
    if random.random() < 0.5:
        gy = gy[::-1]
    arr = arr * np.outer(gy, gx)

    # 2. Slight focus blur + paper noise
    out = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    out = out.filter(ImageFilter.GaussianBlur(random.uniform(0.4, 0.9)))
    arr = np.asarray(out, dtype=np.float32)
    arr += np.random.normal(0, random.uniform(4, 10), (h, w))

    # 3. Occasional tiny dust speckles
    speckles = np.random.random((h, w)) < 0.0015
    arr[speckles] = random.randint(40, 120)

    # 4. JPEG compression artifacts
    buf = io.BytesIO()
    Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).save(
        buf, format="JPEG", quality=random.randint(35, 60)
    )
    buf.seek(0)
    return Image.open(buf).convert("L")


if __name__ == "__main__":
    random.seed(99)
    np.random.seed(99)
    src_dir = Path("data/resumes/full")
    out_dir = Path("data/resumes_scan")
    out_dir.mkdir(parents=True, exist_ok=True)

    paths = sorted(src_dir.glob("*.png"))
    for i, p in enumerate(paths):
        scanned = scan_degrade(Image.open(p).convert("L"))
        scanned.save(out_dir / p.name)
        if i == 0:
            scanned.save("reports/preview_scan.png")
    print("Done:", len(paths), "scanned resumes in", out_dir)