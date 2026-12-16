import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageStat

from src.crnn import build_crnn
from src.find_lines import find_lines
from src.train_crnn import greedy_decode
from src.unet import build_unet

W_OUT = 480           # width of the canvas the CRNN reads
LINE_H = 32           # height of the canvas
SMALL = (240, 320)    # U-Net input size (width, height)
UNET_WEIGHTS = "models/unet_resumes.weights.h5"
CRNN_WEIGHTS = "models/crnn_v5.weights.h5"


def background_stats(page, mask):
    """Typical brightness and noise of the page pixels that are not text (robust to underlines)."""
    arr = np.asarray(page, dtype=np.float32)
    text = np.asarray(Image.fromarray(mask.astype(np.uint8) * 255)
                      .resize(page.size, Image.Resampling.NEAREST)) > 0
    background = arr[~text]
    median = float(np.median(background))
    return median, 1.4826 * float(np.median(np.abs(background - median)))


def line_canvas(page, box, bg_stats=None, yshift=0):
    """Cut one line out of the full-size page and place it on a 32 x 480 canvas.
    With bg_stats the canvas is filled with noise like the page's own, not a flat colour."""
    x, y, w, h = [v * 2 for v in box]  # half-size to full-size coordinates
    x0, y0 = max(0, x - 3), max(0, y - 3)
    x1, y1 = min(page.width, x + w + 3), min(page.height, y + h + 3)
    crop = page.crop((x0, y0, x1, y1))
    if crop.height > 26:  # tall headings: shrink to fit
        scale = 26 / crop.height
        crop = crop.resize((max(1, int(crop.width * scale)), 26), Image.Resampling.BILINEAR)
    if bg_stats is None:
        canvas = Image.new("L", (W_OUT, LINE_H), int(ImageStat.Stat(crop).median[0]))
    else:
        noise = np.random.default_rng(0).normal(bg_stats[0], bg_stats[1], (LINE_H, W_OUT))
        canvas = Image.fromarray(np.clip(noise, 0, 255).astype(np.uint8))
    canvas.paste(crop, (4, max(0, (LINE_H - crop.height) // 2 + yshift)))
    return canvas


def load_models(unet_weights=UNET_WEIGHTS, crnn_weights=CRNN_WEIGHTS):
    unet = build_unet()
    unet.load_weights(unet_weights)
    crnn = build_crnn(LINE_H, W_OUT)
    crnn.load_weights(crnn_weights)
    return unet, crnn


def segment(page, unet):
    """The U-Net's text mask for a full-size page, at half size."""
    small = np.asarray(page.resize(SMALL, Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
    return unet.predict(small[np.newaxis, ..., np.newaxis], verbose=0)[0, ..., 0] > 0.5


def estimate_skew(page):
    """The rotation (degrees, within +-3) that makes the text rows of the page sharpest."""
    background = int(np.median(np.asarray(page)))

    def sharpness(angle):
        rotated = page.rotate(float(angle), resample=Image.Resampling.BILINEAR, fillcolor=background)
        ink = np.clip(background - np.asarray(rotated, dtype=np.float32), 0, None)
        return float((ink.sum(axis=1) ** 2).sum())

    coarse = max(np.arange(-3.0, 3.01, 0.25), key=sharpness)
    return float(max(np.arange(coarse - 0.25, coarse + 0.26, 0.05), key=sharpness))


def read_boxes(page, boxes, crnn, bg_stats=None, yshift=0):
    """Read the text inside each box (half-size coordinates) of a full-size page."""
    if not boxes:
        return []
    canvases = [line_canvas(page, b, bg_stats, yshift) for b in boxes]
    batch = np.array([np.asarray(c, dtype=np.float32) / 255.0 for c in canvases])[..., np.newaxis]
    return greedy_decode(crnn(batch, training=False).numpy())


def read_page(page, unet, crnn, deskew=False, noisy=False):
    """Page image in; (boxes, texts, page) out. Boxes are in half-size coordinates."""
    mask = segment(page, unet)
    if deskew:  # straighten the page and its text mask by the same angle
        angle = estimate_skew(page)
        if abs(angle) >= 0.1:
            background = int(np.median(np.asarray(page)))
            page = page.rotate(angle, resample=Image.Resampling.BILINEAR, fillcolor=background)
            mask = np.asarray(Image.fromarray(mask.astype(np.uint8) * 255)
                              .rotate(angle, resample=Image.Resampling.NEAREST)) > 127
    boxes = find_lines(mask)
    stats = background_stats(page, mask) if noisy else None
    return boxes, read_boxes(page, boxes, crnn, stats), page


if __name__ == "__main__":
    # usage: python -m src.read_page PAGE_IMAGE [UNET_WEIGHTS [CRNN_WEIGHTS]]
    path = sys.argv[1]
    page = Image.open(path).convert("L")
    unet, crnn = load_models(*sys.argv[2:4])
    boxes, texts, page = read_page(page, unet, crnn)

    shown = page.convert("RGB")
    draw = ImageDraw.Draw(shown)
    for x, y, w, h in boxes:
        draw.rectangle((2 * x, 2 * y, 2 * (x + w), 2 * (y + h)), outline=(255, 0, 0))
    out = f"reports/demo_{Path(path).stem}.png"
    shown.save(out)

    print(f"{path}: {len(boxes)} lines found (boxes drawn in {out})")
    for (x, y, w, h), text in zip(boxes, texts):
        print(f"  y={2 * y:3d}  {text!r}")