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


def line_canvas(page, box):
    """Cut one line out of the full-size page and place it on a 32 x 480 canvas."""
    x, y, w, h = [v * 2 for v in box]  # half-size to full-size coordinates
    x0, y0 = max(0, x - 3), max(0, y - 3)
    x1, y1 = min(page.width, x + w + 3), min(page.height, y + h + 3)
    crop = page.crop((x0, y0, x1, y1))
    bg = int(ImageStat.Stat(crop).median[0])
    if crop.height > 26:  # tall headings: shrink to fit
        scale = 26 / crop.height
        crop = crop.resize((max(1, int(crop.width * scale)), 26), Image.Resampling.BILINEAR)
    canvas = Image.new("L", (W_OUT, LINE_H), bg)
    canvas.paste(crop, (4, (LINE_H - crop.height) // 2))
    return canvas


if __name__ == "__main__":
    path = sys.argv[1]  # for example: data/pages/full/page_890.png
    page = Image.open(path).convert("L")

    unet = build_unet()
    unet.load_weights("models/unet_pages.weights.h5")
    small = np.asarray(page.resize(SMALL, Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
    mask = unet.predict(small[np.newaxis, ..., np.newaxis], verbose=0)[0, ..., 0] > 0.5
    boxes = find_lines(mask)

    crnn = build_crnn(LINE_H, W_OUT)
    crnn.load_weights("models/crnn_8fonts.weights.h5")
    canvases = [line_canvas(page, b) for b in boxes]
    batch = np.array([np.asarray(c, dtype=np.float32) / 255.0 for c in canvases])[..., np.newaxis]
    texts = greedy_decode(crnn(batch, training=False).numpy())

    shown = page.convert("RGB")
    draw = ImageDraw.Draw(shown)
    for x, y, w, h in boxes:
        draw.rectangle((2 * x, 2 * y, 2 * (x + w), 2 * (y + h)), outline=(255, 0, 0))
    out = f"reports/demo_{Path(path).stem}.png"
    shown.save(out)

    print(f"{path}: {len(boxes)} lines found (boxes drawn in {out})")
    for (x, y, w, h), text in zip(boxes, texts):
        print(f"  y={2 * y:3d}  {text!r}")