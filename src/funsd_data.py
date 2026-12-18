import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageStat

from src.line_data import ALPHABET
from src.make_pages import SMALL

ROOT = Path("data/raw/funsd/dataset")


def load_funsd_masks(split="testing_data"):
    """Returns (X, Y) arrays of shape (N, 320, 240, 1) for U-Net."""
    img_dir = ROOT / split / "images"
    ann_dir = ROOT / split / "annotations"
    X, Y = [], []
    for img_path in sorted(img_dir.glob("*.png")):
        img = Image.open(img_path).convert("L")
        mask = Image.new("L", img.size, 0)
        d = ImageDraw.Draw(mask)
        data = json.loads((ann_dir / f"{img_path.stem}.json").read_text(encoding="utf-8"))
        for item in data["form"]:
            for w in item.get("words", []):
                x0, y0, x1, y1 = w["box"]
                if x1 > x0 and y1 > y0 and w["text"].strip():
                    d.rectangle((x0, y0, x1, y1), fill=255)
        X.append(np.asarray(img.resize(SMALL, Image.Resampling.BILINEAR), dtype=np.float32) / 255.0)
        Y.append((np.asarray(mask.resize(SMALL, Image.Resampling.NEAREST)) > 127).astype(np.float32))
    return np.array(X)[..., np.newaxis], np.array(Y)[..., np.newaxis]


def word_canvas(crop, height=32, width=480):
    bg = int(ImageStat.Stat(crop).median[0])
    target_h = 20
    scale = target_h / max(crop.height, 1)
    new_w = min(width - 12, max(1, int(crop.width * scale)))
    resized = crop.resize((new_w, target_h), Image.Resampling.BILINEAR)
    canvas = Image.new("L", (width, height), bg)
    canvas.paste(resized, (6, (height - target_h) // 2))
    return canvas


def load_funsd_words(split="testing_data", max_words=1500):
    """Returns (X, texts) for real scanned word crops compatible with ALPHABET."""
    img_dir = ROOT / split / "images"
    ann_dir = ROOT / split / "annotations"
    X, texts = [], []
    for img_path in sorted(img_dir.glob("*.png")):
        img = Image.open(img_path).convert("L")
        data = json.loads((ann_dir / f"{img_path.stem}.json").read_text(encoding="utf-8"))
        for item in data["form"]:
            for w in item.get("words", []):
                txt = w["text"].strip()
                x0, y0, x1, y1 = w["box"]
                if (not txt or len(txt) > 30 or x1 - x0 < 6 or y1 - y0 < 6
                        or not all(c in ALPHABET for c in txt)):
                    continue
                crop = img.crop((max(0, x0 - 2), max(0, y0 - 2),
                                 min(img.width, x1 + 2), min(img.height, y1 + 2)))
                X.append(np.asarray(word_canvas(crop), dtype=np.float32) / 255.0)
                texts.append(txt)
                if len(texts) >= max_words:
                    return np.array(X)[..., np.newaxis], texts
    return np.array(X)[..., np.newaxis], texts