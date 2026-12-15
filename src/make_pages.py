import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from src.make_synthetic import NAMES, LABELS, get_font, random_line

W, H = 480, 640        # full-resolution page
SMALL = (240, 320)     # half size (width, height), used to train the U-Net
OUT = Path("data/pages")


class Page:
    """A page image plus a mask that is white wherever there is text."""

    def __init__(self):
        self.img = Image.new("L", (W, H), random.randint(235, 255))
        self.d = ImageDraw.Draw(self.img)
        self.mask = Image.new("L", (W, H), 0)
        self.md = ImageDraw.Draw(self.mask)

    def text(self, xy, text, font, fill):
        self.d.text(xy, text, font=font, fill=fill)
        self.md.rectangle(self.d.textbbox(xy, text, font=font), fill=255)


def make_resume():
    p = Page()
    x = random.randint(25, 45)
    y = random.randint(25, 40)
    p.text((x, y), random.choice(NAMES), get_font(random.randint(26, 32)), 0)
    y += 60
    for heading in ["Education", "Skills", "Experience"]:
        p.text((x, y), heading, get_font(18), 0)
        p.d.line((x, y + 26, W - x, y + 26), fill=0)
        y += 38
        for _ in range(random.randint(2, 3)):
            p.text((x + 12, y), "- " + random_line(random.randint(4, 6)), get_font(14), 60)
            y += 24
        y += 20
    return p


def make_form():
    p = Page()
    x = random.randint(25, 45)
    p.text((x, 30), "Application Form", get_font(26), 0)
    y = 100
    for label in random.sample(LABELS, random.randint(4, 6)):
        p.text((x, y), label + ":", get_font(14), 0)
        p.d.rectangle((x + 130, y - 5, W - x, y + 24), outline=0)
        y += 55
    return p


def make_letter():
    p = Page()
    x = random.randint(30, 50)
    p.text((W - 190, 30), f"{random.randint(1, 28)} March 2026", get_font(14), 0)
    y = 100
    for _ in range(3):
        p.text((x, y), random_line(3), get_font(14), 0)
        y += 22
    y += 25
    for _ in range(random.randint(12, 15)):
        p.text((x, y), random_line(random.randint(5, 7)), get_font(14), 40)
        y += 24
    p.text((x, y + 20), "Yours sincerely,", get_font(14), 0)
    p.text((x, y + 44), random.choice(NAMES), get_font(14), 0)
    return p


def finish(page, angle=None):
    """Tilt the page slightly and add noise. The mask gets the same tilt."""
    if angle is None:
        angle = random.uniform(-2, 2)
    img = page.img.rotate(angle, fillcolor=255)
    mask = page.mask.rotate(angle, fillcolor=0)
    arr = np.asarray(img, dtype=np.float32) + np.random.normal(0, random.uniform(2, 8), (H, W))
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)), mask


MAKERS = [make_resume, make_form, make_letter]

if __name__ == "__main__":
    random.seed(5)
    np.random.seed(5)
    count = 900
    (OUT / "full").mkdir(parents=True, exist_ok=True)
    X, Y = [], []
    for i in range(count):
        img, mask = finish(MAKERS[i % 3]())
        if i >= count - 12:   # keep a few full-size pages for the demo later
            img.save(OUT / "full" / f"page_{i:03d}.png")
        X.append(np.asarray(img.resize(SMALL, Image.Resampling.BILINEAR), dtype=np.uint8))
        Y.append((np.asarray(mask.resize(SMALL, Image.Resampling.NEAREST)) > 127).astype(np.uint8))
    np.savez_compressed(OUT / "pages_small.npz", X=np.array(X), Y=np.array(Y))
    print("Done:", len(X), "pages")