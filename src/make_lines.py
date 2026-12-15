import csv
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

H, W = 32, 160
MAX_LEN = 12
OUT = Path("data/lines")
LETTERS = "abcdefghijklmnopqrstuvwxyz"
FONT_FILES = ["arial.ttf", "times.ttf", "cour.ttf", "verdana.ttf", "DejaVuSans.ttf"]


def available_fonts():
    found = []
    for name in FONT_FILES:
        try:
            ImageFont.truetype(name, 16)
            found.append(name)
        except OSError:
            pass
    return found


def random_text():
    while True:
        words = ["".join(random.choice(LETTERS) for _ in range(random.randint(2, 6)))
                 for _ in range(random.randint(1, 2))]
        text = " ".join(words)
        if len(text) <= MAX_LEN:
            return text


def render_line(text, fonts, style=None, width=W, size=None):
    img = Image.new("L", (width, H), random.randint(225, 255))
    draw = ImageDraw.Draw(img)
    x = random.randint(4, 12)
    name = random.choice(fonts) if fonts else None
    size = size if size is not None else random.randint(14, 18)

    def make_font(s):
        return ImageFont.truetype(name, s) if name else ImageFont.load_default()

    font = make_font(size)
    while draw.textlength(text, font=font) > width - x - 4 and size > 8:
        size -= 1          # shrink until the whole text fits
        font = make_font(size)

    draw.text((x, random.randint(2, 6)), text, font=font, fill=random.randint(0, 60))
    if style is not None:
        img = style(img)
    img = img.rotate(random.uniform(-1.5, 1.5), fillcolor=255)
    arr = np.asarray(img, dtype=np.float32) + np.random.normal(0, random.uniform(2, 8), (H, width))
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


if __name__ == "__main__":
    random.seed(0)
    np.random.seed(0)
    (OUT / "images").mkdir(parents=True, exist_ok=True)
    fonts = available_fonts()
    print("Fonts found:", fonts)
    with open(OUT / "labels.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["file", "text"])
        for i in range(5000):
            text = random_text()
            name = f"line_{i:05d}.png"
            render_line(text, fonts).save(OUT / "images" / name)
            writer.writerow([name, text])
    print("Done")