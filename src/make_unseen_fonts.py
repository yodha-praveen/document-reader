import csv
import random
from pathlib import Path

import numpy as np
from PIL import ImageFont

from src.make_lines import render_line, random_text

OUT = Path("data/lines_unseen")
CANDIDATES = ["calibri.ttf", "consola.ttf", "georgia.ttf", "segoeui.ttf",
              "tahoma.ttf", "comic.ttf", "trebuc.ttf"]


def usable(names):
    found = []
    for name in names:
        try:
            ImageFont.truetype(name, 16)
            found.append(name)
        except OSError:
            pass
    return found


if __name__ == "__main__":
    random.seed(7)
    np.random.seed(7)
    fonts = usable(CANDIDATES)
    print("Unseen fonts found:", fonts)
    if not fonts:
        raise SystemExit("No unseen fonts available on this computer.")

    (OUT / "images").mkdir(parents=True, exist_ok=True)
    with open(OUT / "labels.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["file", "text"])
        for i in range(500):
            text = random_text()
            name = f"line_{i:05d}.png"
            render_line(text, fonts).save(OUT / "images" / name)
            writer.writerow([name, text])
    print("Done")