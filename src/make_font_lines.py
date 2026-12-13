import csv
import random
import sys
from pathlib import Path

import numpy as np
from PIL import ImageFont

from src.make_lines import render_line, random_text


def usable(names):
    found = []
    for name in names:
        try:
            ImageFont.truetype(name, 16)
            found.append(name)
        except OSError:
            print("WARNING: font not found:", name)
    return found


if __name__ == "__main__":
    # usage: python -m src.make_font_lines OUT_FOLDER COUNT SEED font1.ttf font2.ttf ...
    out = Path(sys.argv[1])
    count = int(sys.argv[2])
    seed = int(sys.argv[3])
    fonts = usable(sys.argv[4:])
    if not fonts:
        raise SystemExit("No usable fonts given.")

    random.seed(seed)
    np.random.seed(seed)
    (out / "images").mkdir(parents=True, exist_ok=True)
    print("Using fonts:", fonts)
    with open(out / "labels.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["file", "text"])
        for i in range(count):
            text = random_text()
            name = f"line_{i:05d}.png"
            render_line(text, fonts).save(out / "images" / name)
            writer.writerow([name, text])
    print("Done:", count, "lines in", out)