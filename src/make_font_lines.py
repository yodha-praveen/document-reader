import csv
import random
import sys
from pathlib import Path

import numpy as np
from PIL import ImageFont

from src.make_lines import render_line, random_text
from src.stylize import stylize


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
    # usage: python -m src.make_font_lines OUT_FOLDER COUNT SEED font1.ttf font2.ttf ... [--stylize]
    stylize_on = "--stylize" in sys.argv
    args = [a for a in sys.argv[1:] if a != "--stylize"]
    out = Path(args[0])
    count = int(args[1])
    seed = int(args[2])
    fonts = usable(args[3:])
    if not fonts:
        raise SystemExit("No usable fonts given.")

    random.seed(seed)
    np.random.seed(seed)
    (out / "images").mkdir(parents=True, exist_ok=True)
    print("Using fonts:", fonts, "| stylize:", stylize_on)
    with open(out / "labels.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["file", "text"])
        for i in range(count):
            text = random_text()
            name = f"line_{i:05d}.png"
            img = render_line(text, fonts, style=stylize if stylize_on else None)
            img.save(out / "images" / name)
            writer.writerow([name, text])
    print("Done:", count, "lines in", out)