import csv
import random
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageFont

from src.find_lines import find_lines
from src.line_data import ALPHABET
from src.make_pages import H, SMALL, W, Page, finish
from src.read_page import line_canvas
from src.resume_gen import fit_font
from src.text_gen import capitalized, realistic_text

FONTS = ["arial.ttf", "times.ttf", "cour.ttf", "verdana.ttf",
         "calibri.ttf", "georgia.ttf", "tahoma.ttf", "trebuc.ttf"]

if __name__ == "__main__":
    # usage: python -m src.make_page_lines OUT_FOLDER COUNT SEED
    out, count, seed = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
    random.seed(seed)
    np.random.seed(seed)
    (out / "images").mkdir(parents=True, exist_ok=True)
    made = 0
    with open(out / "labels.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["file", "text"])
        while made < count:
            if random.random() < 0.12:  # name-sized lines, like the name at the top of a resume
                text = f"{capitalized(3, 8)} {capitalized(3, 8)}"
                size = random.randint(26, 30)
            else:
                text = realistic_text(max_len=52)
                size = random.randint(14, 18)
            assert all(c in ALPHABET for c in text), text
            page = Page()
            x = random.randint(28, 50)
            font = fit_font(page.d, text, random.choice(FONTS), size, W - x - 28)
            page.text((x, random.randint(60, H - 80)), text, font, random.choice([0, 20, 40, 60]))
            img, mask = finish(page, random.uniform(-2.5, 2.5))
            boxes = find_lines(np.asarray(mask.resize(SMALL, Image.Resampling.NEAREST)) > 127)
            if len(boxes) != 1:
                continue
            name = f"line_{made:05d}.png"
            line_canvas(img, boxes[0]).save(out / "images" / name)
            writer.writerow([name, text])
            made += 1
    print("Done:", made, "lines in", out)