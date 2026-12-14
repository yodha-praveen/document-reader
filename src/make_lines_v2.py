import csv
import random
import sys
from pathlib import Path

import numpy as np

from src.line_data import ALPHABET
from src.make_font_lines import usable
from src.make_lines import render_line
from src.text_gen import realistic_text
import src.text_gen as text_gen

WIDTH = 320

if __name__ == "__main__":
    # usage: python -m src.make_lines_v2 OUT_FOLDER COUNT SEED font1.ttf font2.ttf ...
    args = sys.argv[1:]
    if "--paren-boost" in args:  # makes parenthesis lines more frequent
        i = args.index("--paren-boost")
        text_gen.BOOST = int(args[i + 1])
        del args[i:i + 2]
    out = Path(args[0])
    count = int(args[1])
    seed = int(args[2])
    fonts = usable(args[3:])
    if not fonts:
        raise SystemExit("No usable fonts given.")

    random.seed(seed)
    np.random.seed(seed)
    (out / "images").mkdir(parents=True, exist_ok=True)
    seen = set()
    with open(out / "labels.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["file", "text"])
        for i in range(count):
            text = realistic_text()
            assert all(c in ALPHABET for c in text), text
            seen.update(text)
            name = f"line_{i:05d}.png"
            render_line(text, fonts, width=WIDTH).save(out / "images" / name)
            writer.writerow([name, text])
    print("Done:", count, "lines in", out)
    print("Characters never used:", sorted(set(ALPHABET) - seen))