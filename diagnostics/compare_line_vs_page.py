import json
import random
from collections import defaultdict

import numpy as np
from PIL import Image, ImageFont

from src.find_lines import find_lines
from src.make_lines import render_line
from src.make_pages import SMALL, Page, finish
from src.read_page import load_models, read_boxes, read_page
from src.train_crnn import edit_distance, greedy_decode

# The same strings, fonts and sizes read four ways:
#   A  drawn as an OCR-style line
#   B  cut out of the real resume page (neighbouring lines present)
#   C  cut out of a page that holds only this line (same tilt, no neighbours)
#   D  like C, with the crop placed 4 pixels higher on the OCR canvas
random.seed(0)
np.random.seed(0)
unet, crnn = load_models()
with open("data/resumes/truth.json", encoding="utf-8") as f:
    truth = json.load(f)

stats = defaultdict(lambda: [0, 0, 0, 0, 0])  # characters, then errors for A, B, C, D
skipped = 0
for name, items in sorted(truth.items()):
    page = Image.open(f"data/resumes/full/{name}.png").convert("L")
    texts = read_page(page, unet, crnn)[1]
    if len(texts) != len(items):
        continue
    for read_b, item in zip(texts, items):
        if item["size"] > 18:  # the big name lines do not fit the 32-pixel canvas
            continue
        true, font_name, size = item["text"], item["font"], item["size"]

        line = render_line(true, [font_name], width=480, size=size)
        x = np.asarray(line, dtype=np.float32)[np.newaxis, ..., np.newaxis] / 255.0
        read_a = greedy_decode(crnn(x, training=False).numpy())[0]

        alone = Page()
        alone.text((random.randint(28, 44), random.randint(250, 350)), true,
                   ImageFont.truetype(font_name, size), random.choice([0, 40, 60]))
        img, mask = finish(alone)
        boxes = find_lines(np.asarray(mask.resize(SMALL, Image.Resampling.NEAREST)) > 127)
        if len(boxes) != 1:
            skipped += 1
            continue
        read_c = read_boxes(img, boxes, crnn)[0]
        read_d = read_boxes(img, boxes, crnn, None, -4)[0]

        for key in (font_name, "ALL"):
            row = stats[key]
            row[0] += len(true)
            for k, read in enumerate((read_a, read_b, read_c, read_d), start=1):
                row[k] += edit_distance(read, true)

print("font          chars |  A drawn |  B page | C alone | D alone, 4px higher")
for key, row in sorted(stats.items(), key=lambda kv: kv[0] == "ALL"):
    c = row[0]
    print(f"{key:12} {c:6} | " + " | ".join(f"{100 * e / c:7.2f}%" for e in row[1:]))
print("skipped (not exactly one box):", skipped)