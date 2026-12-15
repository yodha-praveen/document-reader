import sys
import json
import random

import numpy as np
from PIL import Image, ImageFont

from src.find_lines import find_lines
from src.make_pages import SMALL, Page, finish
from src.read_page import line_canvas, load_models
from src.train_crnn import edit_distance, greedy_decode

random.seed(0)
np.random.seed(0)
_, crnn = load_models(*sys.argv[1:3])
with open("data/resumes/truth.json", encoding="utf-8") as f:
    truth = json.load(f)

ANGLES = [-2.0, -1.0, 0.0, 1.0, 2.0]
errors = {a: 0 for a in ANGLES}
chars = {a: 0 for a in ANGLES}
lines = [(item["text"], item["font"], item["size"])
         for items in truth.values() for item in items if item["size"] <= 18]
for start in range(0, len(lines), 40):  # 40 lines at a time
    chunk = lines[start:start + 40]
    for angle in ANGLES:
        canvases, texts = [], []
        for true, font_name, size in chunk:
            alone = Page()
            alone.text((random.randint(28, 44), random.randint(250, 350)), true,
                       ImageFont.truetype(font_name, size), random.choice([0, 40, 60]))
            img, mask = finish(alone, angle)
            boxes = find_lines(np.asarray(mask.resize(SMALL, Image.Resampling.NEAREST)) > 127)
            if len(boxes) != 1:
                continue
            canvases.append(line_canvas(img, boxes[0]))
            texts.append(true)
        batch = np.array([np.asarray(c, dtype=np.float32) / 255.0 for c in canvases])[..., np.newaxis]
        reads = greedy_decode(crnn(batch, training=False).numpy())
        errors[angle] += sum(edit_distance(r, t) for r, t in zip(reads, texts))
        chars[angle] += sum(len(t) for t in texts)
    print(f"{min(start + 40, len(lines))} of {len(lines)} lines done", flush=True)

print("\ntilt (degrees) | CER of the page-crop pipeline")
for angle in ANGLES:
    print(f"{angle:+5.1f}         | {100 * errors[angle] / chars[angle]:5.2f}%   ({chars[angle]} characters)")
print("\nFor reference: the same strings drawn as OCR-style lines (A): 1.00%")