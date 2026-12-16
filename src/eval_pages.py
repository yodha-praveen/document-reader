import json
import sys
from collections import defaultdict

import numpy as np
from PIL import Image

from src.find_lines import find_lines
from src.read_page import background_stats, load_models, read_boxes, read_page
from src.train_crnn import edit_distance

# usage: python -m src.eval_pages [UNET_WEIGHTS [CRNN_WEIGHTS]] [--deskew] [--noisy] [--oracle]
#   --oracle: use the true line boxes instead of the U-Net's (tests the OCR on its own)
#   --noisy:  fill the OCR canvas with page-like noise instead of a flat colour
flags = {a for a in sys.argv[1:] if a.startswith("--")}
args = [a for a in sys.argv[1:] if not a.startswith("--")]
unet, crnn = load_models(*args[:2])
masks = np.load("data/resumes/pages_small.npz")["Y"] if "--oracle" in flags else None
with open("data/resumes/truth.json", encoding="utf-8") as f:
    truth = json.load(f)

by_font = defaultdict(lambda: [0, 0, 0])  # errors, characters, lines
by_kind = defaultdict(lambda: [0, 0, 0])
errors = chars = lines = perfect = skipped = 0
mistakes = []
for name, items in sorted(truth.items()):
    page = Image.open(f"data/resumes/full/{name}.png").convert("L")
    if masks is not None:
        mask = masks[int(name.split("_")[1])] > 0
        boxes = find_lines(mask)
        stats = background_stats(page, mask) if "--noisy" in flags else None
        texts = read_boxes(page, boxes, crnn, stats)
    else:
        texts = read_page(page, unet, crnn, "--deskew" in flags, "--noisy" in flags)[1]
    if len(texts) != len(items):
        print(f"{name}: {len(texts)} lines read but {len(items)} on the page; skipped")
        skipped += 1
        continue
    for read, item in zip(texts, items):
        true = item["text"]
        e = edit_distance(read, true)
        errors += e
        chars += len(true)
        lines += 1
        perfect += read == true
        by_font[item["font"]][0] += e
        by_font[item["font"]][1] += len(true)
        by_font[item["font"]][2] += 1
        kind = "name-sized (over 18 px)" if item["size"] > 18 else "normal (18 px or less)"
        by_kind[kind][0] += e
        by_kind[kind][1] += len(true)
        by_kind[kind][2] += 1
        if e:
            mistakes.append((e, true, read, item["font"], item["size"]))

print(f"flags: {sorted(flags)} | pages scored: {len(truth) - skipped} of {len(truth)}")
print(f"lines: {lines} | read perfectly: {perfect} ({100 * perfect / lines:.1f}%)")
print(f"character error rate: {100 * errors / chars:.2f}% ({errors} errors in {chars} characters)")
print("\nBy font (worst first):")
for font, (e, c, n) in sorted(by_font.items(), key=lambda kv: -kv[1][0] / kv[1][1]):
    print(f"  {font:12} {n:3d} lines, CER {100 * e / c:5.2f}%")
print("\nBy line size:")
for kind, (e, c, n) in by_kind.items():
    print(f"  {kind:24} {n:3d} lines, CER {100 * e / c:5.2f}%")
print("\nWorst lines:")
for e, true, read, font, size in sorted(mistakes, reverse=True)[:5]:
    print(f"  {font} {size}px  truth {true!r:44} read {read!r}")
