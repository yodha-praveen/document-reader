import json
import sys
from collections import defaultdict

from PIL import Image

from src.read_page import load_models, read_page
from src.tagger_data import TAGS, encode
from src.train_crnn import edit_distance
from src.train_tagger import WEIGHTS as TAGGER_WEIGHTS, build_tagger, spans

folder = sys.argv[1] if len(sys.argv) > 1 else "data/resumes_scan"
unet_w = sys.argv[2] if len(sys.argv) > 2 else "models/unet_resumes.weights.h5"
crnn_w = sys.argv[3] if len(sys.argv) > 3 else "models/crnn_v5.weights.h5"

unet, crnn = load_models(unet_w, crnn_w)
tagger = build_tagger()
tagger.load_weights(TAGGER_WEIGHTS)

with open("data/resumes/truth.json", encoding="utf-8") as f:
    truth = json.load(f)


def tag_lines(texts):
    X, _, _ = encode([(t, [0] * len(t)) for t in texts])
    pred = tagger.predict(X, verbose=0).argmax(axis=-1)
    return [[int(v) for v in p[:len(t)]] for p, t in zip(pred, texts)]


stats = defaultdict(lambda: [0, 0, 0, 0])
matched_pages = 0
ocr_err = ocr_chars = 0

for name, items in sorted(truth.items()):
    page = Image.open(f"{folder}/{name}.png").convert("L")
    texts = read_page(page, unet, crnn)[1]
    if len(texts) != len(items):
        continue
    matched_pages += 1
    for text, tags, item in zip(texts, tag_lines(texts), items):
        ocr_err += edit_distance(text, item["text"])
        ocr_chars += len(item["text"])
        predicted = [(TAGS[tag], text[s:e]) for tag, s, e in spans(tags, len(text))]
        used = set()
        for s, e, label in item["entities"]:
            value = item["text"][s:e]
            row = stats[label]
            row[0] += 1
            best = None
            for j, (plabel, pvalue) in enumerate(predicted):
                if j in used or plabel != label:
                    continue
                d = edit_distance(pvalue, value)
                if best is None or d < best[0]:
                    best = (d, j)
            if best is not None and best[0] <= max(1, int(0.15 * len(value))):
                row[2] += 1
                row[1] += best[0] == 0
                used.add(best[1])
        for j, (plabel, _) in enumerate(predicted):
            if j not in used:
                stats[plabel][3] += 1

print(f"Folder: {folder}")
print(f"Pages with exact line count: {matched_pages} of {len(truth)}")
if ocr_chars:
    print(f"OCR CER on matched pages: {100 * ocr_err / ocr_chars:.2f}%")
print(f"{'field':8} {'true':>5} {'exact':>7} {'approx':>7} {'spurious':>9}")
total = [0, 0, 0, 0]
for label in TAGS[1:]:
    n, exact, approx, spurious = stats[label]
    total = [a + b for a, b in zip(total, (n, exact, approx, spurious))]
    print(f"{label:8} {n:5d} {100 * exact / max(n, 1):6.1f}% {100 * approx / max(n, 1):6.1f}% {spurious:9d}")
n, exact, approx, spurious = total
if n:
    print(f"{'ALL':8} {n:5d} {100 * exact / n:6.1f}% {100 * approx / n:6.1f}% {spurious:9d}")