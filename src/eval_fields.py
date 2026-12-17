import json
import sys
from collections import defaultdict

from PIL import Image

from src.read_page import load_models, read_page
from src.tagger_data import TAGS, encode
from src.train_crnn import edit_distance
from src.train_tagger import WEIGHTS, build_tagger, spans

# usage: python -m src.eval_fields [UNET_WEIGHTS [CRNN_WEIGHTS]]
unet, crnn = load_models(*sys.argv[1:3])
tagger = build_tagger()
tagger.load_weights(WEIGHTS)
with open("data/resumes/truth.json", encoding="utf-8") as f:
    truth = json.load(f)


def tag_lines(texts):
    X, _, _ = encode([(t, [0] * len(t)) for t in texts])
    pred = tagger.predict(X, verbose=0).argmax(axis=-1)
    return [[int(v) for v in p[:len(t)]] for p, t in zip(pred, texts)]


stats = defaultdict(lambda: [0, 0, 0, 0])  # true fields, found exactly, found approximately, spurious
for name, items in sorted(truth.items()):
    page = Image.open(f"data/resumes/full/{name}.png").convert("L")
    texts = read_page(page, unet, crnn)[1]
    if len(texts) != len(items):
        continue
    for text, tags, item in zip(texts, tag_lines(texts), items):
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

print(f"{'field':8} {'true':>5} {'exact':>7} {'approx':>7} {'spurious':>9}")
total = [0, 0, 0, 0]
for label in TAGS[1:]:
    n, exact, approx, spurious = stats[label]
    total = [a + b for a, b in zip(total, (n, exact, approx, spurious))]
    print(f"{label:8} {n:5d} {100 * exact / max(n, 1):6.1f}% {100 * approx / max(n, 1):6.1f}% {spurious:9d}")
n, exact, approx, spurious = total
print(f"{'ALL':8} {n:5d} {100 * exact / n:6.1f}% {100 * approx / n:6.1f}% {spurious:9d}")