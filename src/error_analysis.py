from collections import Counter
from difflib import SequenceMatcher

import sys

from src.line_data import load_lines, load_folder, labels_to_text
from src.crnn import build_crnn
from src.train_crnn import greedy_decode

if len(sys.argv) > 1:  # for example: python -m src.error_analysis data/lines_unseen
    X_dev, y_dev, n_dev = load_folder(sys.argv[1])
else:
    _, (X_dev, y_dev, n_dev), _ = load_lines()  # the test set stays locked
model = build_crnn()
model.load_weights("models/crnn_lines.weights.h5")

preds = []
for start in range(0, len(X_dev), 100):
    preds += greedy_decode(model(X_dev[start:start + 100], training=False).numpy())
truths = [labels_to_text(row[:n]) for row, n in zip(y_dev, n_dev)]


def show(c):
    return "SPACE" if c == " " else c


subs, dels, ins = Counter(), Counter(), Counter()
for p, t in zip(preds, truths):
    for op, i1, i2, j1, j2 in SequenceMatcher(None, t, p, autojunk=False).get_opcodes():
        if op == "replace":
            for a, b in zip(t[i1:i2], p[j1:j2]):
                subs[(a, b)] += 1
            for a in t[i1 + (j2 - j1):i2]:
                dels[a] += 1
            for b in p[j1 + (i2 - i1):j2]:
                ins[b] += 1
        elif op == "delete":
            for a in t[i1:i2]:
                dels[a] += 1
        elif op == "insert":
            for b in p[j1:j2]:
                ins[b] += 1

wrong = sum(p != t for p, t in zip(preds, truths))
print(f"Lines wrong: {wrong} of {len(truths)}")
print(f"Substitutions: {sum(subs.values())} | Deletions: {sum(dels.values())} | Insertions: {sum(ins.values())}")

print("\nTop substitutions (true -> predicted):")
for (a, b), c in subs.most_common(10):
    print(f"  {show(a)} -> {show(b)}: {c}")
print("\nMost-missed characters:", [(show(a), c) for a, c in dels.most_common(6)])
print("Most-added characters: ", [(show(b), c) for b, c in ins.most_common(6)])

print("\nSample mistakes:")
shown = 0
for p, t in zip(preds, truths):
    if p != t and shown < 10:
        print(f"  truth {t!r:16} predicted {p!r}")
        shown += 1