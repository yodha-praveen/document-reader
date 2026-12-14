import sys
from collections import Counter
from difflib import SequenceMatcher

from src.line_data import load_lines, load_folder, labels_to_text
from src.crnn import build_crnn
from src.train_crnn import greedy_decode

# usage: python -m src.error_analysis WEIGHTS FOLDER [dev|all]
#   dev: the dev part of a train/dev/test split of FOLDER (the test part stays locked)
#   all: every line in FOLDER (for a held-out folder)
weights, folder = sys.argv[1], sys.argv[2]
split = sys.argv[3] if len(sys.argv) > 3 else "dev"

if split == "dev":
    _, (X, y, n), _ = load_lines(folder)
else:
    X, y, n = load_folder(folder)

model = build_crnn(width=X.shape[2])
model.load_weights(weights)

preds = []
for start in range(0, len(X), 100):
    preds += greedy_decode(model(X[start:start + 100], training=False).numpy())
truths = [labels_to_text(row[:length]) for row, length in zip(y, n)]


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
print(f"{folder} ({split}) | {weights}")
print(f"Lines wrong: {wrong} of {len(truths)}")
print(f"Substitutions: {sum(subs.values())} | Deletions: {sum(dels.values())} | Insertions: {sum(ins.values())}")
print("\nTop substitutions (true -> predicted):")
for (a, b), c in subs.most_common(12):
    print(f"  {show(a)} -> {show(b)}: {c}")
print("\nMost-missed characters:", [(show(a), c) for a, c in dels.most_common(8)])
print("Most-added characters: ", [(show(b), c) for b, c in ins.most_common(8)])
print("\nSample mistakes:")
shown = 0
for p, t in zip(preds, truths):
    if p != t and shown < 12:
        print(f"  truth {t!r:28} predicted {p!r}")
        shown += 1