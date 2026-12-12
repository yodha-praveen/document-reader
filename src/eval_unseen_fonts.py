import csv
from pathlib import Path

import numpy as np
from PIL import Image

from src.line_data import encode_text, MAX_LEN
from src.crnn import build_crnn
from src.train_crnn import evaluate

folder = Path("data/lines_unseen")
images, labels, lengths = [], [], []
with open(folder / "labels.csv", encoding="utf-8") as f:
    for row in csv.DictReader(f):
        img = Image.open(folder / "images" / row["file"]).convert("L")
        images.append(np.asarray(img, dtype=np.float32) / 255.0)
        ids = encode_text(row["text"])
        lengths.append(len(ids))
        labels.append(ids + [0] * (MAX_LEN - len(ids)))

X = np.array(images)[..., np.newaxis]
y = np.array(labels, dtype=np.int32)
n = np.array(lengths, dtype=np.int32)

model = build_crnn()
model.load_weights("models/crnn_lines.weights.h5")

cer, exact, pred, truth = evaluate(model, X, y, n)
print(f"UNSEEN FONTS  CER {cer:.2f}% | exact match {exact:.1f}% ({len(X)} lines)")
print(f"example: predicted {pred!r}  truth {truth!r}")