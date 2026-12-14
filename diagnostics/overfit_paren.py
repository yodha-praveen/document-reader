import csv
from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image

from src.crnn import build_crnn, ctc_loss
from src.line_data import encode_text, MAX_LEN
from src.train_crnn import greedy_decode

folder = Path("data/lines_v2")
images, labels, lengths, texts = [], [], [], []
with open(folder / "labels.csv", encoding="utf-8") as f:
    for row in csv.DictReader(f):
        if ")" in row["text"] and len(texts) < 32:
            img = Image.open(folder / "images" / row["file"]).convert("L")
            images.append(np.asarray(img, dtype=np.float32) / 255.0)
            ids = encode_text(row["text"])
            lengths.append(len(ids))
            labels.append(ids + [0] * (MAX_LEN - len(ids)))
            texts.append(row["text"])

X = np.array(images)[..., np.newaxis]
y = np.array(labels, dtype=np.int32)
n = np.array(lengths, dtype=np.int32)

model = build_crnn(width=320)
model.load_weights("models/crnn_v2.weights.h5")
optimizer = tf.keras.optimizers.Adam(1e-3)

for step in range(121):
    with tf.GradientTape() as tape:
        loss = tf.reduce_mean(ctc_loss(y, model(X, training=True), n))
    grads = tape.gradient(loss, model.trainable_variables)
    optimizer.apply_gradients(zip(grads, model.trainable_variables))
    if step % 20 == 0:
        print(f"step {step:3d}: loss {float(loss):.3f}")

reads = greedy_decode(model(X, training=False).numpy())
right = sum(r == t for r, t in zip(reads, texts))
print(f"{right} of {len(texts)} lines read exactly after overfitting")
print([(t, r) for t, r in zip(texts[:4], reads[:4])])