import random

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models

from src.line_data import ALPHABET
from src.tagger_data import MAX_CHARS, TAGS, corrupt, encode, make_lines

VOCAB = len(ALPHABET) + 1  # character ids start at 1; 0 is padding
EPOCHS = 8
WEIGHTS = "models/tagger.weights.h5"


def build_tagger():
    chars = layers.Input(shape=(MAX_CHARS,), dtype="int32")
    x = layers.Embedding(VOCAB, 48, mask_zero=True)(chars)
    x = layers.Bidirectional(layers.LSTM(96, return_sequences=True))(x)
    x = layers.Dropout(0.2)(x)
    x = layers.Bidirectional(layers.LSTM(96, return_sequences=True))(x)
    return models.Model(chars, layers.Dense(len(TAGS), activation="softmax")(x), name="tagger")


def spans(tags, n):
    """Maximal runs of the same non-O tag among the first n characters: (tag, start, end)."""
    out, start, cur = [], 0, 0
    for i in range(n + 1):
        tag = int(tags[i]) if i < n else 0
        if tag != cur:
            if cur != 0:
                out.append((cur, start, i))
            start, cur = i, tag
    return out


def score(model, lines):
    """Entity-level scores: an entity counts only if its tag, start and end all match."""
    X, Y, M = encode(lines)
    pred = model.predict(X, batch_size=256, verbose=0).argmax(axis=-1)
    lengths = M.sum(axis=1).astype(int)
    tp, fp, fn = (np.zeros(len(TAGS)) for _ in range(3))
    for p, y, n in zip(pred, Y, lengths):
        true_spans, pred_spans = set(spans(y, n)), set(spans(p, n))
        for tag, _, _ in true_spans & pred_spans:
            tp[tag] += 1
        for tag, _, _ in pred_spans - true_spans:
            fp[tag] += 1
        for tag, _, _ in true_spans - pred_spans:
            fn[tag] += 1
    char_acc = float(((pred == Y) * M).sum() / M.sum())
    return char_acc, tp, fp, fn


def report(title, model, lines):
    char_acc, tp, fp, fn = score(model, lines)
    f1 = 2 * tp / np.maximum(2 * tp + fp + fn, 1)
    micro = 2 * tp[1:].sum() / (2 * tp[1:].sum() + fp[1:].sum() + fn[1:].sum())
    print(f"\n{title}: character accuracy {100 * char_acc:.2f}% | entity F1 {100 * micro:.2f}%")
    print("  per type:", {t: round(100 * float(f), 1) for t, f in zip(TAGS[1:], f1[1:])})


if __name__ == "__main__":
    tf.random.set_seed(1)
    train = make_lines(1500, seed=1)
    noisy = [corrupt(t, g) for t, g in train] + [corrupt(t, g) for t, g in train]
    X, Y, M = encode(train + noisy)

    dev = make_lines(300, seed=2)                    # its own random names and companies
    random.seed(5)
    dev_noisy = [corrupt(t, g, rate=0.05) for t, g in dev]
    Xd, Yd, Md = encode(dev)

    model = build_tagger()
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy")
    checkpoint = tf.keras.callbacks.ModelCheckpoint(
        WEIGHTS, save_weights_only=True, save_best_only=True, monitor="val_loss")
    model.fit(X, Y, sample_weight=M, validation_data=(Xd, Yd, Md), epochs=EPOCHS,
              batch_size=128, callbacks=[checkpoint], verbose=2)

    model.load_weights(WEIGHTS)
    report("Dev, clean text", model, dev)
    report("Dev, OCR-like corrupted text", model, dev_noisy)