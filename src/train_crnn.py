import sys
import time

import numpy as np
import tensorflow as tf

from src.line_data import load_lines, labels_to_text
from src.crnn import build_crnn, ctc_loss

BATCH = 32
EPOCHS = 30


def greedy_decode(logits):
    """Best symbol per time step, then merge repeats and drop blanks."""
    best = np.argmax(logits, axis=-1)  # (batch, time)
    texts = []
    for seq in best:
        ids, prev = [], -1
        for i in seq:
            if i != prev and i != 0:
                ids.append(int(i))
            prev = i
        texts.append(labels_to_text(ids))
    return texts


def edit_distance(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def evaluate(model, X, y, n):
    preds = []
    for start in range(0, len(X), 100):
        preds += greedy_decode(model(X[start:start + 100], training=False).numpy())
    truths = [labels_to_text(row[:length]) for row, length in zip(y, n)]
    errors = sum(edit_distance(p, t) for p, t in zip(preds, truths))
    chars = sum(len(t) for t in truths)
    exact = np.mean([p == t for p, t in zip(preds, truths)]) * 100
    return errors / chars * 100, exact, preds[0], truths[0]


if __name__ == "__main__":
    tf.random.set_seed(1)
    data_folder = sys.argv[1] if len(sys.argv) > 1 else "data/lines"
    weights_out = sys.argv[2] if len(sys.argv) > 2 else "models/crnn_lines.weights.h5"
    init_weights = sys.argv[3] if len(sys.argv) > 3 else None
    epochs = int(sys.argv[4]) if len(sys.argv) > 4 else EPOCHS
    lr = float(sys.argv[5]) if len(sys.argv) > 5 else 1e-3
    (X_train, y_train, n_train), (X_dev, y_dev, n_dev), _ = load_lines(data_folder)  # test set stays locked

    model = build_crnn(width=X_train.shape[2])
    if init_weights:
        model.load_weights(init_weights)
    steps_per_epoch = int(np.ceil(len(X_train) / BATCH))
    schedule = tf.keras.optimizers.schedules.CosineDecay(
        initial_learning_rate=lr, decay_steps=epochs * steps_per_epoch, alpha=0.01)
    optimizer = tf.keras.optimizers.Adam(learning_rate=schedule, clipnorm=5.0)

    @tf.function
    def train_step(x, y, n):
        with tf.GradientTape() as tape:
            logits = model(x, training=True)
            loss = tf.reduce_mean(ctc_loss(y, logits, n))
        grads = tape.gradient(loss, model.trainable_variables)
        optimizer.apply_gradients(zip(grads, model.trainable_variables))
        return loss

    dataset = (tf.data.Dataset.from_tensor_slices((X_train, y_train, n_train))
               .shuffle(len(X_train), seed=1).batch(BATCH))

    best_cer = float("inf")
    for epoch in range(1, epochs + 1):
        start = time.time()
        losses = [float(train_step(x, y, n)) for x, y, n in dataset]
        cer, exact, pred, truth = evaluate(model, X_dev, y_dev, n_dev)
        print(f"Epoch {epoch:2d} | loss {np.mean(losses):6.2f} | dev CER {cer:5.1f}% "
              f"| dev exact {exact:5.1f}% | {time.time() - start:.0f}s")
        print(f"         example: predicted {pred!r}  truth {truth!r}")
        if cer < best_cer:
            best_cer = cer
            model.save_weights(weights_out)