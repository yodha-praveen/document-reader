import time

import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split

from src.crnn import build_crnn, ctc_loss
from src.funsd_data import load_funsd_words
from src.line_data import MAX_LEN, encode_text, load_lines
from src.train_crnn import evaluate

EPOCHS = 10
BATCH = 32
OUT_WEIGHTS = "models/crnn_v7_real.weights.h5"

if __name__ == "__main__":
    tf.random.set_seed(1)
    Xr, texts = load_funsd_words("training_data", max_words=10000)
    yr = np.array([encode_text(t) + [0] * (MAX_LEN - len(t)) for t in texts], dtype=np.int32)
    nr = np.array([len(t) for t in texts], dtype=np.int32)
    print(f"FUNSD train words: {len(Xr)}")

    (Xs, ys, ns), _, _ = load_lines("data/lines_scan")
    Xs, ys, ns = Xs[:2000], ys[:2000], ns[:2000]

    X = np.concatenate([Xr, Xs], axis=0)
    y = np.concatenate([yr, ys], axis=0)
    n = np.concatenate([nr, ns], axis=0)

    tr_i, dv_i = train_test_split(np.arange(len(X)), test_size=0.1, random_state=1)
    X_tr, y_tr, n_tr = X[tr_i], y[tr_i], n[tr_i]
    X_dv, y_dv, n_dv = X[dv_i], y[dv_i], n[dv_i]

    model = build_crnn(32, 480)
    model.load_weights("models/crnn_v6_scan.weights.h5")

    steps = int(np.ceil(len(X_tr) / BATCH))
    schedule = tf.keras.optimizers.schedules.CosineDecay(3e-4, EPOCHS * steps, alpha=0.05)
    optimizer = tf.keras.optimizers.Adam(learning_rate=schedule, clipnorm=5.0)

    @tf.function
    def train_step(xb, yb, nb):
        with tf.GradientTape() as tape:
            logits = model(xb, training=True)
            loss = tf.reduce_mean(ctc_loss(yb, logits, nb))
        grads = tape.gradient(loss, model.trainable_variables)
        optimizer.apply_gradients(zip(grads, model.trainable_variables))
        return loss

    ds = tf.data.Dataset.from_tensor_slices((X_tr, y_tr, n_tr)).shuffle(len(X_tr), seed=1).batch(BATCH)
    best_cer = float("inf")
    for epoch in range(1, EPOCHS + 1):
        t0 = time.time()
        losses = [float(train_step(xb, yb, nb)) for xb, yb, nb in ds]
        cer, exact, pred, truth = evaluate(model, X_dv, y_dv, n_dv)
        print(f"Epoch {epoch:2d} | loss {np.mean(losses):5.2f} | dev CER {cer:5.1f}% | dev exact {exact:5.1f}% | {time.time() - t0:.0f}s")
        if cer < best_cer:
            best_cer = cer
            model.save_weights(OUT_WEIGHTS)