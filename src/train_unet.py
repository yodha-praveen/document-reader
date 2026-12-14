import sys
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split

from src.unet import build_unet, bce_dice_loss

EPOCHS = 25
BATCH = 8
WEIGHTS = "models/unet_pages.weights.h5"
DEMO_FROM = 888   # the last 12 pages stay out of every split, for the end-to-end demo
TYPES = ["resume", "form", "letter"]


def iou_metric(y_true, y_pred):
    y_true = tf.cast(y_true, tf.float32)
    pred = tf.cast(y_pred > 0.5, tf.float32)
    inter = tf.reduce_sum(y_true * pred)
    union = tf.reduce_sum(y_true) + tf.reduce_sum(pred) - inter
    return (inter + 1.0) / (union + 1.0)


def load_pages(path="data/pages/pages_small.npz", demo_from=DEMO_FROM):
    d = np.load(path)
    X = d["X"].astype(np.float32)[..., np.newaxis] / 255.0
    Y = d["Y"].astype(np.float32)[..., np.newaxis]
    idx = np.arange(demo_from)  # page i is of type i % 3
    train_i, rest_i = train_test_split(idx, test_size=0.2, stratify=idx % 3, random_state=1)
    dev_i, test_i = train_test_split(rest_i, test_size=0.5, stratify=rest_i % 3, random_state=1)
    return X, Y, train_i, dev_i, test_i


if __name__ == "__main__":
    # usage: python -m src.train_unet [NPZ WEIGHTS_OUT FIRST_HELD_OUT_PAGE INIT_WEIGHTS EPOCHS LEARNING_RATE]
    path = sys.argv[1] if len(sys.argv) > 1 else "data/pages/pages_small.npz"
    weights_out = sys.argv[2] if len(sys.argv) > 2 else WEIGHTS
    demo_from = int(sys.argv[3]) if len(sys.argv) > 3 else DEMO_FROM
    init_weights = sys.argv[4] if len(sys.argv) > 4 else None
    epochs = int(sys.argv[5]) if len(sys.argv) > 5 else EPOCHS
    lr = float(sys.argv[6]) if len(sys.argv) > 6 else 1e-3

    tf.random.set_seed(1)
    X, Y, train_i, dev_i, _ = load_pages(path, demo_from)  # the test pages stay locked
    print("pages:", len(train_i), "train,", len(dev_i), "dev")

    steps = int(np.ceil(len(train_i) / BATCH))
    schedule = tf.keras.optimizers.schedules.CosineDecay(lr, epochs * steps, alpha=0.01)

    model = build_unet()
    if init_weights:
        model.load_weights(init_weights)
    model.compile(optimizer=tf.keras.optimizers.Adam(schedule),
                  loss=bce_dice_loss, metrics=[iou_metric])
    checkpoint = tf.keras.callbacks.ModelCheckpoint(
        weights_out, save_weights_only=True, save_best_only=True,
        monitor="val_iou_metric", mode="max")
    model.fit(X[train_i], Y[train_i], validation_data=(X[dev_i], Y[dev_i]),
              epochs=epochs, batch_size=BATCH, callbacks=[checkpoint], verbose=2)

    model.load_weights(weights_out)
    pred = model.predict(X[dev_i], batch_size=16, verbose=0) > 0.5
    true = Y[dev_i] > 0.5
    inter = np.logical_and(pred, true).sum()
    union = np.logical_or(pred, true).sum()
    print(f"\nBest weights, overall dev IoU: {inter / union:.3f}")