import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split

from src.funsd_data import load_funsd_masks
from src.train_unet import iou_metric
from src.unet import bce_dice_loss, build_unet

EPOCHS = 15
BATCH = 8
OUT_WEIGHTS = "models/unet_real.weights.h5"

if __name__ == "__main__":
    tf.random.set_seed(1)
    Xf, Yf = load_funsd_masks("training_data")

    d = np.load("data/resumes_scan/pages_small.npz")
    Xr = d["X"][:150].astype(np.float32)[..., np.newaxis] / 255.0
    Yr = d["Y"][:150].astype(np.float32)[..., np.newaxis]

    X = np.concatenate([Xf, Xr], axis=0)
    Y = np.concatenate([Yf, Yr], axis=0)
    tr_i, dv_i = train_test_split(np.arange(len(X)), test_size=0.15, random_state=1)
    print(f"U-Net real+resume mix: {len(tr_i)} train, {len(dv_i)} dev")

    steps = int(np.ceil(len(tr_i) / BATCH))
    schedule = tf.keras.optimizers.schedules.CosineDecay(3e-4, EPOCHS * steps, alpha=0.05)

    model = build_unet()
    model.load_weights("models/unet_resumes_scan.weights.h5")
    model.compile(optimizer=tf.keras.optimizers.Adam(schedule),
                  loss=bce_dice_loss, metrics=[iou_metric])
    ckpt = tf.keras.callbacks.ModelCheckpoint(
        OUT_WEIGHTS, save_weights_only=True, save_best_only=True,
        monitor="val_iou_metric", mode="max")
    model.fit(X[tr_i], Y[tr_i], validation_data=(X[dv_i], Y[dv_i]),
              epochs=EPOCHS, batch_size=BATCH, callbacks=[ckpt], verbose=2)