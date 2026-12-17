import numpy as np
import tensorflow as tf

from src.match_data import make_triplets
from src.siamese import build_encoder, triplet_loss

EPOCHS = 15
BATCH = 64
MODEL_PATH = "models/siamese_encoder.keras"


def evaluate(encoder, anchors, positives, negatives):
    ea = encoder(tf.constant(anchors), training=False)
    ep = encoder(tf.constant(positives), training=False)
    en = encoder(tf.constant(negatives), training=False)

    d_pos = tf.reduce_sum(tf.square(ea - ep), axis=-1).numpy()
    d_neg = tf.reduce_sum(tf.square(ea - en), axis=-1).numpy()
    acc = float(np.mean(d_pos < d_neg) * 100)

    pos_sim = float(np.mean(tf.reduce_sum(ea * ep, axis=-1).numpy()))
    neg_sim = float(np.mean(tf.reduce_sum(ea * en, axis=-1).numpy()))
    loss = float(triplet_loss(ea, ep, en))
    return loss, acc, pos_sim, neg_sim


if __name__ == "__main__":
    tf.random.set_seed(1)
    a_tr, p_tr, n_tr = make_triplets(2000, seed=1)
    a_dv, p_dv, n_dv = make_triplets(400, seed=2)

    encoder = build_encoder(a_tr + p_tr + n_tr)
    optimizer = tf.keras.optimizers.Adam(1e-3)

    @tf.function
    def train_step(a, p, n):
        with tf.GradientTape() as tape:
            ea, ep, en = encoder(a, training=True), encoder(p, training=True), encoder(n, training=True)
            loss = triplet_loss(ea, ep, en)
        grads = tape.gradient(loss, encoder.trainable_variables)
        optimizer.apply_gradients(zip(grads, encoder.trainable_variables))
        return loss

    ds = (tf.data.Dataset.from_tensor_slices((a_tr, p_tr, n_tr))
          .shuffle(len(a_tr), seed=1).batch(BATCH))

    best_loss = float("inf")
    for epoch in range(1, EPOCHS + 1):
        tr_losses = [float(train_step(a, p, n)) for a, p, n in ds]
        dv_loss, dv_acc, pos_sim, neg_sim = evaluate(encoder, a_dv, p_dv, n_dv)
        print(f"Epoch {epoch:2d} | train loss {np.mean(tr_losses):.4f} | "
              f"dev loss {dv_loss:.4f} | dev acc {dv_acc:5.1f}% | "
              f"sim pos {pos_sim:+.3f} vs neg {neg_sim:+.3f}")
        if dv_loss < best_loss:
            best_loss = dv_loss
            encoder.save(MODEL_PATH)