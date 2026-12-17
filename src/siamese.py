import tensorflow as tf
from tensorflow.keras import layers, models


def build_encoder(texts_for_vocab, max_tokens=500, seq_len=32, emb_dim=32):
    """Shared encoder: raw text string -> L2-normalized 32-dim embedding."""
    vectorizer = layers.TextVectorization(
        max_tokens=max_tokens,
        output_mode="int",
        output_sequence_length=seq_len,
    )
    vectorizer.adapt(texts_for_vocab)

    text_in = layers.Input(shape=(), dtype=tf.string, name="text")
    x = vectorizer(text_in)
    x = layers.Embedding(max_tokens, emb_dim, mask_zero=True)(x)
    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dense(64, activation="relu")(x)
    x = layers.Dense(32)(x)
    emb = layers.UnitNormalization(axis=-1)(x)
    return models.Model(text_in, emb, name="siamese_encoder")


def triplet_loss(a, p, n, margin=0.3):
    """Pushes positive closer to anchor than negative by at least `margin`."""
    d_pos = tf.reduce_sum(tf.square(a - p), axis=-1)
    d_neg = tf.reduce_sum(tf.square(a - n), axis=-1)
    return tf.reduce_mean(tf.maximum(d_pos - d_neg + margin, 0.0))