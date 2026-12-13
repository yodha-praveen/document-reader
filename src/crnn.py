import tensorflow as tf
from tensorflow.keras import layers, models

from src.line_data import NUM_CLASSES


def build_crnn(height=32, width=160, num_classes=NUM_CLASSES):
    inputs = layers.Input(shape=(height, width, 1))

    x = layers.Conv2D(16, 3, padding="same", activation="relu")(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPool2D(2)(x)           # height/2, width/2

    x = layers.Conv2D(32, 3, padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPool2D((2, 1))(x)           # height/4, width/2

    x = layers.Conv2D(64, 3, padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPool2D((2, 1))(x)      # height/8, width stays width/4

    # Turn the width into "time": one step per column,
    # each step described by (height x channels) features.
    time_steps = width // 2
    features = (height // 8) * 64
    x = layers.Permute((2, 1, 3))(x)     # (width, height, channels)
    x = layers.Reshape((time_steps, features))(x)

    x = layers.Bidirectional(layers.LSTM(64, return_sequences=True, dropout=0.2))(x)
    x = layers.Bidirectional(layers.LSTM(64, return_sequences=True, dropout=0.2))(x)

    outputs = layers.Dense(num_classes)(x)   # raw scores, shape (time_steps, 28)
    return models.Model(inputs, outputs, name="crnn")


def ctc_loss(labels, logits, label_lengths):
    """
    Per-example CTC loss.
    labels: (batch, 12) integers, padded with 0.  logits: (batch, time, 28).
    """
    batch = tf.shape(logits)[0]
    time_steps = tf.shape(logits)[1]
    return tf.nn.ctc_loss(
        labels=tf.cast(labels, tf.int32),
        logits=logits,
        label_length=tf.cast(label_lengths, tf.int32),
        logit_length=tf.fill([batch], time_steps),
        logits_time_major=False,
        blank_index=0,
    )