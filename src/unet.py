import tensorflow as tf
from tensorflow.keras import layers, models


def conv_block(x, filters):
    x = layers.Conv2D(filters, 3, padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Conv2D(filters, 3, padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    return x


def build_unet(height=320, width=240, base=8):
    inputs = layers.Input(shape=(height, width, 1))

    c1 = conv_block(inputs, base)                       # 320 x 240
    c2 = conv_block(layers.MaxPool2D(2)(c1), base * 2)  # 160 x 120
    c3 = conv_block(layers.MaxPool2D(2)(c2), base * 4)  # 80 x 60
    b = conv_block(layers.MaxPool2D(2)(c3), base * 8)   # 40 x 30, bottom of the U

    u3 = layers.Conv2DTranspose(base * 4, 2, strides=2, padding="same")(b)
    c4 = conv_block(layers.Concatenate()([u3, c3]), base * 4)
    u2 = layers.Conv2DTranspose(base * 2, 2, strides=2, padding="same")(c4)
    c5 = conv_block(layers.Concatenate()([u2, c2]), base * 2)
    u1 = layers.Conv2DTranspose(base, 2, strides=2, padding="same")(c5)
    c6 = conv_block(layers.Concatenate()([u1, c1]), base)

    outputs = layers.Conv2D(1, 1, activation="sigmoid")(c6)  # per-pixel text probability
    return models.Model(inputs, outputs, name="unet")


def bce_dice_loss(y_true, y_pred):
    y_true = tf.cast(y_true, tf.float32)
    bce = tf.reduce_mean(tf.keras.losses.binary_crossentropy(y_true, y_pred))
    inter = tf.reduce_sum(y_true * y_pred, axis=(1, 2, 3))
    total = tf.reduce_sum(y_true, axis=(1, 2, 3)) + tf.reduce_sum(y_pred, axis=(1, 2, 3))
    dice = 1.0 - (2.0 * inter + 1.0) / (total + 1.0)
    return bce + tf.reduce_mean(dice)