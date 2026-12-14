import random

import numpy as np
import tensorflow as tf

from src.crnn import build_crnn
from src.line_data import CHAR_TO_ID, ID_TO_CHAR, load_lines
from src.make_lines import render_line

FONTS = ["arial.ttf", "times.ttf", "cour.ttf", "verdana.ttf",
         "calibri.ttf", "georgia.ttf", "tahoma.ttf", "trebuc.ttf"]

# 1. How often does each character occur in the training labels?
(_, y_train, _), _, _ = load_lines("data/lines_v2")
counts = np.bincount(y_train.ravel(), minlength=len(CHAR_TO_ID) + 1)
rare = sorted(range(1, len(counts)), key=lambda i: counts[i])[:8]
print("Rarest characters in the training labels:", [(ID_TO_CHAR[i], int(counts[i])) for i in rare])
print("'(' appears", int(counts[CHAR_TO_ID["("]]), "times; ')' appears", int(counts[CHAR_TO_ID[")"]]), "times")

# 2. Does the model give any probability to '(' and ')' on a line that has both?
random.seed(1)
np.random.seed(1)
model = build_crnn(width=320)
model.load_weights("models/crnn_v2.weights.h5")
imgs = [np.asarray(render_line("(5)", [f], width=320), dtype=np.float32) / 255.0 for f in FONTS]
probs = tf.nn.softmax(model(np.array(imgs)[..., np.newaxis], training=False)).numpy()
for font, p in zip(FONTS, probs):
    print(f"{font:12} highest probability at any step:  '(' {p[:, CHAR_TO_ID['(']].max():.3f}   "
          f"')' {p[:, CHAR_TO_ID[')']].max():.3f}")