import random

import numpy as np
import tensorflow as tf
from PIL import Image

from src.crnn import build_crnn, ctc_loss
from src.line_data import CHAR_TO_ID, ID_TO_CHAR, MAX_LEN, encode_text
from src.make_lines import render_line

random.seed(1)
np.random.seed(1)
model = build_crnn(width=320)
model.load_weights("models/crnn_v2.weights.h5")

img = render_line("(5)", ["arial.ttf"], width=320)
img.resize((960, 96), Image.Resampling.NEAREST).save("reports/paren_probe.png")
logits = model(np.asarray(img, dtype=np.float32)[np.newaxis, ..., np.newaxis] / 255.0, training=False)
probs = tf.nn.softmax(logits).numpy()[0]  # (160 steps, 75 classes)

print("Steps where the model emits something other than blank:")
for step, cls in enumerate(probs.argmax(axis=1)):
    if cls != 0:
        print(f"  step {step:3d}: {ID_TO_CHAR[int(cls)]!r} (p={probs[step, cls]:.2f})")

paren_step = int(probs[:, CHAR_TO_ID[")"]].argmax())
top = np.argsort(probs[paren_step])[::-1][:3]
print(f"Step where ')' is most likely: {paren_step}; top classes there:",
      [("blank" if c == 0 else ID_TO_CHAR[int(c)], round(float(probs[paren_step, c]), 3)) for c in top])


def padded(text):
    ids = encode_text(text)
    return ids + [0] * (MAX_LEN - len(ids)), len(ids)


(a, la), (b, lb) = padded("(5)"), padded("(5")
loss = ctc_loss(np.array([a, b]), tf.repeat(logits, 2, axis=0), np.array([la, lb])).numpy()
print(f"CTC loss with the label '(5)': {loss[0]:.2f} | with the label '(5': {loss[1]:.2f}")