import random
import sys

import numpy as np

from src.line_data import encode_text, MAX_LEN
from src.make_lines import render_line, random_text
from src.crnn import build_crnn
from src.train_crnn import evaluate

# usage: python -m src.eval_per_font [WEIGHTS_FILE]
weights = sys.argv[1] if len(sys.argv) > 1 else "models/crnn_8fonts.weights.h5"
FONTS = ["segoeui.ttf", "comic.ttf", "consola.ttf", "calibri.ttf", "arial.ttf"]

model = build_crnn()
model.load_weights(weights)
print(weights)

for font in FONTS:
    random.seed(21)
    np.random.seed(21)
    images, labels, lengths = [], [], []
    for _ in range(300):
        text = random_text()
        images.append(np.asarray(render_line(text, [font]), dtype=np.float32) / 255.0)
        ids = encode_text(text)
        lengths.append(len(ids))
        labels.append(ids + [0] * (MAX_LEN - len(ids)))
    X = np.array(images)[..., np.newaxis]
    y = np.array(labels, dtype=np.int32)
    n = np.array(lengths, dtype=np.int32)
    cer, exact, _, _ = evaluate(model, X, y, n)
    print(f"{font:12} CER {cer:5.2f}% | exact {exact:5.1f}%")