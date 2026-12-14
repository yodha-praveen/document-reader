import sys
import random

import numpy as np

from src.crnn import build_crnn
from src.make_lines import render_line
from src.train_crnn import greedy_decode

FONTS = ["arial.ttf", "times.ttf", "cour.ttf", "verdana.ttf",
         "calibri.ttf", "georgia.ttf", "tahoma.ttf", "trebuc.ttf"]
TESTS = ["Gg (2025)", "(vosr)", "Ab (Cd)", "abc (xyz) def", "(abc) def",
         "f(x) y", "a) b", "x)", "(5)", "2025)"]

random.seed(1)
np.random.seed(1)
model = build_crnn(width=320)
model.load_weights(sys.argv[1])

for text in TESTS:
    imgs = [np.asarray(render_line(text, [f], width=320), dtype=np.float32) / 255.0 for f in FONTS]
    out = greedy_decode(model(np.array(imgs)[..., np.newaxis], training=False).numpy())
    right = sum(o == text for o in out)
    print(f"{text!r:16} exact in {right} of {len(FONTS)} fonts | first three reads: {out[:3]}")