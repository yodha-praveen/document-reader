import sys

import numpy as np

from src.crnn import build_crnn
from src.funsd_data import load_funsd_masks, load_funsd_words
from src.train_crnn import edit_distance, greedy_decode
from src.unet import build_unet

unet_w = sys.argv[1] if len(sys.argv) > 1 else "models/unet_resumes_scan.weights.h5"
crnn_w = sys.argv[2] if len(sys.argv) > 2 else "models/crnn_v6_scan.weights.h5"

X_u, Y_u = load_funsd_masks("testing_data")
unet = build_unet()
unet.load_weights(unet_w)
pred_u = unet.predict(X_u, batch_size=16, verbose=0) > 0.5
true_u = Y_u > 0.5
iou = np.logical_and(pred_u, true_u).sum() / np.logical_or(pred_u, true_u).sum()
print(f"FUNSD test U-Net IoU ({unet_w}): {iou:.3f}")

X_c, truths = load_funsd_words("testing_data", max_words=1000)
crnn = build_crnn(32, 480)
crnn.load_weights(crnn_w)
preds = []
for i in range(0, len(X_c), 100):
    preds += greedy_decode(crnn(X_c[i:i + 100], training=False).numpy())

errs = sum(edit_distance(p, t) for p, t in zip(preds, truths))
chars = sum(len(t) for t in truths)
exact = np.mean([p == t for p, t in zip(preds, truths)]) * 100
print(f"FUNSD test CRNN ({crnn_w}): CER {100 * errs / chars:.2f}% | exact {exact:.1f}% ({len(truths)} words)")
for i in range(5):
    print(f"  sample: truth {truths[i]!r:18} pred {preds[i]!r}")