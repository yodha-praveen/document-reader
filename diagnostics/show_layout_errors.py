import sys

import numpy as np
from PIL import Image, ImageDraw

from src.find_lines import find_lines
from src.train_unet import load_pages
from src.unet import build_unet

# usage: python -m diagnostics.show_layout_errors NPZ_FILE WEIGHTS_FILE FIRST_HELD_OUT_PAGE
path, weights, demo_from = sys.argv[1], sys.argv[2], int(sys.argv[3])
X, Y, _, dev_i, _ = load_pages(path, demo_from)
model = build_unet()
model.load_weights(weights)
pred = model.predict(X[dev_i], batch_size=16, verbose=0)[..., 0] > 0.5
true = Y[dev_i][..., 0] > 0.5

bad = []
for k, (p, t) in enumerate(zip(pred, true)):
    n_pred, n_true = len(find_lines(p)), len(find_lines(t))
    if n_pred != n_true:
        bad.append((k, n_true, n_pred))
print("pages with a wrong box count (page number, true lines, predicted boxes):")
print([(int(dev_i[k]), a, b) for k, a, b in bad])

panels = []
for k, _, _ in bad[:3]:
    gray = (X[dev_i[k], ..., 0] * 255).astype(np.uint8)
    img = Image.fromarray(gray).convert("RGB").resize((480, 640), Image.Resampling.BILINEAR)
    draw = ImageDraw.Draw(img)
    for x, y, w, h in find_lines(true[k]):
        draw.rectangle((2 * x, 2 * y, 2 * (x + w), 2 * (y + h)), outline=(0, 170, 0))
    for x, y, w, h in find_lines(pred[k]):
        draw.rectangle((2 * x - 1, 2 * y - 1, 2 * (x + w) + 1, 2 * (y + h) + 1), outline=(255, 0, 0))
    panels.append(np.asarray(img))
if panels:
    Image.fromarray(np.hstack(panels)).save("reports/layout_errors.png")
    print("saved reports/layout_errors.png (green = true line, red = predicted box)")