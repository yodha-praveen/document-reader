import random

import numpy as np
from PIL import Image

from src.make_pages import MAKERS, finish

random.seed(9)
np.random.seed(9)
panels = []
for maker in MAKERS:
    img, mask = finish(maker())
    rgb = np.stack([np.asarray(img)] * 3, axis=-1).astype(np.float32)
    m = np.asarray(mask) > 127
    rgb[m, 0] = 255        # tint the text areas red
    rgb[m, 1] *= 0.6
    rgb[m, 2] *= 0.6
    panels.append(rgb.astype(np.uint8))
Image.fromarray(np.hstack(panels)).save("reports/preview_pages.png")
print("saved reports/preview_pages.png")