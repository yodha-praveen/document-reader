import random

import numpy as np
from PIL import Image

from src.make_pages import finish
from src.resume_gen import make_resume_page

random.seed(4)
np.random.seed(4)
panels = []
for k in range(3):
    page = make_resume_page()
    img, mask = finish(page)
    if k == 0:  # print the ground truth of the first page so we can check it
        for text, spans in page.lines:
            print(f"{text!r:62}", [(label, text[s:e]) for s, e, label in spans])
    rgb = np.stack([np.asarray(img)] * 3, axis=-1).astype(np.float32)
    m = np.asarray(mask) > 127
    rgb[m, 0] = 255
    rgb[m, 1] *= 0.6
    rgb[m, 2] *= 0.6
    panels.append(rgb.astype(np.uint8))
Image.fromarray(np.hstack(panels)).save("reports/preview_resumes.png")
print("saved reports/preview_resumes.png")