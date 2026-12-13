import random

import numpy as np
from PIL import Image

from src.make_lines import render_line, random_text
from src.stylize import stylize

random.seed(3)
np.random.seed(3)
rows = []
for _ in range(8):
    img = render_line(random_text(), ["comic.ttf", "consola.ttf", "arial.ttf"], style=stylize)
    rows.append(np.asarray(img))
sheet = Image.fromarray(np.vstack(rows))
sheet = sheet.resize((160 * 4, 32 * 8 * 4), Image.Resampling.NEAREST)
sheet.save("reports/preview_stylized.png")
print("saved reports/preview_stylized.png")