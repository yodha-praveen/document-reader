import csv
import sys
from pathlib import Path

import numpy as np
from PIL import Image

folder = Path(sys.argv[1])
with open(folder / "labels.csv", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))[:12]
sheet = np.vstack([np.asarray(Image.open(folder / "images" / r["file"]).convert("L")) for r in rows])
Image.fromarray(sheet).resize((sheet.shape[1] * 3, sheet.shape[0] * 3),
                              Image.Resampling.NEAREST).save("reports/preview_lines_v2.png")
for i, r in enumerate(rows, 1):
    print(f"{i:2d}  {r['text']}")