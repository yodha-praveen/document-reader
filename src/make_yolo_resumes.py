import math
import random
import shutil
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

import src.resume_gen as rg
from src.make_pages import H, W, finish

CLASSES = ["name", "contact", "heading", "date"]
OUT = Path("data/yolo_resumes")


def rotate_box(box, angle_deg):
    """Axis-aligned bounding box after PIL Image.rotate(angle_deg) around page center."""
    x0, y0, x1, y1 = box
    cx, cy = W / 2, H / 2
    rad = math.radians(angle_deg)
    ca, sa = math.cos(rad), math.sin(rad)
    pts = []
    for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1)):
        nx = cx + (x - cx) * ca + (y - cy) * sa
        ny = cy - (x - cx) * sa + (y - cy) * ca
        pts.append((nx, ny))
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    return max(0, min(xs)), max(0, min(ys)), min(W, max(xs)), min(H, max(ys))


def make_page_with_boxes():
    font_name = random.choice(rg.FONTS)
    page = rg.ResumePage()
    x = random.randint(28, 44)
    y = random.randint(22, 34)
    upper = random.random() < 0.4
    underline = random.random() < 0.7
    raw_boxes = []

    for kind, parts in rg.build_resume():
        if y > H - (110 if kind == "heading" else 60):
            break
        text, spans = rg.flatten(parts)
        indent = 10 if kind == "body" else 0
        if kind == "heading":
            y += 10
            text = text.upper() if upper else text
            size, fill, step = 18, 0, 34
        elif kind == "name":
            size, fill, step = random.randint(26, 30), 0, 52
        elif kind == "subhead":
            size, fill, step = 15, 20, 22
        elif kind == "contact":
            size, fill, step = 14, 40, 22
        else:
            size, fill, step = 14, random.choice([0, 40, 60]), 21

        font = rg.fit_font(page.d, text, font_name, size, W - x - indent - 28)
        xy = (x + indent, y)
        page.text(xy, text, font, fill)
        full_box = page.d.textbbox(xy, text, font=font)

        if kind in ("name", "contact", "heading"):
            raw_boxes.append((CLASSES.index(kind), full_box))
        for s, e, label in spans:
            if label == "DATE":
                dx0 = xy[0] + page.d.textlength(text[:s], font=font)
                dx1 = xy[0] + page.d.textlength(text[:e], font=font)
                raw_boxes.append((CLASSES.index("date"), (dx0, full_box[1], dx1, full_box[3])))

        if kind == "heading" and underline:
            page.d.line((x, y + 25, W - x, y + 25), fill=0)
        y += step

    angle = random.uniform(-2, 2)
    img = page.img.rotate(angle, fillcolor=255)
    arr = np.asarray(img, dtype=np.float32) + np.random.normal(0, random.uniform(2, 8), (H, W))
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    boxes = [(cls, rotate_box(b, angle)) for cls, b in raw_boxes]
    return img, boxes


def to_yolo(cls, box):
    x0, y0, x1, y1 = box
    return f"{cls} {(x0 + x1) / (2 * W):.6f} {(y0 + y1) / (2 * H):.6f} {(x1 - x0) / W:.6f} {(y1 - y0) / H:.6f}"


def save_preview(img, boxes, path="reports/preview_yolo.png"):
    colors = [(220, 40, 40), (30, 140, 220), (40, 170, 60), (200, 120, 0)]
    rgb = img.convert("RGB")
    d = ImageDraw.Draw(rgb)
    for cls, (x0, y0, x1, y1) in boxes:
        d.rectangle((x0, y0, x1, y1), outline=colors[cls], width=2)
    rgb.save(path)


if __name__ == "__main__":
    random.seed(42)
    np.random.seed(42)
    if OUT.exists():
        shutil.rmtree(OUT)

    for split, n in [("train", 500), ("val", 100)]:
        (OUT / "images" / split).mkdir(parents=True, exist_ok=True)
        (OUT / "labels" / split).mkdir(parents=True, exist_ok=True)
        for i in range(n):
            img, boxes = make_page_with_boxes()
            if split == "train" and i == 0:
                save_preview(img, boxes)
            stem = f"{split}_{i:04d}"
            img.save(OUT / "images" / split / f"{stem}.png")
            (OUT / "labels" / split / f"{stem}.txt").write_text(
                "\n".join(to_yolo(c, b) for c, b in boxes), encoding="utf-8"
            )

    yaml_text = (
        "path: /content/yolo_resumes\n"
        "train: images/train\n"
        "val: images/val\n"
        f"names: {CLASSES}\n"
    )
    (OUT / "data.yaml").write_text(yaml_text, encoding="utf-8")
    print("Done: 500 train, 100 val in", OUT)