import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

W, H = 400, 560
OUT = Path("data/synthetic")

NAMES = ["Ravi Kumar", "Priya Nair", "Arjun Mehta", "Sneha Reddy", "Karthik Raj", "Anita Das"]
LABELS = ["Name", "Date of Birth", "Address", "Phone", "Email", "Signature"]
WORDS = ("please find the details of my application for the position and kindly consider "
         "my profile for the role with regards to the project work team report").split()


def get_font(size):
    for name in ("arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def random_line(n_words):
    return " ".join(random.choice(WORDS) for _ in range(n_words))


def new_page():
    img = Image.new("L", (W, H), random.randint(235, 255))
    return img, ImageDraw.Draw(img)


def make_resume():
    img, d = new_page()
    x = random.randint(20, 40)
    y = random.randint(20, 35)
    d.text((x, y), random.choice(NAMES), font=get_font(random.randint(22, 28)), fill=0)
    y += 50
    for heading in ["Education", "Skills", "Experience"]:
        d.text((x, y), heading, font=get_font(16), fill=0)
        d.line((x, y + 20, W - x, y + 20), fill=0)
        y += 30
        for _ in range(random.randint(2, 3)):
            d.text((x + 10, y), "- " + random_line(random.randint(3, 5)), font=get_font(11), fill=60)
            y += 18
        y += 15
    return img


def make_form():
    img, d = new_page()
    x = random.randint(20, 40)
    d.text((x, 25), "Application Form", font=get_font(22), fill=0)
    y = 80
    for label in random.sample(LABELS, random.randint(4, 6)):
        d.text((x, y), label + ":", font=get_font(12), fill=0)
        d.rectangle((x + 110, y - 4, W - x, y + 20), outline=0)
        y += 45
    return img


def make_letter():
    img, d = new_page()
    x = random.randint(25, 45)
    d.text((W - 150, 30), f"{random.randint(1, 28)} March 2026", font=get_font(11), fill=0)
    y = 90
    for _ in range(3):
        d.text((x, y), random_line(3), font=get_font(11), fill=0)
        y += 16
    y += 20
    for _ in range(random.randint(12, 16)):
        d.text((x, y), random_line(random.randint(7, 9)), font=get_font(11), fill=40)
        y += 18
    d.text((x, y + 20), "Yours sincerely,", font=get_font(11), fill=0)
    d.text((x, y + 40), random.choice(NAMES), font=get_font(11), fill=0)
    return img


def augment(img):
    img = img.rotate(random.uniform(-2, 2), fillcolor=255)
    arr = np.asarray(img, dtype=np.float32)
    arr = arr + np.random.normal(0, random.uniform(2, 8), arr.shape)
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


MAKERS = {"resume": make_resume, "form": make_form, "letter": make_letter}

if __name__ == "__main__":
    random.seed(0)
    np.random.seed(0)
    per_class = 200
    for label, maker in MAKERS.items():
        folder = OUT / label
        folder.mkdir(parents=True, exist_ok=True)
        for i in range(per_class):
            augment(maker()).save(folder / f"{label}_{i:04d}.png")
    print("Done")