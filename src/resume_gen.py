import json
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageFont

from src.line_data import ALPHABET
from src.make_pages import H, SMALL, W, Page, finish

FONTS = ["arial.ttf", "times.ttf", "verdana.ttf", "calibri.ttf", "georgia.ttf", "tahoma.ttf", "trebuc.ttf"]
FIRST = ["Aarav", "Priya", "Rohan", "Sneha", "Karthik", "Ananya", "Arjun", "Meera", "Vikram", "Divya",
         "Rahul", "Kavya", "Sanjay", "Neha", "Aditya", "Pooja", "Emily", "Daniel", "Sarah", "Michael",
         "Laura", "David", "Sofia", "James"]
LAST = ["Sharma", "Reddy", "Nair", "Iyer", "Patel", "Gupta", "Kumar", "Singh", "Menon", "Das", "Rao",
        "Verma", "Mehta", "Joshi", "Smith", "Brown", "Johnson", "Garcia", "Wilson", "Taylor"]
DOMAINS = ["gmail.com", "mail.com", "outlook.com", "uni.edu", "inbox.net"]
DEGREES = ["B.Tech in Computer Science", "B.Tech in Artificial Intelligence", "B.Sc in Data Science",
           "B.E. in Information Technology", "M.Tech in Machine Learning", "M.Sc in Statistics",
           "BCA in Computer Applications"]
PLACES = ["Madras", "Delhi", "Pune", "Hyderabad", "Bangalore", "Kolkata", "Mumbai", "Boston", "Toronto", "Leeds"]
KINDS = ["Institute of Technology", "University", "College of Engineering", "Institute of Science"]
COMPANIES = ["Acme Analytics", "Nimbus Labs", "Orbit Systems", "Vertex AI", "Bluewave Software",
             "Quantum Retail", "Helios Data", "Pixel Forge"]
TITLES = ["Machine Learning Intern", "Data Science Intern", "Software Engineering Intern",
          "Research Assistant", "AI Engineer Intern", "Data Analyst Intern"]
LANGS = ["Python", "C++", "SQL", "Java", "R", "JavaScript"]
LIBS = ["TensorFlow", "Keras", "PyTorch", "scikit-learn", "Pandas", "NumPy", "OpenCV", "Matplotlib"]
TOOLS = ["Git", "Docker", "Linux", "FastAPI", "Streamlit", "Flask", "Jupyter", "AWS"]
PROJECTS = ["Churn Prediction API", "Heart Disease Predictor", "Resume Parser", "Traffic Sign Classifier",
            "Sentiment Analysis App", "Image Captioning Model", "House Price Predictor", "FAQ Chatbot"]
CERTS = ["Deep Learning Specialization", "Machine Learning Course", "SQL Fundamentals",
         "Python for Data Science", "Cloud Practitioner"]
PROVIDERS = ["DeepLearning.AI", "Coursera", "Udemy", "NPTEL", "IBM", "Google"]
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def digits(n):
    return "".join(random.choice("0123456789") for _ in range(n))


def bullet():
    a, b = random.sample(LANGS + LIBS + TOOLS, 2)
    choices = [
        ["Built a model using ", (a, "SKILL"), " and ", (b, "SKILL")],
        ["Deployed the service with ", (a, "SKILL")],
        ["Reached an F1 score of 0.", digits(2)],
        ["Trained on ", f"{random.randint(2, 90)},{digits(3)}", " samples"],
        ["Wrote the pipeline in ", (a, "SKILL")],
        ["Cleaned the data with ", (a, "SKILL"), " and ", (b, "SKILL")],
    ]
    return random.choice(choices)


def education():
    blocks = []
    for _ in range(1 if random.random() < 0.7 else 2):
        start = random.randint(2014, 2023)
        years = f"{start} - {start + random.choice([2, 3, 4])}"
        college = f"{random.choice(PLACES)} {random.choice(KINDS)}"
        gpa = f"{random.uniform(6.5, 9.8):.2f}/10"
        blocks += [("subhead", [(random.choice(DEGREES), "DEGREE")]),
                   ("body", [(college, "ORG"), ", ", (years, "DATE")]),
                   ("body", ["CGPA: ", (gpa, "GPA")])]
    return blocks


def experience():
    start = random.randint(0, 8)
    year = random.randint(2022, 2026)
    dates = f"{MONTHS[start]} {year} - {MONTHS[start + random.randint(1, 3)]} {year}"
    blocks = [("subhead", [(random.choice(TITLES), "TITLE"), ", ", (random.choice(COMPANIES), "ORG")]),
              ("body", [(dates, "DATE")])]
    blocks += [("body", ["- "] + bullet()) for _ in range(random.randint(1, 2))]
    return blocks


def skills():
    blocks = []
    groups = [("Languages", LANGS), ("Libraries", LIBS), ("Tools", TOOLS)]
    for label, pool in random.sample(groups, random.randint(2, 3)):
        parts = [f"{label}: "]
        for i, item in enumerate(random.sample(pool, random.randint(2, 4))):
            if i:
                parts.append(", ")
            parts.append((item, "SKILL"))
        blocks.append(("body", parts))
    return blocks


def projects():
    blocks = []
    for title in random.sample(PROJECTS, random.randint(1, 2)):
        blocks.append(("subhead", [title]))
        blocks += [("body", ["- "] + bullet()) for _ in range(random.randint(1, 2))]
    return blocks


def certifications():
    return [("body", ["- ", random.choice(CERTS), ", ", (random.choice(PROVIDERS), "ORG")])
            for _ in range(random.randint(1, 2))]


def build_resume():
    """A list of (kind, parts). Parts are plain strings or (text, label) pairs."""
    first, last = random.choice(FIRST), random.choice(LAST)
    user = random.choice([f"{first}.{last}", f"{first}{last}", f"{first[0]}{last}"]).lower()
    email = f"{user}{random.choice(['', str(random.randint(1, 99))])}@{random.choice(DOMAINS)}"
    phone = random.choice([f"+91 {digits(5)} {digits(5)}", f"{digits(5)} {digits(5)}",
                           f"+1 {digits(3)} {digits(3)} {digits(4)}"])
    blocks = [("name", [(f"{first} {last}", "NAME")]),
              ("contact", ["Email: ", (email, "EMAIL")]),
              ("contact", ["Phone: ", (phone, "PHONE")])]
    sections = [("Education", education)]
    if random.random() < 0.5:
        sections.append(("Experience", experience))
    sections += [("Skills", skills), ("Projects", projects)]
    if random.random() < 0.5:
        sections.append(("Certifications", certifications))
    for heading, make in sections:
        blocks.append(("heading", [heading]))
        blocks += make()
    return blocks


def flatten(parts):
    """Joins the parts into one string and returns it with its [start, end, label] spans."""
    text, spans = "", []
    for part in parts:
        if isinstance(part, tuple):
            piece, label = part
            spans.append([len(text), len(text) + len(piece), label])
            text += piece
        else:
            text += part
    return text, spans


def fit_font(draw, text, name, size, max_width):
    """The largest font size, not above `size`, at which the text fits (never below 12)."""
    while True:
        font = ImageFont.truetype(name, size)
        if draw.textlength(text, font=font) <= max_width or size <= 12:
            return font
        size -= 1


class ResumePage(Page):
    def __init__(self):
        super().__init__()
        self.lines = []  # (text, spans) in drawing order, which is reading order
        self.sizes = []  # the font size each line was actually drawn at
        self.font_name = None

    def add(self, text, spans, xy, font, fill):
        assert all(c in ALPHABET for c in text), f"character outside the OCR alphabet: {text!r}"
        self.text(xy, text, font, fill)
        self.lines.append((text, spans))
        self.sizes.append(font.size)


def make_resume_page(font_name=None):
    font_name = font_name or random.choice(FONTS)
    page = ResumePage()
    page.font_name = font_name
    x = random.randint(28, 44)
    y = random.randint(22, 34)
    upper = random.random() < 0.4
    underline = random.random() < 0.7

    for kind, parts in build_resume():
        if y > H - (110 if kind == "heading" else 60):
            break
        text, spans = flatten(parts)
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
        font = fit_font(page.d, text, font_name, size, W - x - indent - 28)
        page.add(text, spans, (x + indent, y), font, fill)
        if kind == "heading" and underline:
            page.d.line((x, y + 25, W - x, y + 25), fill=0)
        y += step
    return page


if __name__ == "__main__":
    random.seed(7)
    np.random.seed(7)
    count, holdout = 900, 24
    out = Path("data/resumes")
    (out / "full").mkdir(parents=True, exist_ok=True)
    X, Y, truth = [], [], {}
    for i in range(count):
        page = make_resume_page()
        img, mask = finish(page)
        if i >= count - holdout:  # these pages stay out of every split, for end-to-end tests
            name = f"resume_{i:03d}"
            img.save(out / "full" / f"{name}.png")
            truth[name] = [{"text": t, "entities": s, "font": page.font_name, "size": z}
                           for (t, s), z in zip(page.lines, page.sizes)]
        X.append(np.asarray(img.resize(SMALL, Image.Resampling.BILINEAR), dtype=np.uint8))
        Y.append((np.asarray(mask.resize(SMALL, Image.Resampling.NEAREST)) > 127).astype(np.uint8))
    np.savez_compressed(out / "pages_small.npz", X=np.array(X), Y=np.array(Y))
    with open(out / "truth.json", "w", encoding="utf-8") as f:
        json.dump(truth, f, indent=1)
    print("Done:", len(X), "pages;", holdout, "held out with ground truth")