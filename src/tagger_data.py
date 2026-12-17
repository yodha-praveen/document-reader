import random

import numpy as np

import src.resume_gen as rg
from src.line_data import CHAR_TO_ID
from src.text_gen import capitalized

TAGS = ["O", "NAME", "EMAIL", "PHONE", "DEGREE", "ORG", "DATE", "GPA", "TITLE", "SKILL"]
TAG_ID = {t: i for i, t in enumerate(TAGS)}
MAX_CHARS = 80

# A wider skill list than the page generator uses (shared by every split on purpose).
# This changes only this process; the page generator on disk is untouched.
rg.LANGS += ["Go", "Rust", "Scala", "MATLAB", "TypeScript", "Kotlin", "Bash"]
rg.LIBS += ["Seaborn", "SciPy", "XGBoost", "LightGBM", "Hugging Face", "Transformers",
            "spaCy", "NLTK", "Plotly", "Spark"]
rg.TOOLS += ["Kubernetes", "PostgreSQL", "MongoDB", "Airflow", "MLflow", "GitHub",
             "Tableau", "Excel", "Azure", "GCP"]
BASE = {name: list(getattr(rg, name)) for name in ("FIRST", "LAST", "PLACES", "COMPANIES")}

LOOKALIKES = {"I": "l", "l": "I", "O": "0", "0": "O", "1": "l", "a": "o", "o": "a", "e": "c",
              "c": "e", "t": "l", "h": "n", "n": "h", "r": "n", "S": "s", "s": "S", "W": "w",
              "w": "W", "v": "V", "V": "v", "u": "v", "m": "n", "i": "l", ".": ",", ",": "."}
NARROW = set("iltjf.,:'()-")


def set_vocab(seed):
    """New random names, places and companies for each split, so a dev or test name
    is never one the tagger trained on."""
    random.seed(seed + 1000)
    rg.FIRST = BASE["FIRST"] + [capitalized(3, 8) for _ in range(150)]
    rg.LAST = BASE["LAST"] + [capitalized(3, 9) for _ in range(150)]
    rg.PLACES = BASE["PLACES"] + [capitalized(4, 9) for _ in range(40)]
    rg.COMPANIES = BASE["COMPANIES"] + [
        f"{capitalized(3, 7)} {random.choice(['Labs', 'Systems', 'Analytics', 'Software', 'Technologies'])}"
        for _ in range(40)]


def make_lines(n_resumes, seed, upper_headings=0.4):
    """Text lines of n random resumes, each with one tag id per character."""
    set_vocab(seed)
    random.seed(seed)
    lines = []
    for _ in range(n_resumes):
        upper = random.random() < upper_headings
        for kind, parts in rg.build_resume():
            text, spans = rg.flatten(parts)
            if kind == "heading" and upper:
                text = text.upper()
            tags = [0] * len(text)
            for start, end, label in spans:
                for i in range(start, end):
                    tags[i] = TAG_ID[label]
            lines.append((text, tags))
    return lines


def corrupt(text, tags, rate=0.04):
    """OCR-like mistakes: drop narrow characters, swap look-alikes. Tags stay aligned."""
    out_text, out_tags = [], []
    for ch, tag in zip(text, tags):
        if ch in NARROW and random.random() < rate:
            continue
        if ch in LOOKALIKES and random.random() < rate:
            ch = LOOKALIKES[ch]
        out_text.append(ch)
        out_tags.append(tag)
    return ("".join(out_text), out_tags) if out_text else (text, tags)


def encode(lines):
    """Padded arrays: characters, tags, and a mask that is 1 on real characters."""
    X = np.zeros((len(lines), MAX_CHARS), dtype=np.int32)
    Y = np.zeros((len(lines), MAX_CHARS), dtype=np.int32)
    M = np.zeros((len(lines), MAX_CHARS), dtype=np.float32)
    for i, (text, tags) in enumerate(lines):
        n = len(text)
        assert n <= MAX_CHARS, text
        X[i, :n] = [CHAR_TO_ID[c] for c in text]
        Y[i, :n] = tags
        M[i, :n] = 1.0
    return X, Y, M


if __name__ == "__main__":
    lines = make_lines(300, seed=2)
    print(len(lines), "lines; longest:", max(len(t) for t, _ in lines), "characters")
    train_names = set(BASE["FIRST"])
    print("example names from this split:", [rg.FIRST[i] for i in (30, 90, 170)])