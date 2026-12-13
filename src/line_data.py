import csv
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split

ALPHABET = ("abcdefghijklmnopqrstuvwxyz "  # ids 1-27 stay the same as before
            "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
            ".,:-@/()&'+")
CHAR_TO_ID = {c: i + 1 for i, c in enumerate(ALPHABET)}  # 0 is reserved for the CTC blank
ID_TO_CHAR = {i: c for c, i in CHAR_TO_ID.items()}
NUM_CLASSES = len(ALPHABET) + 1  # 27 characters + 1 blank = 28
MAX_LEN = 24


def encode_text(text):
    return [CHAR_TO_ID[c] for c in text]


def labels_to_text(ids):
    """Turns a padded label array back into text (zeros are skipped)."""
    return "".join(ID_TO_CHAR[int(i)] for i in ids if int(i) in ID_TO_CHAR)


def load_lines(folder="data/lines", seed=1):
    folder = Path(folder)
    images, labels, lengths = [], [], []
    with open(folder / "labels.csv", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            img = Image.open(folder / "images" / row["file"]).convert("L")
            images.append(np.asarray(img, dtype=np.float32) / 255.0)
            ids = encode_text(row["text"])
            lengths.append(len(ids))
            labels.append(ids + [0] * (MAX_LEN - len(ids)))

    X = np.array(images)[..., np.newaxis]       # shape (N, 32, 160, 1)
    y = np.array(labels, dtype=np.int32)        # shape (N, 12), padded with 0
    n = np.array(lengths, dtype=np.int32)       # real length of each label

    idx = np.arange(len(X))
    train_idx, rest_idx = train_test_split(idx, test_size=0.2, random_state=seed)
    dev_idx, test_idx = train_test_split(rest_idx, test_size=0.5, random_state=seed)
    return tuple((X[i], y[i], n[i]) for i in (train_idx, dev_idx, test_idx))

def load_folder(folder):
    """Loads a whole folder of line images plus labels.csv, with no splitting."""
    folder = Path(folder)
    images, labels, lengths = [], [], []
    with open(folder / "labels.csv", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            img = Image.open(folder / "images" / row["file"]).convert("L")
            images.append(np.asarray(img, dtype=np.float32) / 255.0)
            ids = encode_text(row["text"])
            lengths.append(len(ids))
            labels.append(ids + [0] * (MAX_LEN - len(ids)))
    X = np.array(images)[..., np.newaxis]
    return X, np.array(labels, dtype=np.int32), np.array(lengths, dtype=np.int32)