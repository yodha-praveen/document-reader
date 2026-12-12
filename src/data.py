import numpy as np
from pathlib import Path
from PIL import Image
from sklearn.model_selection import train_test_split

SIZE = (40, 56)  # width, height after shrinking


def load_binary_dataset(folder="data/synthetic", positive="resume", seed=1):
    images, labels = [], []
    for class_dir in sorted(Path(folder).iterdir()):
        if not class_dir.is_dir():
            continue
        for path in sorted(class_dir.glob("*.png")):
            img = Image.open(path).convert("L").resize(SIZE)
            images.append(np.asarray(img, dtype=np.float32).flatten() / 255.0)
            labels.append(1 if class_dir.name == positive else 0)

    X = np.array(images)
    y = np.array(labels)

    X_train, X_rest, y_train, y_rest = train_test_split(
        X, y, test_size=0.4, stratify=y, random_state=seed)
    X_dev, X_test, y_dev, y_test = train_test_split(
        X_rest, y_rest, test_size=0.5, stratify=y_rest, random_state=seed)

    mean = X_train.mean(axis=0)  # from the training set only
    X_train, X_dev, X_test = X_train - mean, X_dev - mean, X_test - mean

    # the network expects shape (features, examples) and labels (1, examples)
    def pack(X, y):
        return X.T, y.reshape(1, -1)

    return pack(X_train, y_train), pack(X_dev, y_dev), pack(X_test, y_test), mean

def load_shifted(folder, mean, positive="resume"):
    """Loads a folder of images the same way, centered with the training mean."""
    images, labels = [], []
    for class_dir in sorted(Path(folder).iterdir()):
        if not class_dir.is_dir():
            continue
        for path in sorted(class_dir.glob("*.png")):
            img = Image.open(path).convert("L").resize(SIZE)
            images.append(np.asarray(img, dtype=np.float32).flatten() / 255.0)
            labels.append(1 if class_dir.name == positive else 0)
    X = np.array(images) - mean
    return X.T, np.array(labels).reshape(1, -1)