import urllib.request
import zipfile
from pathlib import Path

URL = "https://guillaumejaume.github.io/FUNSD/dataset.zip"
OUT = Path("data/raw/funsd")
ZIP_PATH = OUT / "dataset.zip"

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    if not ZIP_PATH.exists():
        print("Downloading FUNSD (~16 MB)...")
        urllib.request.urlretrieve(URL, ZIP_PATH)
    with zipfile.ZipFile(ZIP_PATH, "r") as z:
        z.extractall(OUT)

    train_imgs = list((OUT / "dataset" / "training_data" / "images").glob("*.png"))
    test_imgs = list((OUT / "dataset" / "testing_data" / "images").glob("*.png"))
    print(f"Done! Train images: {len(train_imgs)} | Test images: {len(test_imgs)}")