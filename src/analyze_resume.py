import json
import sys
from collections import defaultdict
from pathlib import Path

import tensorflow as tf
from PIL import Image

from src.match_data import format_profile, make_jd
from src.read_page import load_models, read_page
from src.tagger_data import TAGS, encode
from src.train_siamese import MODEL_PATH as SIAMESE_PATH
from src.train_tagger import WEIGHTS as TAGGER_WEIGHTS, build_tagger, spans


def extract_fields(page, unet, crnn, tagger):
    _, texts, _ = read_page(page, unet, crnn)
    X, _, _ = encode([(t, [0] * len(t)) for t in texts])
    pred = tagger.predict(X, verbose=0).argmax(axis=-1)

    fields = defaultdict(list)
    for text, row in zip(texts, pred):
        for tag_id, s, e in spans(row, len(text)):
            val = text[s:e].strip()
            if val and val not in fields[TAGS[tag_id]]:
                fields[TAGS[tag_id]].append(val)
    return dict(fields)


def match_score(encoder, profile_text, jd_text):
    embs = encoder(tf.constant([profile_text, jd_text]), training=False)
    sim = float(tf.reduce_sum(embs[0] * embs[1]).numpy())
    # Map cosine similarity [-1, 1] -> [0, 100]%
    return max(0.0, min(100.0, (sim + 1.0) * 50.0))


if __name__ == "__main__":
    img_path = (Path(sys.argv[1]) if len(sys.argv) > 1
                else sorted(Path("data/resumes/full").glob("*.png"))[0])

    unet, crnn = load_models()
    tagger = build_tagger()
    tagger.load_weights(TAGGER_WEIGHTS)
    encoder = tf.keras.models.load_model(SIAMESE_PATH)

    page = Image.open(img_path).convert("L")
    fields = extract_fields(page, unet, crnn, tagger)

    print(f"Resume: {img_path}")
    print(json.dumps(fields, indent=2))

    title = fields.get("TITLE", [""])[0]
    degree = fields.get("DEGREE", [""])[0]
    skills = fields.get("SKILL", [])
    profile = format_profile(title, degree, skills)

    print("\nJob Description Match Scores:")
    for role in ["ML Engineer", "Data Analyst", "Backend Engineer", "Cloud DevOps"]:
        jd = make_jd(role)
        score = match_score(encoder, profile, jd)
        print(f"  {role:18s}: {score:5.1f}%  | JD: {jd}")