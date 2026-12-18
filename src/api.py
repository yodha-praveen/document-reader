import io
import time
from contextlib import asynccontextmanager

import tensorflow as tf
from fastapi import FastAPI, File, Form, UploadFile
from PIL import Image

from src.analyze_resume import extract_fields, match_score
from src.make_pages import H, W
from src.match_data import format_profile
from src.read_page import load_models
from src.train_siamese import MODEL_PATH as SIAMESE_PATH
from src.train_tagger import WEIGHTS as TAGGER_WEIGHTS, build_tagger

MODELS = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    unet, crnn = load_models(
        "models/unet_resumes_scan.weights.h5",
        "models/crnn_v6_scan.weights.h5",
    )
    tagger = build_tagger()
    tagger.load_weights(TAGGER_WEIGHTS)
    encoder = tf.keras.models.load_model(SIAMESE_PATH)
    MODELS.update({"unet": unet, "crnn": crnn, "tagger": tagger, "encoder": encoder})
    yield
    MODELS.clear()


app = FastAPI(title="Document Reader & Resume Matcher API", lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ok", "models": list(MODELS.keys())}


@app.post("/analyze")
async def analyze(
    file: UploadFile = File(...),
    job_description: str = Form(""),
):
    t0 = time.time()
    raw = await file.read()
    page = Image.open(io.BytesIO(raw)).convert("L")
    if page.size != (W, H):
        page = page.resize((W, H), Image.Resampling.BILINEAR)

    fields = extract_fields(page, MODELS["unet"], MODELS["crnn"], MODELS["tagger"])

    score = None
    if job_description.strip():
        title = fields.get("TITLE", [""])[0]
        degree = fields.get("DEGREE", [""])[0]
        skills = fields.get("SKILL", [])
        profile = format_profile(title, degree, skills)
        score = round(match_score(MODELS["encoder"], profile, job_description.lower()), 1)

    return {
        "filename": file.filename,
        "fields": fields,
        "match_score_pct": score,
        "latency_ms": round((time.time() - t0) * 1000, 1),
    }