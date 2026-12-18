import io
import time
from collections import defaultdict
from contextlib import asynccontextmanager
from src.postprocess import clean_fields
from pathlib import Path
from fastapi.responses import HTMLResponse

import fitz
import numpy as np
import onnxruntime as ort
import tensorflow as tf
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from PIL import Image

from src.analyze_resume import match_score
from src.find_lines import find_lines
from src.line_data import CHAR_TO_ID
from src.make_pages import H, SMALL, W
from src.match_data import format_profile
from src.read_page import line_canvas
from src.tagger_data import MAX_CHARS, TAGS, encode
from src.train_crnn import greedy_decode
from src.train_siamese import MODEL_PATH as SIAMESE_PATH
from src.train_tagger import WEIGHTS as TAGGER_WEIGHTS, build_tagger, spans

MAX_BYTES = 10 * 1024 * 1024  # 10 MB
ALLOWED_EXT = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".pdf"}
MODELS = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    unet_sess = ort.InferenceSession("models/unet_real.onnx", providers=["CPUExecutionProvider"])
    crnn_sess = ort.InferenceSession("models/crnn_v7_real.onnx", providers=["CPUExecutionProvider"])
    tagger = build_tagger()
    tagger.load_weights(TAGGER_WEIGHTS)
    encoder = tf.keras.models.load_model(SIAMESE_PATH)
    MODELS.update({"unet": unet_sess, "crnn": crnn_sess, "tagger": tagger, "encoder": encoder})
    yield
    MODELS.clear()


app = FastAPI(title="Document Reader & Resume Matcher API", lifespan=lifespan)


def ocr_image(page: Image.Image) -> list[str]:
    if page.size != (W, H):
        page = page.resize((W, H), Image.Resampling.BILINEAR)
    small = np.asarray(page.resize(SMALL, Image.Resampling.BILINEAR), dtype=np.float32)
    small = small[np.newaxis, ..., np.newaxis] / 255.0

    unet_in = MODELS["unet"].get_inputs()[0].name
    mask = MODELS["unet"].run(None, {unet_in: small})[0][0, ..., 0] > 0.5
    boxes = find_lines(mask)
    if not boxes:
        return []

    canvases = [line_canvas(page, b) for b in boxes]
    batch = np.array([np.asarray(c, dtype=np.float32) / 255.0 for c in canvases])[..., np.newaxis]
    crnn_in = MODELS["crnn"].get_inputs()[0].name
    logits = MODELS["crnn"].run(None, {crnn_in: batch})[0]
    return greedy_decode(logits)


def extract_lines_from_upload(raw: bytes, filename: str) -> tuple[list[str], str]:
    ext = "." + filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    if ext not in ALLOWED_EXT:
        raise HTTPException(400, f"Unsupported file type {ext!r}. Use PNG, JPG, or PDF.")

    if ext != ".pdf":
        img = Image.open(io.BytesIO(raw)).convert("L")
        return ocr_image(img), "image_ocr"

    doc = fitz.open(stream=raw, filetype="pdf")
    if len(doc) == 0:
        raise HTTPException(400, "Uploaded PDF has no pages.")

    lines, modes = [], set()
    for page in doc[:5]:
        txt = page.get_text("text").strip()
        if len(txt) >= 40:
            modes.add("pdf_text")
            lines.extend(ln.strip() for ln in txt.splitlines() if ln.strip())
        else:
            modes.add("pdf_ocr")
            pix = page.get_pixmap(dpi=150)
            img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples).convert("L")
            lines.extend(ocr_image(img))
    return lines, "+".join(sorted(modes))


def tag_lines(lines: list[str]) -> dict[str, list[str]]:
    cleaned = ["".join(c if c in CHAR_TO_ID else " " for c in ln)[:MAX_CHARS] for ln in lines if ln.strip()]
    if not cleaned:
        return {}
    X, _, _ = encode([(t, [0] * len(t)) for t in cleaned])
    pred = MODELS["tagger"].predict(X, verbose=0).argmax(axis=-1)

    fields = defaultdict(list)
    for text, row in zip(cleaned, pred):
        for tag_id, s, e in spans(row, len(text)):
            val = text[s:e].strip()
            if val and val not in fields[TAGS[tag_id]]:
                fields[TAGS[tag_id]].append(val)
    return dict(fields)

@app.get("/", response_class=HTMLResponse)
def home():
    return Path("src/static/index.html").read_text(encoding="utf-8")

@app.get("/health")
def health():
    return {"status": "ok", "models": list(MODELS.keys())}


@app.post("/analyze")
async def analyze(file: UploadFile = File(...), job_description: str = Form("")):
    raw = await file.read()
    if len(raw) > MAX_BYTES:
        raise HTTPException(413, "File too large (max 10 MB).")

    t0 = time.time()
    lines, mode = extract_lines_from_upload(raw, file.filename or "")
    fields = clean_fields(lines, tag_lines(lines))

    score = None
    if job_description.strip():
        profile = format_profile(
            fields.get("TITLE", [""])[0],
            fields.get("DEGREE", [""])[0],
            fields.get("SKILL", []),
        )
        score = round(match_score(MODELS["encoder"], profile, job_description.lower()), 1)

    return {
        "filename": file.filename,
        "mode": mode,
        "fields": fields,
        "match_score_pct": score,
        "latency_ms": round((time.time() - t0) * 1000, 1),
    }