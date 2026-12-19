import io
import time
from collections import defaultdict

import fitz
import gradio as gr
import numpy as np
import onnxruntime as ort
import tensorflow as tf
from PIL import Image

from src.analyze_resume import match_score
from src.find_lines import find_lines
from src.line_data import CHAR_TO_ID
from src.make_pages import H, SMALL, W
from src.match_data import format_profile
from src.postprocess import clean_fields
from src.read_page import line_canvas
from src.tagger_data import MAX_CHARS, TAGS, encode
from src.train_crnn import greedy_decode
from src.train_siamese import MODEL_PATH as SIAMESE_PATH
from src.train_tagger import WEIGHTS as TAGGER_WEIGHTS, build_tagger, spans

unet_sess = ort.InferenceSession("models/unet_real.onnx", providers=["CPUExecutionProvider"])
crnn_sess = ort.InferenceSession("models/crnn_v7_real.onnx", providers=["CPUExecutionProvider"])
tagger = build_tagger()
tagger.load_weights(TAGGER_WEIGHTS)
encoder = tf.keras.models.load_model(SIAMESE_PATH)


def ocr_image(page: Image.Image) -> list[str]:
    if page.size != (W, H):
        page = page.resize((W, H), Image.Resampling.BILINEAR)
    small = np.asarray(page.resize(SMALL, Image.Resampling.BILINEAR), dtype=np.float32)
    small = small[np.newaxis, ..., np.newaxis] / 255.0

    unet_in = unet_sess.get_inputs()[0].name
    mask = unet_sess.run(None, {unet_in: small})[0][0, ..., 0] > 0.5
    boxes = find_lines(mask)
    if not boxes:
        return []

    canvases = [line_canvas(page, b) for b in boxes]
    batch = np.array([np.asarray(c, dtype=np.float32) / 255.0 for c in canvases])[..., np.newaxis]
    crnn_in = crnn_sess.get_inputs()[0].name
    logits = crnn_sess.run(None, {crnn_in: batch})[0]
    return greedy_decode(logits)


def extract_lines(file_path: str) -> tuple[list[str], str]:
    if not file_path.lower().endswith(".pdf"):
        return ocr_image(Image.open(file_path).convert("L")), "image_ocr"

    doc = fitz.open(file_path)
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
    pred = tagger.predict(X, verbose=0).argmax(axis=-1)

    fields = defaultdict(list)
    for text, row in zip(cleaned, pred):
        for tag_id, s, e in spans(row, len(text)):
            val = text[s:e].strip()
            if val and val not in fields[TAGS[tag_id]]:
                fields[TAGS[tag_id]].append(val)
    return dict(fields)


def analyze(file_path: str, job_description: str):
    if not file_path:
        return {"error": "Please upload a PDF, PNG, or JPG resume."}, "N/A"
    t0 = time.time()
    lines, mode = extract_lines(file_path)
    fields = clean_fields(lines, tag_lines(lines))

    score_text = "No job description provided"
    if job_description and job_description.strip():
        profile = format_profile(
            fields.get("TITLE", [""])[0],
            fields.get("DEGREE", [""])[0],
            fields.get("SKILL", []),
        )
        score = round(match_score(encoder, profile, job_description.lower()), 1)
        score_text = f"{score}% match ({mode}, {round((time.time() - t0) * 1000, 1)} ms)"
    else:
        score_text = f"Mode: {mode} | Latency: {round((time.time() - t0) * 1000, 1)} ms"

    return fields, score_text


demo = gr.Interface(
    fn=analyze,
    inputs=[
        gr.File(label="Upload Resume (.pdf, .png, .jpg)", file_types=[".pdf", ".png", ".jpg", ".jpeg", ".webp", ".bmp"], type="filepath"),
        gr.Textbox(label="Job Description (optional)", placeholder="Seeking ML Engineer with Python, FastAPI, Docker, TensorFlow...", lines=4),
    ],
    outputs=[
        gr.JSON(label="Extracted Fields"),
        gr.Textbox(label="Match Score & Info"),
    ],
    title="Document Reader & Resume Matcher",
    description="ONNX U-Net + ONNX CRNN + BiLSTM Entity Tagger + Siamese Triplet-Loss Matcher.",
)

if __name__ == "__main__":
    demo.launch()