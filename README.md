# Document Reader & Resume–JD Matcher

End-to-end Document AI pipeline that extracts structured fields (`NAME`, `EMAIL`, `PHONE`, `DEGREE`, `ORG`, `DATE`, `GPA`, `TITLE`, `SKILL`) from resumes (`.pdf`, `.png`, `.jpg`) and computes a semantic match score against a job description.

**Live Demo (Hugging Face Spaces):** https://praveenyodha-document-reader.hf.space

---

## Architecture

1. **From-Scratch Neural Network (`src/nn_scratch.py`)**: NumPy-only MLP with He initialization, manual backprop, and numerical gradient checking (`3.2e-09` relative error).
2. **Layout / Text-Line Segmentation (`src/unet.py`, `src/train_unet_real.py`)**: U-Net (`122K` params) trained with BCE + Dice loss. Fine-tuned on synthetic scans and real FUNSD scans (`0.533 → 0.710` IoU on 50 unseen real scans).
3. **Field Detection (`src/make_yolo_resumes.py`)**: YOLOv8n fine-tuned on Colab T4 GPU for `name`, `contact`, `heading`, and `date` boxes (`1.000` mAP@50, `0.922` mAP@50-95).
4. **Text-Line OCR (`src/crnn.py`, `src/train_crnn_real.py`)**: CNN + 2× BiLSTM + CTC loss (`290K` params, 74-char alphabet). Fine-tuned on scan-degraded crops and real FUNSD words (`53.68% → 17.58%` CER on 50 unseen real scans).
5. **Entity Tagging & Post-Processing (`src/train_tagger.py`, `src/postprocess.py`)**: Character-level BiLSTM tagger trained with OCR-like noise augmentation, paired with deterministic regex extractors (`EMAIL`, `PHONE`, `GPA`, `DATE`) and cleanup filters for real-world PDFs.
6. **Resume–JD Matching (`src/siamese.py`)**: Siamese text encoder trained with triplet loss (`100.0%` dev triplet accuracy across 5 role tracks).
7. **Serving & UI (`src/api.py`, `src/static/index.html`, `app.py`, `src/export_onnx.py`)**:
   - FastAPI backend + built-in Web UI (`GET /`, `GET /health`, `POST /analyze`).
   - Smart PDF routing via PyMuPDF: digital PDFs extract text directly; scanned PDFs and images run ONNX U-Net + ONNX CRNN.
   - Deployed publicly on Hugging Face Spaces using Gradio (`app.py`).

---

## Key Experiments & Results

| Experiment | Metric / Result |
|---|---|
| **CRNN CTC Resolution (40 → 80 steps)** | Dev CER `1.8% → 0.3%`, test CER `0.19%` (98.8% exact) |
| **Font Generalization (4 → 8 fonts)** | Held-out unseen-font CER `4.99% → 3.32%` (`4.42%` with stylize aug — documented in `reports/ocr_results.md`) |
| **YOLOv8n Field Detection (Colab T4)** | `1.000` mAP@50, `0.922` mAP@50-95 (`name` 0.952, `heading` 0.952, `contact` 0.901, `date` 0.881) |
| **Phone-Photo Scan Mismatch (Week 9)** | Clean models `0/24` pages → fine-tuned U-Net + CRNN `24/24` pages, CER `65.72% → 7.30%`, approx fields `9.3% → 87.2%` |
| **Clean Regression Check (after Week 9)** | `24/24` pages, `1.68%` CER, `87.8%` exact / `98.6%` approx |
| **Real FUNSD Test Scans (50 unseen)** | U-Net IoU `0.533 → 0.710`; CRNN CER `53.68% → 17.58%` (`14.5% → 50.1%` exact words) |
| **ONNX Runtime CPU Inference** | U-Net `9.3 ms` (`max diff 2.74e-06`), CRNN `32.6 ms` for 20 lines (`max diff 3.00e-05`) |

---

## Deployment

### 1. Live Demo (Hugging Face Spaces)
Try the hosted Gradio app directly in your browser (no setup required):
- **https://praveenyodha-document-reader.hf.space**

### 2. Local FastAPI + Web UI
```powershell
.venv\Scripts\activate
pip install -r requirements.txt
uvicorn src.api:app --host 127.0.0.1 --port 8000
```
- **Web UI:** `http://127.0.0.1:8000/`
- **Swagger API Docs:** `http://127.0.0.1:8000/docs`

### 3. Docker (Self-Hosted)
Uses the slim Linux dependency file (`requirements-docker.txt`) and listens on port `7860`:
```powershell
docker build -t document-reader .
docker run -p 7860:7860 document-reader
```
*(Ensure the 4 model files exist in `models/`: `unet_real.onnx`, `crnn_v7_real.onnx`, `tagger.weights.h5`, and `siamese_encoder.keras`.)*

### 4. Automated Tests
```powershell
python -m pytest -v
```
Covers regex/filter post-processing and FastAPI endpoints (`/`, `/health`, `/analyze`, and `400` validation on unsupported file types).

---

## Limitations & Future Improvements

- **Entity Tagging on Real Prose:** The BiLSTM tagger was trained on synthetic single-line templates; hybrid regex/filtering cleans `EMAIL`, `PHONE`, `GPA`, and `DATE`, but fine-tuning a transformer NER model on real annotated resumes would further improve `SKILL`, `ORG`, and `TITLE` precision.
- **Handwriting & Complex Layouts:** Adding real handwriting datasets (e.g., IAM) and multi-column layout datasets (e.g., DocLayNet) would broaden generalization beyond single-column resumes and FUNSD-style scans.