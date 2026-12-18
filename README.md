# Document Reader & Resume–JD Matcher

End-to-end Document AI pipeline built from scratch in Python, NumPy, TensorFlow/Keras, YOLOv8n, FastAPI, and ONNX Runtime. Given a resume image (clean or phone-photo scan) and a job description, it extracts structured fields (`NAME`, `EMAIL`, `PHONE`, `DEGREE`, `ORG`, `DATE`, `GPA`, `TITLE`, `SKILL`) and computes a semantic match score.

## Architecture

1. **From-Scratch Neural Network (`src/nn_scratch.py`)**: NumPy-only MLP with He initialization, manual backprop, and numerical gradient checking (`3.2e-09` relative error).
2. **Layout / Line Segmentation (`src/unet.py`)**: U-Net (`122K` params) trained with BCE + Dice loss (`0.981` dev IoU; `24/24` scan pages after scan-style fine-tuning).
3. **Field Detection (`src/make_yolo_resumes.py`)**: YOLOv8n fine-tuned on Colab T4 GPU for `name`, `contact`, `heading`, and `date` boxes (`1.000` mAP@50, `0.922` mAP@50-95).
4. **Text-Line OCR (`src/crnn.py`)**: CNN + 2× BiLSTM + CTC loss (`290K` params, 74-char alphabet).
5. **Entity Tagging (`src/train_tagger.py`)**: Character-level BiLSTM tagger trained with OCR-like noise augmentation (`89.1%` exact / `99.0%` approx on clean resumes; `57.3%` exact / `87.2%` approx on scanned resumes).
6. **Resume–JD Matching (`src/siamese.py`)**: Siamese text encoder trained with triplet loss (`100%` dev triplet accuracy across 5 role tracks).
7. **Serving (`src/api.py`, `src/export_onnx.py`)**: FastAPI endpoint (`POST /analyze`) + ONNX Runtime CPU export.

## Key Experiments & Results

- **CRNN Time Resolution:** Error analysis showed deleted narrow/doubled letters (`i`, `l`, `ff`). Doubling CTC time steps (`40 → 80`) cut synthetic dev CER from `1.8% → 0.3%` (`0.19%` test CER).
- **Font Generalization:** Unseen fonts raised CER from `0.19% → 4.99%`; expanding from 4 to 8 training fonts reduced held-out CER to `3.32%`. Slant/weight/width augmentation did not help (`4.42%`), documented in `reports/ocr_results.md`.
- **Data Mismatch (Phone-Photo Scans):** Clean models dropped to `0/24` pages on shadowed/blurry/JPEG-compressed scans. Fine-tuning U-Net (`0/24 → 24/24` pages) and CRNN (`65.72% → 7.30%` CER) recovered end-to-end approximate field accuracy to `87.2%` with zero regression on clean pages (`98.6%` approx).
- **CPU Inference Speedup:** Exporting U-Net and CRNN to ONNX Runtime achieved `13.8 ms` (U-Net) and `60.0 ms` (CRNN, 20 lines) on CPU (`max diff ≤ 1.1e-05`).

## Quick Start

```powershell
# 1. Activate environment and install dependencies
.venv\Scripts\activate
pip install -r requirements.txt

# 2. Run the FastAPI server
uvicorn src.api:app --host 127.0.0.1 --port 8000
# Open http://127.0.0.1:8000/docs to test POST /analyze
```

### Docker

```powershell
docker build -t document-reader .
docker run -p 8000:8000 document-reader
```

## Limitations & Next Steps

- Models were trained on single-column synthetic resumes (`480×640`) and scan-degraded variants; arbitrary multi-column real-world PDFs/camera photos require fine-tuning on real datasets (FUNSD, IAM, DocLayNet).