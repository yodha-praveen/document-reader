# OCR experiments (synthetic text lines, CRNN + CTC)

Scores are character error rate (CER, lower is better) and exact-match line accuracy.
Held-out fonts: Segoe UI, Comic Sans, Consolas (500 lines), never used in any training set.

| Model | Fonts trained on | Held-out CER | Held-out exact |
|---|---|---|---|
| 80 time steps, plain | 4 | 4.99% | 74.8% |
| 80 time steps, plain | 8 | **3.32%** | **82.4%** |
| 80 time steps, plain + stylize augmentation | 8 | 4.42% | 78.8% |

Per-font CER on 300 lines each:

| Font | 4 fonts | 8 fonts | 8 fonts + stylize |
|---|---|---|---|
| Segoe UI (held out) | 1.18% | 0.27% | 0.11% |
| Comic Sans (held out) | 10.71% | 5.03% | 7.39% |
| Consolas (held out) | 4.34% | 3.53% | 4.28% |
| Calibri | 5.25% (unseen) | 0.75% | 0.54% |
| Arial (control) | 0.59% | 0.32% | 0.11% |

## What I learned

- Error analysis on the first model showed most errors were deleted letters (narrow and doubled letters). Doubling the CTC time steps from 40 to 80 cut dev CER from 1.8% to 0.3%.
- Cosine learning-rate decay made training stable (dev CER no longer jumped between epochs).
- On fonts seen in training, CER was 0.19% (test set). On unseen fonts it was 3-5%: a clear data mismatch.
- Training on more fonts helped (4.99% to 3.32% held-out). Calibri fell from 5.25% to 0.75% once it was in the training set.
- Slant / stroke-weight / width augmentation did not help (3.32% to 4.42%). It improved fonts similar to the training set and hurt Comic Sans and Consolas. Cause not verified. Single runs; seed-to-seed variance was not measured.
- Caveat: everything here is synthetic printed text. Real handwriting is untested.


## OCR v2/v3: 74-character alphabet (capitals, digits, punctuation)

Trained on realistic random text (names, emails, phone numbers, dates, bullets, lists) in 8 fonts, 320-pixel-wide lines of up to 24 characters.

| Model | Dev CER | Dev exact | Held-out fonts CER | Held-out exact |
|---|---|---|---|---|
| v2 (30 epochs from scratch, about 3 hours) | 0.9% | 90.4% | 3.35% | 74.8% |
| v3 (v2 + 3 epochs fine-tune on parenthesis-rich text) | ~0.4% | 96.0% | 3.18% | 76.5% |

Dev numbers use the same 1,200 lines (data/lines_v2). Held-out fonts are Segoe UI, Comic Sans and Consolas (600 lines), never used in training.

- v2 never output ")": 77 of its 117 dev character errors. Probes showed ")" dropped in every position and font, while "(" was fine. The training labels were correct (507 "(" and 507 ")"), and overfitting 32 parenthesis lines fixed it in 20 steps, so the character was learnable. Why the original 30-epoch run never learned it was not isolated.
- Fine-tuning on text with about 40% parenthesis lines (including mid-line) fixed it within 2 epochs; ")" errors went from 77 to 0 on dev.
- Remaining dev errors are mostly inherent ambiguity in random strings: I vs l, and letters whose capital and lowercase forms differ only in size (w/W, c/C, s/S, z/Z).
- Held-out fonts barely improved (3.35% to 3.18%, within noise). The largest errors there are a read as q (37) and t read as H or + (24): glyph shapes in fonts not seen in training. More font variety is the lever that worked before (4 to 8 fonts).


## OCR on whole pages (U-Net lines, then CRNN)

End-to-end test on 24 held-out synthetic resume pages (444 lines, 10,059 characters), never used in any training.

| Stage | CER | Lines perfect |
|---|---|---|
| OCR v3 on page crops | 3.11% | 68.7% |
| OCR v4 (fine-tuned on tilted page-style crops) | 1.98% | 74.1% |

Same strings drawn as OCR-style lines: 1.0%. So the OCR itself was fine and the page crops were the problem.

What I ruled out, in order, with one experiment each:
- Imprecise boxes (true boxes gave 3.73%, worse), a flat vs noisy canvas (3.12%, no change), small text (the generator never shrank any text), font novelty (all fonts had been trained on), neighbouring lines (a line alone on a page scored 3.67%).
- Tilt was the cause. One line alone on a page at a fixed tilt, v3: -2 deg 15.04%, -1 deg 3.63%, 0 deg 0.80%, +1 deg 2.77%, +2 deg 14.32%.
- A deskew step (estimate the angle, rotate page and mask) made things worse (6.32%), probably because the page had already been resampled once by the generator.
- Fix: fine-tune on crops produced by the same page pipeline (tilt up to 2.5 degrees, crop and shrink step included). Tilt scan with v4: -2 deg 5.13%, -1 deg 2.12%, 0 deg 0.66%, +1 deg 1.78%, +2 deg 4.63%.

Known remaining weaknesses: the large name line at the top (26-30 px), and some mixed-case headings. Everything here is synthetic.


OCR v5 (v4 + 6 epochs on 6,000 more page-style crops, 12% of them name-sized lines): CER 1.68%, 77.0% of lines perfect on the same 24 pages. Name-sized lines fell from 8.39% to 0.73%; normal lines 1.80% to 1.71%. Tilt scan: -2 deg 4.74%, -1 deg 1.70%, 0 deg 0.67%, +1 deg 1.42%, +2 deg 4.25%. Remaining weakness: narrow letters in small text.