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