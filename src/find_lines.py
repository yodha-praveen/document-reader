import sys
import cv2
import numpy as np

from src.train_unet import load_pages, WEIGHTS
from src.unet import build_unet


def find_lines(mask, min_area=20):
    """Connected white regions of a 0/1 mask -> boxes (x, y, w, h), top to bottom."""
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    boxes = [tuple(int(v) for v in stats[i][:4]) for i in range(1, n) if stats[i][4] >= min_area]
    return sorted(boxes, key=lambda b: (b[1], b[0]))


def box_iou(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    iy = max(0, min(ay + ah, by + bh) - max(ay, by))
    inter = ix * iy
    return inter / (aw * ah + bw * bh - inter)


if __name__ == "__main__":
    # usage: python -m src.find_lines [NPZ_FILE [WEIGHTS_FILE [FIRST_HELD_OUT_PAGE]]]
    path = sys.argv[1] if len(sys.argv) > 1 else "data/pages/pages_small.npz"
    weights = sys.argv[2] if len(sys.argv) > 2 else WEIGHTS
    demo_from = int(sys.argv[3]) if len(sys.argv) > 3 else 888
    X, Y, _, dev_i, _ = load_pages(path, demo_from)  # the test pages stay locked
    model = build_unet()
    model.load_weights(weights)
    pred = model.predict(X[dev_i], batch_size=16, verbose=0)[..., 0] > 0.5
    true = Y[dev_i][..., 0] > 0.5

    n_true = n_pred = n_match = exact_pages = 0
    for p, t in zip(pred, true):
        pred_boxes, true_boxes = find_lines(p), find_lines(t)
        used = set()
        for b in true_boxes:
            best, best_j = 0.0, None
            for j, c in enumerate(pred_boxes):
                if j in used:
                    continue
                v = box_iou(b, c)
                if v > best:
                    best, best_j = v, j
            if best > 0.5:
                used.add(best_j)
        n_true += len(true_boxes)
        n_pred += len(pred_boxes)
        n_match += len(used)
        exact_pages += len(pred_boxes) == len(true_boxes)

    print(f"dev pages: {len(dev_i)}")
    print(f"true lines: {n_true} | predicted boxes: {n_pred} | matched: {n_match}")
    print(f"recall {n_match / n_true:.3f} | precision {n_match / n_pred:.3f}")
    print(f"pages with the exact right number of boxes: {exact_pages} of {len(dev_i)}")