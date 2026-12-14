import sys

from src.line_data import load_folder
from src.crnn import build_crnn
from src.train_crnn import evaluate

# usage: python -m src.eval_folder DATA_FOLDER [WEIGHTS_FILE]
folder = sys.argv[1]
weights = sys.argv[2] if len(sys.argv) > 2 else "models/crnn_lines.weights.h5"

X, y, n = load_folder(folder)
model = build_crnn(width=X.shape[2])
model.load_weights(weights)

cer, exact, pred, truth = evaluate(model, X, y, n)
print(f"{folder} | {weights}")
print(f"CER {cer:.2f}% | exact match {exact:.1f}% ({len(X)} lines)")