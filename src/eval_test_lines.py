from src.line_data import load_lines
from src.crnn import build_crnn
from src.train_crnn import evaluate

_, _, (X_test, y_test, n_test) = load_lines()
model = build_crnn()
model.load_weights("models/crnn_lines.weights.h5")

cer, exact, _, _ = evaluate(model, X_test, y_test, n_test)
print(f"TEST  CER {cer:.2f}% | exact match {exact:.1f}% ({len(X_test)} lines)")