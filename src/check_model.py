import numpy as np
from src.line_data import load_lines
from src.crnn import build_crnn, ctc_loss

(X_train, y_train, n_train), _, _ = load_lines()
model = build_crnn()
model.summary()

logits = model(X_train[:8], training=False)
print("logits shape:", logits.shape)

loss = ctc_loss(y_train[:8], logits, n_train[:8])
print("loss per example:", np.round(loss.numpy(), 1))
print("mean loss:", float(np.mean(loss.numpy())))