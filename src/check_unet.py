import numpy as np

from src.unet import build_unet, bce_dice_loss

d = np.load("data/pages/pages_small.npz")
X = d["X"][:4].astype(np.float32)[..., np.newaxis] / 255.0
Y = d["Y"][:4].astype(np.float32)[..., np.newaxis]

model = build_unet()
model.summary()
pred = model(X, training=False)
print("output shape:", pred.shape)
print("untrained loss:", float(bce_dice_loss(Y, pred)))