import numpy as np
from src.data import load_binary_dataset, load_shifted
from src.nn_scratch import train, predict

(X_train, Y_train), (X_dev, Y_dev), _, mean = load_binary_dataset()  # test set stays locked
X_shift, Y_shift = load_shifted("data/shifted", mean)

layer_dims = [X_train.shape[0], 16, 8, 1]
parameters, _ = train(X_train, Y_train, layer_dims,
                      learning_rate=0.1, num_iterations=1000, print_every=500)

for name, X, Y in [("train", X_train, Y_train),
                   ("dev (same style)", X_dev, Y_dev),
                   ("shifted (new style)", X_shift, Y_shift)]:
    accuracy = np.mean(predict(X, parameters) == Y) * 100
    print(f"{name}: {accuracy:.1f}%")