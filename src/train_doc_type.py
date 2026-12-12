import numpy as np
from src.data import load_binary_dataset
from src.nn_scratch import train, predict

(X_train, Y_train), (X_dev, Y_dev), (X_test, Y_test), mean = load_binary_dataset()
print("Shapes:", X_train.shape, X_dev.shape, X_test.shape)

layer_dims = [X_train.shape[0], 16, 8, 1]
parameters, costs = train(X_train, Y_train, layer_dims,
                          learning_rate=0.1, num_iterations=1000, print_every=100)

# The test set stays untouched until the very end.
for name, X, Y in [("train", X_train, Y_train), ("dev", X_dev, Y_dev)]:
    accuracy = np.mean(predict(X, parameters) == Y) * 100
    print(f"{name} accuracy: {accuracy:.1f}%")