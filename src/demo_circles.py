import numpy as np
from sklearn.datasets import make_circles
from src.nn_scratch import train, predict

X, y = make_circles(n_samples=400, noise=0.1, factor=0.4, random_state=1)
X = X.T                # shape (2, 400)
Y = y.reshape(1, -1)   # shape (1, 400)

parameters, costs = train(X, Y, [2, 8, 4, 1], learning_rate=0.5, num_iterations=3000)
accuracy = np.mean(predict(X, parameters) == Y) * 100
print(f"Training accuracy: {accuracy:.1f}%")