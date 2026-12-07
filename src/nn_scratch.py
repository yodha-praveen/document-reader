import numpy as np


def sigmoid(z):
    """Squashes any number into the range 0 to 1."""
    return 1 / (1 + np.exp(-z))


def relu(z):
    """Keeps positive numbers, turns negatives into 0."""
    return np.maximum(0, z)


def initialize_parameters(layer_dims, seed=1):
    """
    layer_dims: list of layer sizes, e.g. [4, 3, 1]
    means 4 inputs, 3 hidden neurons, 1 output.
    Returns a dictionary with W1, b1, W2, b2, ...
    """
    np.random.seed(seed)
    parameters = {}
    for l in range(1, len(layer_dims)):
        parameters[f"W{l}"] = np.random.randn(layer_dims[l], layer_dims[l - 1]) * np.sqrt(2 / layer_dims[l - 1])
        parameters[f"b{l}"] = np.zeros((layer_dims[l], 1))
    return parameters

def linear_activation_forward(A_prev, W, b, activation):
    """One layer: linear step, then activation. Saves a cache for later."""
    Z = np.dot(W, A_prev) + b
    A = relu(Z) if activation == "relu" else sigmoid(Z)
    cache = (A_prev, W, b, Z)
    return A, cache


def forward_propagation(X, parameters):
    """
    X: input data, shape (number of features, number of examples)
    Runs ReLU through all hidden layers, then sigmoid on the last one.
    Returns the predictions AL and the list of caches.
    """
    caches = []
    A = X
    L = len(parameters) // 2  # each layer has a W and a b

    for l in range(1, L):
        A, cache = linear_activation_forward(A, parameters[f"W{l}"], parameters[f"b{l}"], "relu")
        caches.append(cache)

    AL, cache = linear_activation_forward(A, parameters[f"W{L}"], parameters[f"b{L}"], "sigmoid")
    caches.append(cache)
    return AL, caches

def compute_cost(AL, Y):
    """
    Binary cross-entropy cost.
    AL: predictions, shape (1, m). Y: true labels (0 or 1), shape (1, m).
    """
    m = Y.shape[1]
    AL = np.clip(AL, 1e-12, 1 - 1e-12)  # avoid log(0)
    cost = -np.sum(Y * np.log(AL) + (1 - Y) * np.log(1 - AL)) / m
    return float(cost)

def relu_backward(dA, Z):
    dZ = np.array(dA, copy=True)
    dZ[Z <= 0] = 0
    return dZ


def sigmoid_backward(dA, Z):
    s = sigmoid(Z)
    return dA * s * (1 - s)


def linear_activation_backward(dA, cache, activation):
    """Backward step for one layer. Returns gradients for this layer and dA_prev."""
    A_prev, W, b, Z = cache
    m = A_prev.shape[1]
    dZ = relu_backward(dA, Z) if activation == "relu" else sigmoid_backward(dA, Z)
    dW = np.dot(dZ, A_prev.T) / m
    db = np.sum(dZ, axis=1, keepdims=True) / m
    dA_prev = np.dot(W.T, dZ)
    return dA_prev, dW, db


def backward_propagation(AL, Y, caches):
    """Walks backwards through all layers. Returns a dictionary of gradients."""
    grads = {}
    L = len(caches)
    AL = np.clip(AL, 1e-12, 1 - 1e-12)
    dAL = -(np.divide(Y, AL) - np.divide(1 - Y, 1 - AL))

    dA_prev, dW, db = linear_activation_backward(dAL, caches[L - 1], "sigmoid")
    grads[f"dW{L}"] = dW
    grads[f"db{L}"] = db

    for l in reversed(range(L - 1)):
        dA_prev, dW, db = linear_activation_backward(dA_prev, caches[l], "relu")
        grads[f"dW{l + 1}"] = dW
        grads[f"db{l + 1}"] = db
    return grads

def gradient_check(parameters, X, Y, epsilon=1e-7):
    """
    Compares backprop gradients with numerically estimated gradients.
    Returns one number: the relative difference (smaller is better).
    """
    AL, caches = forward_propagation(X, parameters)
    grads = backward_propagation(AL, Y, caches)
    L = len(parameters) // 2

    analytic = []
    numeric = []
    for l in range(1, L + 1):
        for name in (f"W{l}", f"b{l}"):
            param = parameters[name]
            grad = grads["d" + name]
            for idx in np.ndindex(param.shape):
                original = param[idx]

                param[idx] = original + epsilon
                cost_plus = compute_cost(forward_propagation(X, parameters)[0], Y)

                param[idx] = original - epsilon
                cost_minus = compute_cost(forward_propagation(X, parameters)[0], Y)

                param[idx] = original  # put the value back
                numeric.append((cost_plus - cost_minus) / (2 * epsilon))
                analytic.append(grad[idx])

    analytic = np.array(analytic)
    numeric = np.array(numeric)
    return np.linalg.norm(analytic - numeric) / (np.linalg.norm(analytic) + np.linalg.norm(numeric))

def update_parameters(parameters, grads, learning_rate):
    """One gradient descent step."""
    L = len(parameters) // 2
    for l in range(1, L + 1):
        parameters[f"W{l}"] -= learning_rate * grads[f"dW{l}"]
        parameters[f"b{l}"] -= learning_rate * grads[f"db{l}"]
    return parameters


def predict(X, parameters):
    """Returns 1 where the network is more than 50% sure, otherwise 0."""
    AL, _ = forward_propagation(X, parameters)
    return (AL > 0.5).astype(int)


def train(X, Y, layer_dims, learning_rate=0.1, num_iterations=3000, print_every=500, seed=1):
    """Full training loop. Returns the trained parameters and the recorded costs."""
    parameters = initialize_parameters(layer_dims, seed)
    costs = []
    for i in range(num_iterations + 1):
        AL, caches = forward_propagation(X, parameters)
        cost = compute_cost(AL, Y)
        grads = backward_propagation(AL, Y, caches)
        parameters = update_parameters(parameters, grads, learning_rate)
        if i % print_every == 0:
            print(f"Iteration {i}: cost {cost:.4f}")
            costs.append(cost)
    return parameters, costs