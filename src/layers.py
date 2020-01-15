"""Neural network layers from scratch using NumPy."""

import numpy as np


class Linear:
    def __init__(self, in_features, out_features):
        self.weights = np.random.randn(in_features, out_features) * np.sqrt(2.0 / in_features)
        self.bias = np.zeros(out_features)
        self.grad_w = None
        self.grad_b = None
        self._input = None

    def forward(self, x):
        self._input = x
        return x @ self.weights + self.bias

    def backward(self, grad_output):
        self.grad_w = self._input.T @ grad_output
        self.grad_b = grad_output.sum(axis=0)
        return grad_output @ self.weights.T


class ReLU:
    def __init__(self):
        self._mask = None

    def forward(self, x):
        self._mask = (x > 0).astype(float)
        return x * self._mask

    def backward(self, grad_output):
        return grad_output * self._mask


class Sigmoid:
    def __init__(self):
        self._output = None

    def forward(self, x):
        self._output = 1.0 / (1.0 + np.exp(-np.clip(x, -500, 500)))
        return self._output

    def backward(self, grad_output):
        return grad_output * self._output * (1 - self._output)


class SoftmaxCrossEntropy:
    def forward(self, logits, labels):
        exp_logits = np.exp(logits - logits.max(axis=1, keepdims=True))
        self.probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        self.labels = labels
        loss = -np.log(self.probs[range(len(labels)), labels] + 1e-10)
        return loss.mean()

    def backward(self):
        grad = self.probs.copy()
        grad[range(len(self.labels)), self.labels] -= 1
        return grad / len(self.labels)
