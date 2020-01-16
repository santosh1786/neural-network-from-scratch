"""Neural network assembly and training."""

import numpy as np
from src.layers import Linear, ReLU, SoftmaxCrossEntropy


class NeuralNetwork:
    def __init__(self, layer_sizes):
        self.layers = []
        for i in range(len(layer_sizes) - 1):
            self.layers.append(Linear(layer_sizes[i], layer_sizes[i + 1]))
            if i < len(layer_sizes) - 2:
                self.layers.append(ReLU())
        self.loss_fn = SoftmaxCrossEntropy()

    def forward(self, x):
        for layer in self.layers:
            x = layer.forward(x)
        return x

    def backward(self):
        grad = self.loss_fn.backward()
        for layer in reversed(self.layers):
            grad = layer.backward(grad)

    def update(self, lr=0.01):
        for layer in self.layers:
            if isinstance(layer, Linear):
                layer.weights -= lr * layer.grad_w
                layer.bias -= lr * layer.grad_b

    def train_step(self, x, y, lr=0.01):
        logits = self.forward(x)
        loss = self.loss_fn.forward(logits, y)
        self.backward()
        self.update(lr)
        return loss

    def predict(self, x):
        logits = self.forward(x)
        return np.argmax(logits, axis=1)
