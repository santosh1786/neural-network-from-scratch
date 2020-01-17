"""Train neural network from scratch on synthetic data."""

import numpy as np
from src.network import NeuralNetwork


def generate_spiral_data(n_points=300, n_classes=3):
    X = np.zeros((n_points * n_classes, 2))
    y = np.zeros(n_points * n_classes, dtype=int)
    for i in range(n_classes):
        ix = range(n_points * i, n_points * (i + 1))
        r = np.linspace(0.0, 1, n_points)
        t = np.linspace(i * 4, (i + 1) * 4, n_points) + np.random.randn(n_points) * 0.2
        X[ix] = np.c_[r * np.sin(t), r * np.cos(t)]
        y[ix] = i
    return X, y


def main():
    X, y = generate_spiral_data(200, 3)
    nn = NeuralNetwork([2, 64, 32, 3])

    for epoch in range(1, 501):
        loss = nn.train_step(X, y, lr=0.1)
        if epoch % 50 == 0:
            preds = nn.predict(X)
            acc = (preds == y).mean()
            print(f"Epoch {epoch:4d} | Loss: {loss:.4f} | Accuracy: {acc:.4f}")

    print(f"\nFinal accuracy: {(nn.predict(X) == y).mean():.4f}")


if __name__ == "__main__":
    main()
