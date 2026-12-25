"""Scores that rank cells by how likely the surrogate is to fail on them, and their metrics."""
import numpy as np

from .models import Scaler


def auroc(score, positive):
    """Probability that a positive cell scores above a negative one (ties count half)."""
    values, inverse, counts = np.unique(score, return_inverse=True, return_counts=True)
    ranks = (np.cumsum(counts) - (counts - 1) / 2.0)[inverse]
    n = int(positive.sum())
    m = len(positive) - n
    if n == 0 or m == 0:
        return float("nan")
    return float((ranks[positive].sum() - n * (n + 1) / 2) / (n * m))


def rates(flag, positive):
    """Recall, false-alarm rate and precision of a yes/no detector."""
    return {"recall": float(flag[positive].mean()) if positive.any() else float("nan"),
            "false_alarm_rate": float(flag[~positive].mean()) if (~positive).any() else float("nan"),
            "precision": float(positive[flag].mean()) if flag.any() else float("nan"),
            "flagged_fraction": float(flag.mean())}


def knn_distance(x_train, x, k=5):
    s = Scaler().fit(x_train)
    a, b = s(x_train), s(x)
    d = ((b[:, None, :] - a[None, :, :]) ** 2).sum(-1)
    return np.sqrt(np.partition(d, k - 1, axis=1)[:, :k]).mean(1)


def mahalanobis(x_train, x):
    precision = np.linalg.inv(np.cov(x_train, rowvar=False))
    d = x - x_train.mean(0)
    return np.sqrt(np.einsum("ij,jk,ik->i", d, precision, d))


def logistic(x_train, positive, x, penalty=1e-2, steps=50):
    """L2-regularised logistic regression on quadratic features, fitted by Newton's method.

    Returns None if the training labels hold a single class: there is nothing to learn from.
    """
    if positive.all() or not positive.any():
        return None
    s = Scaler().fit(x_train)

    def features(raw):
        z = s(raw)
        pairs = [z[:, i] * z[:, j] for i in range(z.shape[1]) for j in range(i, z.shape[1])]
        return np.column_stack([np.ones(len(z)), z, *pairs])

    f, y = features(x_train), positive.astype(float)
    w = np.zeros(f.shape[1])
    for _ in range(steps):
        p = 1 / (1 + np.exp(-np.clip(f @ w, -30, 30)))
        gradient = f.T @ (p - y) + penalty * w
        hessian = f.T @ (f * (p * (1 - p))[:, None]) + penalty * np.eye(len(w))
        w -= np.linalg.solve(hessian, gradient)
    return features(x) @ w
