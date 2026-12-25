"""Surrogates mapping cell inputs to the discharge curve and capacity."""
import numpy as np
import torch
from torch import nn


class Scaler:
    def fit(self, a):
        self.mean, self.std = a.mean(0), a.std(0) + 1e-9
        return self

    def __call__(self, a):
        return (a - self.mean) / self.std

    def inverse(self, a):
        return a * self.std + self.mean


def nearest_neighbour(x_train, y_train, x):
    s = Scaler().fit(x_train)
    a, b = s(x_train), s(x)
    return y_train[((b[:, None, :] - a[None, :, :]) ** 2).sum(-1).argmin(1)]


def quadratic_ridge(x_train, y_train, x, penalty=1e-6):
    s = Scaler().fit(x_train)

    def features(raw):
        z = s(raw)
        pairs = [z[:, i] * z[:, j] for i in range(z.shape[1]) for j in range(i, z.shape[1])]
        return np.column_stack([np.ones(len(z)), z, *pairs])

    f = features(x_train)
    weights = np.linalg.solve(f.T @ f + penalty * np.eye(f.shape[1]), f.T @ y_train)
    return features(x) @ weights


class Ensemble:
    def __init__(self, members=5, epochs=1500, width=128):
        self.members, self.epochs, self.width = members, epochs, width

    def fit(self, x, y):
        self.xs, self.ys = Scaler().fit(x), Scaler().fit(y)
        a = torch.tensor(self.xs(x), dtype=torch.float32)
        b = torch.tensor(self.ys(y), dtype=torch.float32)
        self.nets = []
        for seed in range(self.members):
            torch.manual_seed(seed)
            net = nn.Sequential(nn.Linear(a.shape[1], self.width), nn.SiLU(),
                                nn.Linear(self.width, self.width), nn.SiLU(),
                                nn.Linear(self.width, self.width), nn.SiLU(),
                                nn.Linear(self.width, b.shape[1]))
            opt = torch.optim.Adam(net.parameters(), lr=3e-3)
            schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, self.epochs)
            for _ in range(self.epochs):
                for batch in torch.randperm(len(a)).split(128):
                    opt.zero_grad()
                    nn.functional.mse_loss(net(a[batch]), b[batch]).backward()
                    opt.step()
                schedule.step()
            self.nets.append(net.eval())
        return self

    def predict(self, x):
        """Mean and member-to-member spread, both in the original units."""
        a = torch.tensor(self.xs(x), dtype=torch.float32)
        with torch.no_grad():
            out = np.stack([net(a).numpy() for net in self.nets])
        return self.ys.inverse(out.mean(0)), out.std(0) * self.ys.std


def conformal_scale(truth, mean, spread, coverage=0.9):
    """Split conformal factor so that whole curves fall inside mean +/- factor * spread."""
    scores = np.max(np.abs(truth - mean) / (spread + 1e-9), axis=1)
    k = min(len(scores) - 1, int(np.ceil((len(scores) + 1) * coverage)) - 1)
    return float(np.sort(scores)[k])


def covered(truth, mean, spread, factor):
    return float(np.mean(np.all(np.abs(truth - mean) <= factor * (spread + 1e-9), axis=1)))
