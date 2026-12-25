"""Surrogates mapping cell inputs to the discharge curve and capacity (last column of y)."""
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


def _matern52(a, b, length):
    d2 = (a ** 2).sum(1)[:, None] + (b ** 2).sum(1)[None, :] - 2 * a @ b.T
    r = np.sqrt(5 * np.maximum(d2, 0)) / length
    return (1 + r + r ** 2 / 3) * np.exp(-r)


class KernelRidge:
    """Matern-5/2 kernel ridge (the mean of a Gaussian process).

    Length scale and ridge are chosen on the last fifth of the training rows, then the model is
    refitted on all of them.
    """

    def __init__(self, lengths=(1.0, 2.0, 4.0, 8.0), penalties=(1e-10, 1e-8, 1e-6, 1e-4)):
        self.lengths, self.penalties = lengths, penalties

    def _solve(self, a, b, length, penalty):
        k = _matern52(a, a, length)
        k[np.diag_indices_from(k)] += penalty
        return np.linalg.solve(k, b)

    def fit(self, x, y):
        self.xs, self.ys = Scaler().fit(x), Scaler().fit(y)
        a, b = self.xs(x), self.ys(y)
        cut = int(0.8 * len(a))
        errors = {}
        for length in self.lengths:
            cross = _matern52(a[cut:], a[:cut], length)
            for penalty in self.penalties:
                weights = self._solve(a[:cut], b[:cut], length, penalty)
                errors[length, penalty] = np.mean((cross @ weights - b[cut:]) ** 2)
        self.length, self.penalty = min(errors, key=errors.get)
        self.a, self.weights = a, self._solve(a, b, self.length, self.penalty)
        return self

    def predict(self, x):
        return self.ys.inverse(_matern52(self.xs(x), self.a, self.length) @ self.weights)


class Parallel(nn.Module):
    """``members`` independent linear layers evaluated in one batched matrix product."""

    def __init__(self, members, inputs, outputs):
        super().__init__()
        bound = inputs ** -0.5
        self.weight = nn.Parameter(torch.empty(members, inputs, outputs).uniform_(-bound, bound))
        self.bias = nn.Parameter(torch.empty(members, 1, outputs).uniform_(-bound, bound))

    def forward(self, a):
        return a @ self.weight + self.bias


def _mlp(members, inputs, outputs, width):
    return nn.Sequential(Parallel(members, inputs, width), nn.SiLU(),
                         Parallel(members, width, width), nn.SiLU(),
                         Parallel(members, width, width), nn.SiLU(),
                         Parallel(members, width, outputs))


class MLP(nn.Module):
    def __init__(self, members, inputs, outputs, width):
        super().__init__()
        self.net = _mlp(members, inputs, outputs, width)

    def forward(self, a):
        return self.net(a)


class DeepONet(nn.Module):
    """Operator-learning baseline (Lu et al., 2021).

    The branch net reads the cell inputs, the trunk net reads the position along the discharge,
    and each voltage is their inner product. Capacity has its own output of the branch net.
    """

    def __init__(self, members, inputs, outputs, width, basis=32):
        super().__init__()
        self.branch = _mlp(members, inputs, basis + 1, width)
        self.trunk = _mlp(members, 1, basis, 64)
        self.bias = nn.Parameter(torch.zeros(members, 1, outputs - 1))
        positions = torch.linspace(-1, 1, outputs - 1)[:, None]
        self.register_buffer("positions", positions.expand(members, -1, -1))

    def forward(self, a):
        coefficients = self.branch(a)
        basis = self.trunk(self.positions)
        voltage = coefficients[..., :-1] @ basis.transpose(1, 2) + self.bias
        return torch.cat([voltage, coefficients[..., -1:]], dim=-1)


class Ensemble:
    """Deep ensemble (Lakshminarayanan et al., 2017) of MLPs or DeepONets, trained together.

    ``features`` optionally maps raw inputs to the network inputs, for physics-informed variants.
    """

    def __init__(self, members=5, epochs=1500, width=128, net=MLP, features=None, seed=0):
        self.members, self.epochs, self.width = members, epochs, width
        self.net_class, self.features, self.seed = net, features or (lambda x: x), seed

    def _inputs(self, x):
        return torch.tensor(self.xs(self.features(x)), dtype=torch.float32)

    def fit(self, x, y):
        self.xs, self.ys = Scaler().fit(self.features(x)), Scaler().fit(y)
        a = self._inputs(x)
        b = torch.tensor(self.ys(y), dtype=torch.float32)
        torch.manual_seed(self.seed)
        self.net = self.net_class(self.members, a.shape[1], b.shape[1], self.width)
        opt = torch.optim.Adam(self.net.parameters(), lr=3e-3)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, self.epochs)
        for _ in range(self.epochs):
            order = torch.stack([torch.randperm(len(a)) for _ in range(self.members)])
            for batch in order.split(128, dim=1):
                opt.zero_grad()
                # Mean over points, summed over members: each member sees its own loss gradient.
                loss = ((self.net(a[batch]) - b[batch]) ** 2).mean(dim=(1, 2)).sum()
                loss.backward()
                opt.step()
            schedule.step()
        self.net.eval()
        return self

    def predict(self, x):
        """Mean and member-to-member spread, both in the original units."""
        a = self._inputs(x)
        with torch.no_grad():
            out = self.net(a.expand(self.members, *a.shape)).numpy()
        return self.ys.inverse(out.mean(0)), out.std(0) * self.ys.std
