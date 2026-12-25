"""Conformal bands around whole discharge curves.

The nonconformity score of a cell is its largest standardised error over the curve, so a band
"covers" a cell only if the true curve is inside it everywhere.
"""
import numpy as np


def scores(truth, mean, spread):
    return np.max(np.abs(truth - mean) / (spread + 1e-9), axis=1)


def quantile(calibration_scores, coverage=0.9):
    """Split-conformal quantile. Infinite when there are too few calibration cells."""
    n = len(calibration_scores)
    k = int(np.ceil((n + 1) * coverage))
    return float("inf") if k > n else float(np.sort(calibration_scores)[k - 1])


def covered(truth, mean, spread, factor):
    return float(np.mean(scores(truth, mean, spread) <= factor))


def weighted_quantile(calibration_scores, calibration_weights, test_weights, coverage=0.9):
    """Weighted split conformal for covariate shift (Tibshirani et al., 2019).

    Weights are the density ratio test/calibration. Returns one quantile per test cell; it is
    infinite when that cell's own weight holds more than 1 - coverage of the mass, which is
    always the case for a test cell outside the calibration support (ratio = inf).
    """
    order = np.argsort(calibration_scores)
    s = np.append(calibration_scores[order], np.inf)
    cumulative = np.cumsum(calibration_weights[order])
    total = cumulative[-1]
    out = np.full(len(test_weights), np.inf)
    finite = np.isfinite(test_weights)
    need = coverage * (total + test_weights[finite])
    out[finite] = s[np.searchsorted(cumulative, need - 1e-12)]
    return out
