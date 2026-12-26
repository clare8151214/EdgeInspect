"""Normal-only cutoffs for the local bank, with an optional per-image nuisance scale."""

import math

import numpy as np
from scipy.stats import t

ALPHA = 0.05
EPS = 1e-12
RULES = ("legacy8", "legacy64", "log8", "conformal64", "adaptive8", "adaptive64")


def sample_size(rule):
    if rule not in RULES:
        raise ValueError(rule)
    return 8 if rule.endswith("8") else 64


def scale(residual, active):
    """Use the bulk of active patches. A high peak alone should not raise its cutoff."""
    if (
        active.dtype != np.bool_
        or active.shape != (16, 16)
        or residual.shape[-2:] != active.shape
        or not active.any()
    ):
        raise ValueError("Expected a nonempty active patch grid")
    values = residual[..., active].astype(np.float64)
    if not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError("Invalid patch residual")
    return np.sqrt(np.maximum(EPS, np.quantile(values, 0.9, axis=-1)))


def predictive_limit(scores):
    """One-sided predictive t limit under an approximate log-normal model."""
    x = np.log(np.maximum(scores, EPS))
    n = x.shape[-1]
    if n < 2:
        raise ValueError("At least two normals required")
    return np.exp(
        x.mean(axis=-1) + t.ppf(1 - ALPHA, n - 1) * math.sqrt(1 + 1 / n) * x.std(axis=-1, ddof=1)
    )


def conformal_limit(scores):
    """Order statistic with finite-sample correction. Scores must be exchangeable."""
    n = scores.shape[-1]
    rank = math.ceil((n + 1) * (1 - ALPHA))
    if rank > n:
        raise ValueError("A finite 5% conformal limit requires at least 19 calibration images")
    return np.partition(scores, rank - 1, axis=-1)[..., rank - 1]


def fit_limit(rule, scores, scales):
    """Only the declared 8 or 64 calibration scores may enter the estimator."""
    n = sample_size(rule)
    y = np.asarray(scores, dtype=np.float64)
    x = np.asarray(scales, dtype=np.float64)
    if (
        y.ndim == 0
        or y.shape != x.shape
        or y.shape[-1] != n
        or not np.isfinite(y).all()
        or not np.isfinite(x).all()
        or (y < 0).any()
        or (x <= 0).any()
    ):
        raise ValueError(f"Expected {n} finite normal scores and positive scales")
    if rule.startswith("legacy"):
        return np.quantile(y, 1 - ALPHA, axis=-1, method="higher")
    if rule == "log8":
        return predictive_limit(y)
    if rule == "conformal64":
        return conformal_limit(y)
    ratio = y / x
    return predictive_limit(ratio) if n == 8 else conformal_limit(ratio)


def limits(scores, scales):
    if len(scores) not in (8, 64) or len(scales) != len(scores):
        raise ValueError("Provide 8 or 64 calibration normals")
    result = {}
    for rule in RULES:
        n = sample_size(rule)
        if n <= len(scores):
            result[rule] = float(fit_limit(rule, scores[:n], scales[:n]))
    return result


def raw_cutoff(rule, limit, scales):
    if rule not in RULES:
        raise ValueError(rule)
    return limit * scales if rule.startswith("adaptive") else limit


def triage(scores, cutoff, legacy):
    """Both flag → anomaly, disagree → manual review, otherwise both below."""
    chosen, prior = np.greater(scores, cutoff), np.greater(scores, legacy)
    return chosen & prior, chosen != prior
