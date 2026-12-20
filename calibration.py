"""Normal-only threshold selection and a fixed-test sensitivity experiment."""
from fractions import Fraction

import numpy as np


def cutoff(scores, method="percentile", alpha=.05):
    """Flag strictly above this score. Reject unattainable finite cutoffs."""
    values = np.asarray(scores, dtype=float)
    if values.ndim != 1 or not values.size or not np.isfinite(values).all():
        raise ValueError("Provide a finite, nonempty vector of normal scores")
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between zero and one")
    if method == "percentile":
        return float(np.quantile(values, 1 - alpha))
    if method != "conformal":
        raise ValueError("Choose percentile or conformal")
    # Exact arithmetic at boundaries such as 1/20. Tied scores stay accepted.
    tail = int((len(values) + 1) * Fraction(str(alpha)))
    if tail == 0:
        raise ValueError("Too few calibration images for this false alarm target")
    return float(np.sort(values)[-tail])


def operating_point(scores, labels, threshold):
    scores, labels = np.asarray(scores), np.asarray(labels)
    if scores.ndim != 1 or labels.shape != scores.shape or not np.isfinite(scores).all():
        raise ValueError("Supply one finite score per label")
    good = labels == "good"
    if not good.any() or good.all():
        raise ValueError("Need both good and defective test images")
    flags = scores > threshold
    breakdown = {}
    for label in sorted(set(labels) - {"good"}):
        mask = labels == label
        breakdown[str(label)] = dict(missed=int((~flags & mask).sum()), total=int(mask.sum()))
    return dict(threshold=threshold, false_alarms=int(flags[good].sum()), good=int(good.sum()),
                missed=int((~flags & ~good).sum()), defective=int((~good).sum()),
                recall=float(flags[~good].mean()), false_alarm=float(flags[good].mean()),
                by_defect=breakdown)


def study(pool, scores, labels, repeats=200, seed=42):
    """Hold bank and test images fixed. Vary only which normals calibrate it."""
    pool = np.asarray(pool)
    if len(pool) < 100:
        raise ValueError("Need at least 100 held-out normal examples")
    result = dict(pool=len(pool), repeats=repeats, seed=seed, alpha=.05, policies={})
    rng = np.random.default_rng(seed)
    draws = [rng.permutation(len(pool))[:100] for _ in range(repeats)]
    for method, n in [("percentile", 20), ("conformal", 20), ("conformal", 100)]:
        fixed = operating_point(scores, labels, cutoff(pool[:n], method))
        thresholds = [cutoff(pool[idx[:n]], method) for idx in draws]
        flags = np.asarray(scores)[None, :] > np.asarray(thresholds)[:, None]
        good = np.asarray(labels) == "good"
        metrics = {"recall": flags[:, ~good].mean(1), "false_alarm": flags[:, good].mean(1)}
        sensitivity = {k: np.percentile(v, [10, 50, 90]).tolist() for k, v in metrics.items()}
        result["policies"][f"{method}_{n}"] = dict(fixed=fixed, p10_p50_p90=sensitivity)
    return result
