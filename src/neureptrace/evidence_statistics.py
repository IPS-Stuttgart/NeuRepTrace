"""Joint inference on a prespecified family of equally weighted participant effects."""

from __future__ import annotations

from collections.abc import Iterable
from numbers import Integral, Real

import numpy as np
import pandas as pd

METHODS = ("descriptive", "sign_flip", "refit")
ALTERNATIVES = ("greater", "less", "two-sided")


def _integer(value, name, minimum):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}.")
    return int(value)


def _matrix(values, name):
    if isinstance(values, pd.DataFrame) and (not values.index.is_unique or not values.columns.is_unique):
        raise ValueError(f"{name} needs distinct participant and endpoint identifiers.")
    if np.ma.is_masked(values):
        raise ValueError(f"{name} cannot contain masked values.")
    array = np.asarray(values)
    if array.ndim != 2 or not all(array.shape):
        raise ValueError(f"{name} must be a nonempty participants-by-endpoints matrix.")
    if isinstance(values, (list, tuple)) and any(isinstance(v, (bool, np.bool_)) for v in np.asarray(values, dtype=object).flat):
        raise ValueError(f"{name} cannot contain boolean effects.")
    if array.dtype.kind not in "iuf" or not np.isfinite(array).all():
        raise ValueError(f"{name} must contain only finite real-valued effects.")
    return np.asarray(array, dtype=np.float64)


def _refit_means(effects, null_effects, n_draws, observed):
    """Keep just one row of means per refit, preserving the joint null across endpoints."""
    means = np.empty((n_draws + 1, effects.shape[1]))
    means[0] = effects.mean(axis=0)
    count = 0
    for count, draw in enumerate(null_effects, start=1):
        if count > n_draws:
            raise ValueError("More null_effects than n_permutations.")
        matrix = _matrix(draw, f"null_effects[{count - 1}]")
        if matrix.shape != effects.shape:
            raise ValueError("Each refit must match the observed participants-by-endpoints shape.")
        if isinstance(observed, pd.DataFrame) and isinstance(draw, pd.DataFrame):
            if not (observed.index.equals(draw.index) and observed.columns.equals(draw.columns)):
                raise ValueError("Refit participant and endpoint labels must match the observed order.")
        means[count] = matrix.mean(axis=0)
    if count != n_draws:
        raise ValueError(f"Expected n_permutations={n_draws} null_effects, got {count}.")
    # Refit log-score gains can be negative under label exchangeability.
    # Including the observed row treats every randomization symmetrically.
    scale = max(abs(means.min()), abs(means.max()))
    center = means.mean(axis=0)
    means -= center
    return center, means[1:], scale


def _sign_batches(effects, n_draws, exact, rng):
    """Flip the entire vector for a participant, including all times and contrasts."""
    n, width = effects.shape
    batch_size = max(1, min(2048, 1_000_000 // (width + n)))
    for start in range(0, n_draws, batch_size):
        size = min(batch_size, n_draws - start)
        if exact:
            codes = np.arange(start, start + size, dtype=np.uint64)
            bits = (codes[:, None] >> np.arange(n, dtype=np.uint64)) & 1
        else:
            bits = rng.integers(2, size=(size, n))
        yield (2.0 * bits - 1.0) @ effects / n


def _orient(values, alternative):
    if alternative == "two-sided":
        return np.abs(values)
    return -values if alternative == "less" else values


def _permutation_tails(observed, batches, alternative, exact, scale):
    """Count inclusive tails. Exact draws include the identity and need no extra count."""
    statistic = _orient(observed, alternative)
    offset = 0 if exact else 1
    raw = np.full(statistic.shape, offset, dtype=np.int64)
    adjusted = raw.copy()
    total = offset
    # Protect ties after cancellation around zero. A common tolerance preserves
    # the ordering of thresholds in the maximum test.
    threshold = statistic - 100 * np.finfo(float).eps * scale
    for batch in batches:
        oriented = _orient(batch, alternative)
        raw += (oriented >= threshold).sum(axis=0)
        adjusted += (oriented.max(axis=1, keepdims=True) >= threshold).sum(axis=0)
        total += len(batch)
    return raw / total, adjusted / total


def _bootstrap(effects, n_draws, alpha, rng):
    """Bootstrap participant vectors, never individual windows, seeds, folds or trials."""
    n, width = effects.shape
    counts = rng.multinomial(n, np.full(n, 1 / n), size=n_draws)
    means = effects.mean(axis=0)
    low, high = np.empty((2, width))
    max_error = np.zeros(n_draws)
    # Reuse the same draws across column batches to keep the joint time series intact.
    batch_size = max(1, 1_000_000 // n_draws)
    for start in range(0, width, batch_size):
        group = slice(start, start + batch_size)
        draws = counts @ effects[:, group] / n
        low[group], high[group] = np.quantile(draws, [alpha / 2, 1 - alpha / 2], axis=0)
        max_error = np.maximum(max_error, np.abs(draws - means[group]).max(axis=1))
    radius = np.quantile(max_error, 1 - alpha, method="higher")
    return low, high, means - radius, means + radius


def infer_evidence(
    effects: np.ndarray | pd.DataFrame,
    *,
    method: str = "descriptive",
    alternative: str = "greater",
    n_permutations: int = 9999,
    n_bootstrap: int = 0,
    alpha: float = 0.05,
    seed: int = 0,
    null_effects: Iterable[np.ndarray | pd.DataFrame] | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Return one row per input endpoint in order, plus a JSON-safe family summary.

    Each row of the input matrix represents one participant. All columns must
    have comparable units. Refits supply the same ordered design under each
    randomization. Sign flips require joint sign invariance, and bootstrap
    intervals require independent participants. Neither is automatic in LOSO.
    """
    matrix = _matrix(effects, "effects")
    n, width = matrix.shape
    if method not in METHODS or alternative not in ALTERNATIVES:
        raise ValueError(f"Choose method in {METHODS} and alternative in {ALTERNATIVES}.")
    if (method == "refit") != (null_effects is not None):
        raise ValueError("Provide null_effects exactly when method='refit'.")
    if isinstance(alpha, bool) or not isinstance(alpha, Real) or not 0 < alpha < 1:
        raise ValueError("alpha must be strictly between zero and one.")
    n_permutations = _integer(n_permutations, "n_permutations", 0 if method == "descriptive" else 1)
    n_bootstrap = _integer(n_bootstrap, "n_bootstrap", 0)
    seed = _integer(seed, "seed", 0)
    if n_bootstrap == 1:
        raise ValueError("n_bootstrap must be 0 or at least 2.")
    if n < 2 and (n_bootstrap or method == "sign_flip"):
        raise ValueError("Sign flips and participant bootstraps require at least two participants.")
    test_seed, bootstrap_seed = np.random.SeedSequence(seed).spawn(2)
    means = matrix.mean(axis=0)
    frame = pd.DataFrame(dict(n_subjects=n, mean_effect=means, n_positive=(matrix > 0).sum(axis=0), reference_center=np.nan, p_raw=np.nan, p_fwer=np.nan))
    metadata = dict(
        method=method,
        alternative=alternative,
        n_subjects=n,
        n_endpoints=width,
        n_permutations=0,
        exact=False,
        p_omnibus=None,
        p_floor=None,
        n_bootstrap=n_bootstrap,
        alpha=float(alpha),
        seed=seed,
    )
    if method != "descriptive":
        exact = method == "sign_flip" and 2**n <= n_permutations
        n_draws = 2**n if exact else n_permutations
        if method == "refit":
            center, null, scale = _refit_means(matrix, null_effects, n_draws, effects)
            batches = (null[i : i + 2048] for i in range(0, n_draws, 2048))
        else:
            center = np.zeros(width)
            scale = np.abs(matrix).mean(axis=0).max()
            batches = _sign_batches(matrix, n_draws, exact, np.random.default_rng(test_seed))
        raw, adjusted = _permutation_tails(means - center, batches, alternative, exact, scale)
        frame["reference_center"] = center
        frame["p_raw"] = raw
        frame["p_fwer"] = adjusted
        floor = (2 if alternative == "two-sided" else 1) / n_draws if exact else 1 / (n_draws + 1)
        metadata.update(n_permutations=n_draws, exact=exact, p_omnibus=float(adjusted.min()), p_floor=floor)

    bounds = ["ci_low", "ci_high", "simultaneous_low", "simultaneous_high"]
    frame[bounds] = np.nan
    if n_bootstrap:
        intervals = _bootstrap(matrix, n_bootstrap, alpha, np.random.default_rng(bootstrap_seed))
        frame[bounds] = np.column_stack(intervals)
    return frame, metadata
