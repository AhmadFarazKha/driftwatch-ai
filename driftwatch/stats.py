"""Drift statistics implemented from scratch (pure standard library).

Every statistic here is computed directly from its textbook definition so
the numbers can be audited line by line -- no numpy/scipy black box:

* Population Stability Index (PSI) on reference-quantile bins (numeric)
  or category shares (categorical), with epsilon smoothing.
* Two-sample Kolmogorov-Smirnov statistic D from the empirical CDFs,
  the alpha=0.05 critical value, and an approximate p-value from the
  Kolmogorov distribution series.
* Mean / standard-deviation shift (percent, pooled Cohen's d, std ratio).
* Categorical total variation distance and a chi-square-style statistic
  (current counts vs. counts expected under the reference shares).
* Missing-rate drift in percentage points.
"""
from __future__ import annotations

import math
from collections import Counter
from typing import Iterable, Sequence

EPSILON = 1e-4  # proportion floor so PSI never divides by / logs zero


def mean(values: Sequence[float]) -> float:
    if not values:
        raise ValueError("mean of empty sequence")
    return sum(values) / len(values)


def std(values: Sequence[float], *, sample: bool = True) -> float:
    """Standard deviation (sample, ddof=1, by default; 0.0 for n < 2)."""
    n = len(values)
    if n == 0:
        raise ValueError("std of empty sequence")
    if n == 1:
        return 0.0
    mu = mean(values)
    denom = (n - 1) if sample else n
    return math.sqrt(sum((v - mu) ** 2 for v in values) / denom)


def quantile(sorted_values: Sequence[float], q: float) -> float:
    """Linear-interpolation quantile of an already-sorted sequence."""
    if not sorted_values:
        raise ValueError("quantile of empty sequence")
    if not 0.0 <= q <= 1.0:
        raise ValueError("q must be in [0, 1]")
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    pos = q * (len(sorted_values) - 1)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return float(sorted_values[int(pos)])
    frac = pos - lo
    return float(sorted_values[lo] * (1 - frac) + sorted_values[hi] * frac)


def quantile_bin_edges(values: Sequence[float], bins: int = 10) -> list[float]:
    """Interior bin edges at reference quantiles (duplicates removed).

    Returns ``bins - 1`` edges for well-spread data, fewer when the
    reference column has heavy ties, and ``[]`` for a constant column.
    """
    if bins < 2:
        raise ValueError("bins must be >= 2")
    ordered = sorted(values)
    edges: list[float] = []
    for i in range(1, bins):
        edge = quantile(ordered, i / bins)
        if not edges or edge > edges[-1]:
            edges.append(edge)
    # A constant column yields edges equal to that constant; drop edges
    # that would leave every value in a single bin anyway is harmless,
    # but a single distinct value means no measurable spread.
    if len(set(ordered)) == 1:
        return []
    return edges


def _bin_counts(values: Iterable[float], edges: Sequence[float]) -> list[int]:
    counts = [0] * (len(edges) + 1)
    for v in values:
        # bisect_right by hand: first edge strictly greater than v
        lo, hi = 0, len(edges)
        while lo < hi:
            mid = (lo + hi) // 2
            if edges[mid] <= v:
                lo = mid + 1
            else:
                hi = mid
        counts[lo] += 1
    return counts


def psi_from_proportions(ref_props: Sequence[float],
                         cur_props: Sequence[float],
                         epsilon: float = EPSILON) -> float:
    """PSI = sum((cur - ref) * ln(cur / ref)) with epsilon smoothing."""
    if len(ref_props) != len(cur_props):
        raise ValueError("proportion vectors must have equal length")
    total = 0.0
    for ref_p, cur_p in zip(ref_props, cur_props):
        ref_s = max(ref_p, epsilon)
        cur_s = max(cur_p, epsilon)
        total += (cur_s - ref_s) * math.log(cur_s / ref_s)
    return total


def population_stability_index(reference: Sequence[float],
                               current: Sequence[float],
                               bins: int = 10) -> dict:
    """Numeric PSI using reference-quantile bins.

    Returns the PSI value plus the bin edges and per-bin shares so a
    reviewer can recompute it by hand.
    """
    if not reference or not current:
        raise ValueError("PSI needs non-empty reference and current data")
    edges = quantile_bin_edges(reference, bins)
    ref_counts = _bin_counts(reference, edges)
    cur_counts = _bin_counts(current, edges)
    ref_props = [c / len(reference) for c in ref_counts]
    cur_props = [c / len(current) for c in cur_counts]
    return {
        "psi": psi_from_proportions(ref_props, cur_props),
        "bin_edges": edges,
        "reference_shares": ref_props,
        "current_shares": cur_props,
        "bins_used": len(edges) + 1,
    }


def categorical_psi(reference: Sequence[str], current: Sequence[str]) -> dict:
    """PSI over category shares (union of categories, epsilon smoothed)."""
    if not reference or not current:
        raise ValueError("PSI needs non-empty reference and current data")
    ref_counts = Counter(reference)
    cur_counts = Counter(current)
    categories = sorted(set(ref_counts) | set(cur_counts))
    ref_props = [ref_counts.get(c, 0) / len(reference) for c in categories]
    cur_props = [cur_counts.get(c, 0) / len(current) for c in categories]
    return {
        "psi": psi_from_proportions(ref_props, cur_props),
        "categories": categories,
        "reference_shares": ref_props,
        "current_shares": cur_props,
        "new_categories": sorted(set(cur_counts) - set(ref_counts)),
        "vanished_categories": sorted(set(ref_counts) - set(cur_counts)),
    }


def ks_statistic(reference: Sequence[float],
                 current: Sequence[float]) -> float:
    """Two-sample Kolmogorov-Smirnov D = sup |F_ref(x) - F_cur(x)|."""
    if not reference or not current:
        raise ValueError("KS needs non-empty reference and current data")
    ref_sorted = sorted(reference)
    cur_sorted = sorted(current)
    n, m = len(ref_sorted), len(cur_sorted)
    i = j = 0
    d_max = 0.0
    while i < n or j < m:
        if j >= m or (i < n and ref_sorted[i] <= cur_sorted[j]):
            x = ref_sorted[i]
        else:
            x = cur_sorted[j]
        while i < n and ref_sorted[i] <= x:
            i += 1
        while j < m and cur_sorted[j] <= x:
            j += 1
        d_max = max(d_max, abs(i / n - j / m))
    return d_max


def ks_critical_value(n: int, m: int, alpha: float = 0.05) -> float:
    """Asymptotic two-sample KS critical value c(alpha)*sqrt((n+m)/(n*m))."""
    # Standard Kolmogorov constants for common alpha levels.
    constants = {0.10: 1.224, 0.05: 1.358, 0.025: 1.480, 0.01: 1.628,
                 0.005: 1.731, 0.001: 1.949}
    if alpha not in constants:
        raise ValueError(f"alpha must be one of {sorted(constants)}")
    if n <= 0 or m <= 0:
        raise ValueError("sample sizes must be positive")
    return constants[alpha] * math.sqrt((n + m) / (n * m))


def ks_p_value(d_stat: float, n: int, m: int) -> float:
    """Approximate two-sample KS p-value (Kolmogorov series).

    Uses the usual finite-sample correction
    lambda = (sqrt(ne) + 0.12 + 0.11/sqrt(ne)) * D,  ne = n*m/(n+m),
    then p = 2 * sum_{k>=1} (-1)^(k-1) exp(-2 k^2 lambda^2).
    """
    if n <= 0 or m <= 0:
        raise ValueError("sample sizes must be positive")
    if d_stat <= 0:
        return 1.0
    ne = n * m / (n + m)
    root = math.sqrt(ne)
    lam = (root + 0.12 + 0.11 / root) * d_stat
    total = 0.0
    for k in range(1, 101):
        term = math.exp(-2.0 * (k * lam) ** 2)
        total += term if k % 2 == 1 else -term
        if term < 1e-12:
            break
    return min(1.0, max(0.0, 2.0 * total))


def mean_std_shift(reference: Sequence[float],
                   current: Sequence[float]) -> dict:
    """Mean/std shift: absolute, percent, pooled Cohen's d, std ratio."""
    ref_mean, cur_mean = mean(reference), mean(current)
    ref_std, cur_std = std(reference), std(current)
    n, m = len(reference), len(current)
    pooled_var = (((n - 1) * ref_std ** 2 + (m - 1) * cur_std ** 2)
                  / max(n + m - 2, 1))
    pooled = math.sqrt(pooled_var)
    cohens_d = (cur_mean - ref_mean) / pooled if pooled > 0 else 0.0
    return {
        "reference_mean": ref_mean,
        "current_mean": cur_mean,
        "mean_shift": cur_mean - ref_mean,
        "mean_shift_pct": (100.0 * (cur_mean - ref_mean) / abs(ref_mean)
                           if ref_mean != 0 else None),
        "reference_std": ref_std,
        "current_std": cur_std,
        "std_ratio": (cur_std / ref_std) if ref_std > 0 else None,
        "cohens_d": cohens_d,
    }


def total_variation_distance(reference: Sequence[str],
                             current: Sequence[str]) -> float:
    """TVD = 0.5 * sum |cur_share - ref_share| over the category union."""
    if not reference or not current:
        raise ValueError("TVD needs non-empty reference and current data")
    ref_counts, cur_counts = Counter(reference), Counter(current)
    categories = set(ref_counts) | set(cur_counts)
    return 0.5 * sum(
        abs(cur_counts.get(c, 0) / len(current)
            - ref_counts.get(c, 0) / len(reference))
        for c in categories)


def chi_square_shift(reference: Sequence[str],
                     current: Sequence[str]) -> dict:
    """Chi-square-style statistic: current counts vs. reference-expected.

    Categories absent from the reference have zero expected count; they
    are reported separately (``new_categories``) and excluded from the
    sum rather than silently smoothed into it.
    """
    if not reference or not current:
        raise ValueError("chi-square needs non-empty reference and current")
    ref_counts, cur_counts = Counter(reference), Counter(current)
    stat = 0.0
    used = 0
    for cat, ref_n in ref_counts.items():
        expected = len(current) * ref_n / len(reference)
        observed = cur_counts.get(cat, 0)
        if expected > 0:
            stat += (observed - expected) ** 2 / expected
            used += 1
    return {
        "chi_square": stat,
        "degrees_of_freedom": max(used - 1, 0),
        "new_categories": sorted(set(cur_counts) - set(ref_counts)),
        "vanished_categories": sorted(set(ref_counts) - set(cur_counts)),
    }


def missing_rate_drift(reference_total: int, reference_missing: int,
                       current_total: int, current_missing: int) -> dict:
    """Missing-rate drift in percentage points (pp)."""
    if reference_total <= 0 or current_total <= 0:
        raise ValueError("totals must be positive")
    ref_rate = reference_missing / reference_total
    cur_rate = current_missing / current_total
    return {
        "reference_missing_rate": ref_rate,
        "current_missing_rate": cur_rate,
        "missing_delta_pp": 100.0 * (cur_rate - ref_rate),
    }
