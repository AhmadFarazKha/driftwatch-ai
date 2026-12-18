"""Dataset comparison: per-column verdicts, overall score, alerts.

Verdict thresholds (documented, configurable via ``Thresholds``):

==================  ============  ============
signal              WATCH at      DRIFT at
==================  ============  ============
PSI                 >= 0.10       >= 0.25
KS D (effect size)  >= 0.10       >= 0.20
|Cohen's d|         >= 0.20       >= 0.50
TVD (categorical)   >= 0.10       >= 0.20
missing delta       >= 2 pp       >= 5 pp
==================  ============  ============

PSI 0.10 / 0.25 are the long-standing credit-scoring conventions
(<0.10 no significant shift, 0.10-0.25 moderate, >0.25 major). KS is
judged on the D effect size, not the p-value: with thousands of rows a
trivial shift is "significant", so the p-value is reported for context
but never drives the verdict on its own.

Column drift score (0-100) is the strongest single signal, each mapped
through ``100 * (1 - exp(-x / scale))`` so the score saturates instead
of exploding. The overall score blends the mean column score (60%)
with the worst column (40%), so one badly drifted feature cannot hide
inside a wide, otherwise-stable table.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from .data import Dataset, infer_column_type
from . import stats

STABLE, WATCH, DRIFT = "STABLE", "WATCH", "DRIFT"
_SEVERITY = {STABLE: 0, WATCH: 1, DRIFT: 2}


@dataclass
class Thresholds:
    psi_watch: float = 0.10
    psi_drift: float = 0.25
    ks_watch: float = 0.10
    ks_drift: float = 0.20
    cohens_d_watch: float = 0.20
    cohens_d_drift: float = 0.50
    tvd_watch: float = 0.10
    tvd_drift: float = 0.20
    missing_pp_watch: float = 2.0
    missing_pp_drift: float = 5.0


@dataclass
class ColumnResult:
    name: str
    kind: str                      # "numeric" | "categorical"
    verdict: str = STABLE
    score: float = 0.0             # 0-100
    metrics: dict = field(default_factory=dict)
    reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {"column": self.name, "type": self.kind,
                "verdict": self.verdict, "drift_score": round(self.score, 2),
                "metrics": _round(self.metrics), "reasons": self.reasons}


@dataclass
class DriftReport:
    reference_source: str
    current_source: str
    reference_rows: int
    current_rows: int
    columns: list[ColumnResult]
    overall_score: float
    overall_verdict: str
    alerts: list[dict]
    schema_notes: list[str] = field(default_factory=list)

    def counts(self) -> dict[str, int]:
        out = {STABLE: 0, WATCH: 0, DRIFT: 0}
        for col in self.columns:
            out[col.verdict] += 1
        return out

    def to_dict(self) -> dict:
        return {
            "tool": "driftwatch-ai",
            "reference": {"source": self.reference_source,
                          "rows": self.reference_rows},
            "current": {"source": self.current_source,
                        "rows": self.current_rows},
            "overall": {"drift_score": round(self.overall_score, 2),
                        "verdict": self.overall_verdict,
                        "column_counts": self.counts()},
            "schema_notes": self.schema_notes,
            "alerts": self.alerts,
            "columns": [c.to_dict() for c in self.columns],
        }


def _round(obj):
    if isinstance(obj, float):
        return round(obj, 6)
    if isinstance(obj, dict):
        return {k: _round(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_round(v) for v in obj]
    return obj


def _num(value: float) -> str:
    if abs(value) >= 1000:
        return f"{value:,.0f}"
    if abs(value) >= 10:
        return f"{value:.2f}"
    return f"{value:.4f}"


def _saturate(x: float, scale: float) -> float:
    return 100.0 * (1.0 - math.exp(-abs(x) / scale))


def _level(value: float, watch: float, drift: float) -> str:
    if value >= drift:
        return DRIFT
    if value >= watch:
        return WATCH
    return STABLE


def _worst(*verdicts: str) -> str:
    return max(verdicts, key=lambda v: _SEVERITY[v])


def _numeric_column(name: str, ref: Dataset, cur: Dataset,
                    bins: int, th: Thresholds) -> ColumnResult:
    ref_vals, cur_vals = ref.numeric_values(name), cur.numeric_values(name)
    result = ColumnResult(name=name, kind="numeric")
    if not ref_vals or not cur_vals:
        result.verdict = DRIFT
        result.score = 100.0
        result.reasons.append("no numeric values on one side")
        return result
    psi = stats.population_stability_index(ref_vals, cur_vals, bins=bins)
    d_stat = stats.ks_statistic(ref_vals, cur_vals)
    shift = stats.mean_std_shift(ref_vals, cur_vals)
    missing = stats.missing_rate_drift(
        ref.row_count, ref.missing_count(name),
        cur.row_count, cur.missing_count(name))
    result.metrics = {
        "reference_n": len(ref_vals), "current_n": len(cur_vals),
        "psi": psi["psi"], "psi_bins_used": psi["bins_used"],
        "psi_bin_edges": psi["bin_edges"],
        "reference_shares": psi["reference_shares"],
        "current_shares": psi["current_shares"],
        "ks_statistic": d_stat,
        "ks_critical_value_alpha_0_05": stats.ks_critical_value(
            len(ref_vals), len(cur_vals)),
        "ks_p_value_approx": stats.ks_p_value(
            d_stat, len(ref_vals), len(cur_vals)),
        **shift, **missing,
    }
    levels = {
        "PSI": _level(psi["psi"], th.psi_watch, th.psi_drift),
        "KS D": _level(d_stat, th.ks_watch, th.ks_drift),
        "|Cohen's d|": _level(abs(shift["cohens_d"]),
                              th.cohens_d_watch, th.cohens_d_drift),
        "missing-rate delta": _level(abs(missing["missing_delta_pp"]),
                                     th.missing_pp_watch,
                                     th.missing_pp_drift),
    }
    result.verdict = _worst(*levels.values())
    result.score = max(
        _saturate(psi["psi"], 0.25), _saturate(d_stat, 0.20),
        _saturate(shift["cohens_d"], 0.50),
        _saturate(missing["missing_delta_pp"], 5.0))
    result.reasons = [f"{k} at {v} level" for k, v in levels.items()
                      if v != STABLE]
    return result


def _categorical_column(name: str, ref: Dataset, cur: Dataset,
                        th: Thresholds) -> ColumnResult:
    ref_vals, cur_vals = ref.present_values(name), cur.present_values(name)
    result = ColumnResult(name=name, kind="categorical")
    if not ref_vals or not cur_vals:
        result.verdict = DRIFT
        result.score = 100.0
        result.reasons.append("no categorical values on one side")
        return result
    psi = stats.categorical_psi(ref_vals, cur_vals)
    tvd = stats.total_variation_distance(ref_vals, cur_vals)
    chi = stats.chi_square_shift(ref_vals, cur_vals)
    missing = stats.missing_rate_drift(
        ref.row_count, ref.missing_count(name),
        cur.row_count, cur.missing_count(name))
    result.metrics = {
        "reference_n": len(ref_vals), "current_n": len(cur_vals),
        "psi": psi["psi"], "categories": psi["categories"],
        "reference_shares": psi["reference_shares"],
        "current_shares": psi["current_shares"],
        "total_variation_distance": tvd,
        "chi_square": chi["chi_square"],
        "chi_square_degrees_of_freedom": chi["degrees_of_freedom"],
        "new_categories": chi["new_categories"],
        "vanished_categories": chi["vanished_categories"],
        **missing,
    }
    levels = {
        "PSI": _level(psi["psi"], th.psi_watch, th.psi_drift),
        "TVD": _level(tvd, th.tvd_watch, th.tvd_drift),
        "missing-rate delta": _level(abs(missing["missing_delta_pp"]),
                                     th.missing_pp_watch,
                                     th.missing_pp_drift),
    }
    result.verdict = _worst(*levels.values())
    if chi["new_categories"] and result.verdict == STABLE:
        result.verdict = WATCH
        result.reasons.append(
            f"new categories appeared: {', '.join(chi['new_categories'])}")
    result.score = max(
        _saturate(psi["psi"], 0.25), _saturate(tvd, 0.20),
        _saturate(missing["missing_delta_pp"], 5.0))
    result.reasons += [f"{k} at {v} level" for k, v in levels.items()
                       if v != STABLE]
    return result


def compare_datasets(reference: Dataset, current: Dataset, *,
                     bins: int = 10, thresholds: Thresholds | None = None,
                     columns: list[str] | None = None,
                     force_numeric: list[str] | None = None,
                     force_categorical: list[str] | None = None
                     ) -> DriftReport:
    """Compare every shared column; schema differences become notes."""
    th = thresholds or Thresholds()
    shared = [c for c in reference.columns if c in current.columns]
    if columns:
        unknown = [c for c in columns if c not in shared]
        if unknown:
            raise ValueError(
                f"columns not present in both datasets: {unknown}")
        shared = columns
    if not shared:
        raise ValueError("reference and current share no columns")
    notes: list[str] = []
    only_ref = [c for c in reference.columns if c not in current.columns]
    only_cur = [c for c in current.columns if c not in reference.columns]
    if only_ref:
        notes.append(f"columns only in reference (skipped): {only_ref}")
    if only_cur:
        notes.append(f"columns only in current (skipped): {only_cur}")

    results: list[ColumnResult] = []
    for name in shared:
        if force_numeric and name in force_numeric:
            kind = "numeric"
        elif force_categorical and name in force_categorical:
            kind = "categorical"
        else:
            kind = infer_column_type(reference.present_values(name))
        if kind == "numeric":
            results.append(_numeric_column(name, reference, current,
                                           bins, th))
        else:
            results.append(_categorical_column(name, reference, current, th))

    scores = [c.score for c in results]
    overall_score = 0.6 * (sum(scores) / len(scores)) + 0.4 * max(scores)
    counts = {v: sum(1 for c in results if c.verdict == v)
              for v in (STABLE, WATCH, DRIFT)}
    # Any single DRIFT column fails the default CI gate; the score says
    # how bad it is overall, not whether it alerts.
    if counts[DRIFT]:
        overall_verdict = DRIFT
    elif counts[WATCH] or overall_score >= 20:
        overall_verdict = WATCH
    else:
        overall_verdict = STABLE

    alerts: list[dict] = []
    for col in sorted(results, key=lambda c: -c.score):
        if col.verdict == STABLE:
            continue
        m = col.metrics
        detail = f"PSI {m.get('psi', 0):.3f}"
        if col.kind == "numeric":
            detail += (f", KS D {m.get('ks_statistic', 0):.3f}, "
                       f"mean {_num(m.get('reference_mean', 0))} -> "
                       f"{_num(m.get('current_mean', 0))}")
        else:
            detail += f", TVD {m.get('total_variation_distance', 0):.3f}"
        if abs(m.get("missing_delta_pp", 0)) >= th.missing_pp_watch:
            detail += f", missing {m['missing_delta_pp']:+.1f} pp"
        alerts.append({"column": col.name, "severity": col.verdict,
                       "drift_score": round(col.score, 2),
                       "message": f"{col.name}: {detail} "
                                  f"({'; '.join(col.reasons)})"})
    return DriftReport(
        reference_source=reference.source, current_source=current.source,
        reference_rows=reference.row_count, current_rows=current.row_count,
        columns=results, overall_score=overall_score,
        overall_verdict=overall_verdict, alerts=alerts,
        schema_notes=notes)
