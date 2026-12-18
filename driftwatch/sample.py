"""Deterministic synthetic sample datasets (labelled synthetic).

The bundled example is *synthetic data generated for this project* --
no real users, customers or production records. It is seeded so every
run produces byte-identical CSVs and the measured numbers in the README
reproduce exactly.

Design: 2,000 rows per side, 8 columns. Some columns are deliberately
stable, some moderately shifted, some strongly drifted, and one gains
missing values -- so the STABLE / WATCH / DRIFT verdicts are meaningful:

========================  ============================================
column                    designed behaviour
========================  ============================================
age_years                 stable
session_minutes           stable
device_type               stable (categorical)
plan_tier                 moderate shift (categorical)
region                    strong shift (categorical)
income_usd                strong shift + missing-rate jump
credit_score              strong shift down
model_prediction_prob     prediction drift up
========================  ============================================
"""
from __future__ import annotations

import csv
import random
from pathlib import Path

COLUMNS = ["age_years", "income_usd", "session_minutes", "credit_score",
           "model_prediction_prob", "device_type", "region", "plan_tier"]
ROWS = 2000
SEED = 20261218


def _pick(rng: random.Random, options: list[str],
          weights: list[float]) -> str:
    return rng.choices(options, weights=weights, k=1)[0]


def _rows(rng: random.Random, *, drifted: bool) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for _ in range(ROWS):
        age = min(85, max(18, rng.gauss(38, 10)))
        session = max(1.0, rng.gauss(24, 6))
        if drifted:
            income = max(8000, rng.gauss(64000, 16000))
            credit = min(850, max(300, rng.gauss(648, 58)))
            prob = min(0.99, max(0.01, rng.gauss(0.47, 0.16)))
            device = _pick(rng, ["mobile", "desktop", "tablet"],
                           [0.62, 0.30, 0.08])
            region = _pick(rng, ["north", "south", "east", "west"],
                           [0.18, 0.22, 0.42, 0.18])
            plan = _pick(rng, ["free", "pro", "enterprise"],
                         [0.48, 0.38, 0.14])
            income_missing = rng.random() < 0.06
        else:
            income = max(8000, rng.gauss(52000, 12000))
            credit = min(850, max(300, rng.gauss(690, 45)))
            prob = min(0.99, max(0.01, rng.gauss(0.32, 0.12)))
            device = _pick(rng, ["mobile", "desktop", "tablet"],
                           [0.60, 0.32, 0.08])
            region = _pick(rng, ["north", "south", "east", "west"],
                           [0.40, 0.25, 0.20, 0.15])
            plan = _pick(rng, ["free", "pro", "enterprise"],
                         [0.62, 0.28, 0.10])
            income_missing = rng.random() < 0.01
        rows.append({
            "age_years": f"{age:.0f}",
            "income_usd": "" if income_missing else f"{income:.0f}",
            "session_minutes": f"{session:.1f}",
            "credit_score": f"{credit:.0f}",
            "model_prediction_prob": f"{prob:.3f}",
            "device_type": device,
            "region": region,
            "plan_tier": plan,
        })
    return rows


def generate_sample(out_dir: str | Path) -> tuple[Path, Path]:
    """Write reference.csv / current.csv (seeded, reproducible)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, drifted, offset in (("reference.csv", False, 0),
                                  ("current.csv", True, 1)):
        rng = random.Random(SEED + offset)
        path = out / name
        with path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=COLUMNS,
                                    lineterminator="\n")
            writer.writeheader()
            writer.writerows(_rows(rng, drifted=drifted))
        paths.append(path)
    return paths[0], paths[1]
