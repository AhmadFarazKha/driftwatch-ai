# DriftWatch AI

**Dataset & prediction drift monitor for production ML** — pure Python standard library, zero runtime dependencies, Python 3.10+.

DriftWatch AI compares a reference CSV (training / baseline data) against a current CSV (production / scoring data) and tells you, column by column, what moved: Population Stability Index (PSI), two-sample Kolmogorov–Smirnov statistic with critical value and approximate p-value, mean/std shift with Cohen's d, categorical distribution shift (total variation distance + chi-square-style statistic), and missing-rate drift — rolled into STABLE / WATCH / DRIFT verdicts, an overall drift score of 0–100, an alert list, and JSON + Markdown reports with CI exit codes so a drifted dataset can fail a pipeline before it silently degrades a model.

> **Honest scope:** DriftWatch measures *distribution shift between two snapshots*. It does not retrain models, label root causes, or prove a model got worse — drift is a signal to investigate, not a verdict on accuracy. The bundled example data is synthetic and seeded, labelled as such everywhere it appears.

> Built by **Ahmad Faraz Khan**, Senior Full-Stack AI Engineer, based in Islamabad, Pakistan, working with teams in Rawalpindi, across Pakistan, and remote worldwide.

![Per-column PSI drift chart](outputs/drift_chart.png)

![CLI output](outputs/cli_output.png)

## The problem

Models rarely fail loudly. The world shifts — a new region onboards, incomes move, an upstream pipeline starts dropping a field, prediction probabilities creep up — and accuracy decays weeks before anyone notices, because nobody was watching the *inputs*. Full MLOps platforms solve this, but they are heavy to adopt just to answer "did my data move since training?".

DriftWatch AI is the lightweight, auditable answer:

- **Statistics from scratch, inspectable end to end** — PSI on reference-quantile bins, KS D from the empirical CDFs, the Kolmogorov-series p-value approximation, TVD, chi-square-style shift. No numpy/scipy black box; every formula is in `driftwatch/stats.py` and pinned by known-value tests.
- **Effect sizes, not just significance** — with thousands of rows, a trivial shift is statistically "significant". Verdicts are driven by PSI / KS D / Cohen's d / TVD magnitudes; the p-value is reported for context, never allowed to cry wolf on its own.
- **Prediction drift included** — point it at a `model_prediction_prob` column (as the sample does) and prediction shift is monitored with the same machinery as feature drift.
- **CI-native** — exit code `0` pass, `1` verdict reached `--fail-on` threshold, `2` input error. Drop it into a data pipeline or a model-release gate.
- **Missingness is a first-class signal** — a field that quietly goes from 1% to 7% missing is drift, and DriftWatch alerts on it.

## Features

| Area | What it does |
|---|---|
| PSI | Reference-quantile bins (default 10) for numeric columns, category shares for categorical, epsilon smoothing, bin edges + shares exported for hand-checking |
| Kolmogorov–Smirnov | Two-sample D from ECDFs, alpha=0.05 critical value, approximate p-value via the Kolmogorov distribution series |
| Mean/std shift | Absolute + percent mean shift, std ratio, pooled Cohen's d |
| Categorical shift | Total variation distance, chi-square-style statistic vs reference-expected counts, new/vanished category detection |
| Missing-rate drift | Per-column missing delta in percentage points (empty / NA / null / NaN tokens recognised) |
| Verdicts & score | STABLE / WATCH / DRIFT per column from documented thresholds; 0–100 column scores; overall = 60% mean + 40% worst column |
| Type inference | Numeric when ≥90% of present values parse as float; `--numeric` / `--categorical` overrides, `--columns` subset |
| Reports | `drift_report.json` (full metrics incl. bin shares) + `drift_report.md` (alerts + per-column table) |
| CLI | `driftwatch check` and `driftwatch sample`; `--fail-on watch\|drift\|never`, `--bins`, PSI threshold overrides, `--quiet` |
| Demo | Seeded synthetic sample (stable + watch + drift columns by design), PSI chart, CLI screenshot, measured numbers |

### Verdict thresholds

| Signal | WATCH at | DRIFT at |
|---|---:|---:|
| PSI | ≥ 0.10 | ≥ 0.25 |
| KS D (effect size) | ≥ 0.10 | ≥ 0.20 |
| \|Cohen's d\| | ≥ 0.20 | ≥ 0.50 |
| TVD (categorical) | ≥ 0.10 | ≥ 0.20 |
| Missing-rate delta | ≥ 2 pp | ≥ 5 pp |

PSI 0.10 / 0.25 are the long-standing credit-scoring conventions (<0.10 no significant shift, 0.10–0.25 moderate, >0.25 major).

## Architecture

```mermaid
flowchart TD
    A["reference.csv<br/>training / baseline"] --> C["CSV loader<br/>missing tokens · type inference"]
    B["current.csv<br/>production / scoring"] --> C
    C --> D["Numeric columns<br/>PSI quantile bins · KS D + p-value<br/>mean/std shift · Cohen's d"]
    C --> E["Categorical columns<br/>PSI shares · TVD · chi-square-style<br/>new / vanished categories"]
    D --> F["Verdicts + scores<br/>STABLE / WATCH / DRIFT · 0-100"]
    E --> F
    F --> G["drift_report.json"]
    F --> H["drift_report.md"]
    F --> I["CI exit code<br/>0 pass · 1 gate · 2 input error"]
```

## Measured results (bundled synthetic sample)

Sample: seeded synthetic data generated by `driftwatch/sample.py` (2,000 reference rows vs 2,000 current rows, 8 columns; stable, moderate and strongly drifted columns by design — see `examples/README.md`). Numbers below are from `outputs/measured.json`, produced by `scripts/run_demo.py` on this machine, and reproduce exactly because the sample is seeded.

| Column | Type | Verdict | Score | PSI | KS D / TVD | Mean (ref → cur) |
|---|---|---|---:|---:|---:|---|
| model_prediction_prob | numeric | DRIFT | 98.2 | 1.001 | 0.419 | 0.3209 → 0.4698 |
| income_usd | numeric | DRIFT | 95.6 | 0.781 | 0.372 | 51,981 → 64,672 (+6.0 pp missing) |
| credit_score | numeric | DRIFT | 92.0 | 0.632 | 0.334 | 689.68 → 648.12 |
| region | categorical | DRIFT | 78.1 | 0.380 | 0.275 | 4 categories |
| plan_tier | categorical | WATCH | 53.1 | 0.096 | 0.151 | 3 categories |
| age_years | numeric | STABLE | 13.1 | 0.004 | 0.028 | 38.29 → 38.00 |
| session_minutes | numeric | STABLE | 11.1 | 0.010 | 0.023 | 24.09 → 24.03 |
| device_type | categorical | STABLE | 5.4 | 0.002 | 0.011 | 3 categories |

| Metric | Measured |
|---|---|
| Overall verdict | **DRIFT** (score 72.8 / 100; 4 DRIFT, 1 WATCH, 3 STABLE) |
| CLI exit code on the sample | 1 (DRIFT gate, as designed) |
| Worst column | model_prediction_prob — PSI 1.001, KS D 0.419, prediction mean 0.3209 → 0.4698 |
| Analysis runtime (4,000 rows, 8 columns) | under 100 ms (exact value in `measured.json`) |
| Runtime dependencies | 0 |
| Tests | 39 passing (`python -m unittest discover -s tests`) |

The designed-stable columns (`age_years`, `session_minutes`, `device_type`) all read STABLE with PSI ≤ 0.010, and every designed-drift column is caught — the monitor separates signal from noise on data where the ground truth is known.

## Setup

Requires Python 3.10+. The package itself has **zero runtime dependencies**; `Pillow` is only needed to regenerate the demo chart/CLI images.

### Linux / macOS

```bash
git clone https://github.com/AhmadFarazKha/driftwatch-ai.git
cd driftwatch-ai
python3 -m driftwatch check \
  --reference examples/reference.csv \
  --current examples/current.csv \
  --out-dir outputs
echo "exit code: $?"   # 1 = DRIFT gate tripped
```

### Windows (PowerShell)

```powershell
git clone https://github.com/AhmadFarazKha/driftwatch-ai.git
cd driftwatch-ai
py -m driftwatch check `
  --reference examples\reference.csv `
  --current examples\current.csv `
  --out-dir outputs
echo "exit code: $LASTEXITCODE"
```

### Demo images + measured numbers (optional)

```bash
pip install Pillow   # demo only, not a runtime dependency
python3 scripts/run_demo.py
```

Windows PowerShell: `py -m pip install Pillow` then `py scripts\run_demo.py`.

### Tests

```bash
python3 -m unittest discover -s tests -v
```

## Usage

```bash
# Compare production data against the training baseline
python3 -m driftwatch check --reference train.csv --current prod.csv

# Stricter gate: fail CI on WATCH as well as DRIFT
python3 -m driftwatch check --reference train.csv --current prod.csv \
  --fail-on watch

# Report only, never fail the pipeline
python3 -m driftwatch check --reference train.csv --current prod.csv \
  --fail-on never

# Watch only the columns you care about, force a type, finer PSI bins
python3 -m driftwatch check --reference train.csv --current prod.csv \
  --columns age_years,income_usd,model_prediction_prob \
  --categorical region --bins 20

# Regenerate the bundled synthetic example
python3 -m driftwatch sample --out-dir examples
```

Library use:

```python
from driftwatch import load_csv, compare_datasets

report = compare_datasets(load_csv("train.csv"), load_csv("prod.csv"))
print(report.overall_verdict, round(report.overall_score, 1))
for alert in report.alerts:
    print(alert["severity"], alert["message"])
```

## Project structure

```
driftwatch-ai/
├── driftwatch/        # package: data, stats, monitor, report, sample, cli
├── tests/             # 39 stdlib unittest tests (known-value stat checks)
├── examples/          # seeded synthetic reference/current CSVs + notes
├── scripts/run_demo.py
├── outputs/           # drift report JSON/MD, chart, CLI shot, measured.json
├── pyproject.toml
└── README.md
```

## Limitations (read this)

- **Shift detection, not root-cause analysis.** DriftWatch tells you *what* moved and *how much*; why it moved (seasonality, a new segment, a broken pipeline, genuine behaviour change) still needs a human.
- **Univariate only.** Each column is compared independently; correlation-structure drift between features is not measured yet (roadmap).
- **Snapshot comparison.** Two CSVs, no streaming/windowing; for continuous monitoring, run it on scheduled snapshots in CI/cron.
- **Thresholds are conventions.** PSI 0.10/0.25 and the KS/TVD bands are sensible defaults, not laws — tune `--psi-watch` / `--psi-drift` (and `Thresholds` in code) to your domain's tolerance.
- **KS p-value is approximate** (Kolmogorov series with the standard finite-sample correction) and deliberately not a verdict driver.
- **CSV in, reports out.** No database connectors, dashboards or alerting integrations in this version; the JSON report is the integration surface.

## Roadmap

- Multivariate drift (correlation-matrix distance, classifier two-sample test)
- Time-windowed monitoring with drift trend history
- Per-segment drift breakdowns (e.g. PSI within each region)
- HTML report alongside JSON/Markdown
- Optional webhook/Slack alert payload from the same report object

## Credits and licenses

- Example data is synthetic and seeded, generated by `driftwatch/sample.py` for this project; no real records are used anywhere.
- PSI thresholds follow the long-standing credit-scoring monitoring convention; KS critical values/p-value use the standard Kolmogorov distribution constants and series.
- Demo chart and CLI image rendered with [Pillow](https://python-pillow.org) (HPND license); not a runtime dependency.
- This project is released under the MIT License — see [LICENSE](LICENSE).

## Author

**Ahmad Faraz Khan** — Senior Full-Stack AI Engineer specialising in MLOps, production ML monitoring, generative AI, computer vision and LLM/RAG systems. Based in Islamabad, Pakistan, collaborating with teams in Rawalpindi and across Pakistan, and open to remote roles worldwide.

GitHub: https://github.com/AhmadFarazKha/driftwatch-ai
