#!/usr/bin/env python3
"""Regenerate the bundled demo: synthetic sample, reports, chart, CLI shot.

The sample data is synthetic and seeded (see driftwatch/sample.py), so
every number in outputs/measured.json reproduces exactly. Pillow is a
demo-only dependency; the driftwatch package itself is pure stdlib.
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from PIL import Image, ImageDraw, ImageFont  # noqa: E402

from driftwatch.data import load_csv  # noqa: E402
from driftwatch.monitor import compare_datasets  # noqa: E402
from driftwatch.report import render_json, render_markdown  # noqa: E402
from driftwatch.sample import generate_sample  # noqa: E402

FONT_DIR = Path("/usr/share/fonts/truetype/dejavu")
BG = (10, 15, 36)
PANEL = (16, 24, 52)
TEXT = (248, 250, 252)
MUTED = (148, 163, 184)
COLORS = {"DRIFT": (244, 63, 94), "WATCH": (245, 158, 11),
          "STABLE": (52, 211, 153)}


def font(size: int, bold: bool = False, mono: bool = False):
    if mono:
        name = "DejaVuSansMono-Bold.ttf" if bold else "DejaVuSansMono.ttf"
    else:
        name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    return ImageFont.truetype(str(FONT_DIR / name), size)


def drift_chart(report, path: Path) -> None:
    """Per-column PSI bars (real values), WATCH/DRIFT threshold lines."""
    cols = sorted(report.columns, key=lambda c: -c.metrics["psi"])
    w, h = 1600, 940
    img = Image.new("RGB", (w, h), BG)
    d = ImageDraw.Draw(img)
    d.text((60, 44), "DriftWatch AI — per-column PSI drift",
           font=font(44, bold=True), fill=TEXT)
    counts = report.counts()
    d.text((60, 106),
           f"Overall {report.overall_verdict} · score "
           f"{report.overall_score:.1f}/100 · {counts['DRIFT']} DRIFT, "
           f"{counts['WATCH']} WATCH, {counts['STABLE']} STABLE · "
           f"2,000 vs 2,000 synthetic rows",
           font=font(27), fill=MUTED)
    left, right, top = 430, 1440, 190
    row_h, bar_h = 78, 44
    max_psi = max(c.metrics["psi"] for c in cols) * 1.12

    def x_of(psi: float) -> float:
        return left + (right - left) * psi / max_psi

    for threshold, label in ((0.10, "WATCH 0.10"), (0.25, "DRIFT 0.25")):
        x = x_of(threshold)
        for y in range(top - 18, top + row_h * len(cols), 16):
            d.line([(x, y), (x, y + 9)], fill=(100, 116, 139), width=2)
        label_font = font(22, bold=True)
        label_w = d.textlength(label, font=label_font)
        label_x = x - label_w - 8 if threshold < 0.2 else x + 8
        d.text((label_x, top - 52), label, font=label_font,
               fill=(203, 213, 225))
    for i, col in enumerate(cols):
        y = top + i * row_h
        psi = col.metrics["psi"]
        d.text((60, y + 6), col.name, font=font(27, bold=True), fill=TEXT)
        d.text((60, y + 40), f"{col.kind} · {col.verdict} · "
                             f"score {col.score:.1f}",
               font=font(21), fill=COLORS[col.verdict])
        d.rounded_rectangle([left, y, right, y + bar_h], 10, fill=PANEL)
        bar_end = max(x_of(psi), left + 8)
        d.rounded_rectangle([left, y, bar_end, y + bar_h], 10,
                            fill=COLORS[col.verdict])
        d.text((bar_end + 16, y + 5), f"{psi:.3f}",
               font=font(27, bold=True), fill=TEXT)
    d.text((60, h - 58),
           "PSI on reference-quantile bins (numeric) / category shares "
           "(categorical) · synthetic seeded sample · pure Python stdlib",
           font=font(22), fill=MUTED)
    img.save(path)


def cli_image(cli_text: str, path: Path) -> None:
    """Render the real CLI output as a terminal screenshot (PIL)."""
    lines = cli_text.rstrip("\n").split("\n")
    fnt = font(25, mono=True)
    probe = ImageDraw.Draw(Image.new("RGB", (10, 10)))
    text_w = max(probe.textlength(line, font=fnt) for line in lines)
    w = int(text_w) + 110
    line_h = 37
    h = 96 + line_h * len(lines) + 40
    img = Image.new("RGB", (w, h), (3, 6, 18))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle([14, 14, w - 14, h - 14], 18, fill=(8, 12, 30),
                        outline=(51, 65, 105), width=2)
    for i, color in enumerate([(244, 63, 94), (245, 158, 11),
                               (52, 211, 153)]):
        cx = 52 + i * 34
        d.ellipse([cx - 11, 38, cx + 11, 60], fill=color)
    d.text((170, 34), "driftwatch check — reference.csv vs current.csv",
           font=font(24, mono=True), fill=MUTED)
    y = 92
    for line in lines:
        color = TEXT
        if " DRIFT " in line or line.startswith("Overall: DRIFT"):
            color = (253, 164, 175)
        elif " WATCH " in line:
            color = (252, 211, 77)
        elif " STABLE " in line:
            color = (110, 231, 183)
        d.text((48, y), line, font=fnt, fill=color)
        y += line_h
    img.save(path)


def main() -> int:
    examples = ROOT / "examples"
    outputs = ROOT / "outputs"
    outputs.mkdir(exist_ok=True)
    ref_path, cur_path = generate_sample(examples)

    start = time.perf_counter()
    report = compare_datasets(load_csv(ref_path), load_csv(cur_path))
    runtime_ms = (time.perf_counter() - start) * 1000

    (outputs / "drift_report.json").write_text(
        render_json(report), encoding="utf-8")
    (outputs / "drift_report.md").write_text(
        render_markdown(report), encoding="utf-8")

    # Real CLI run for the screenshot; exit 1 is the expected CI gate.
    proc = subprocess.run(
        [sys.executable, "-m", "driftwatch", "check",
         "--reference", "examples/reference.csv",
         "--current", "examples/current.csv", "--out-dir", "outputs"],
        cwd=ROOT, capture_output=True, text=True)
    assert proc.returncode == 1, proc.stdout + proc.stderr
    print(proc.stdout, end="")
    print(f"(CLI exit code {proc.returncode} — DRIFT gate, as designed)")

    drift_chart(report, outputs / "drift_chart.png")
    cli_image(proc.stdout, outputs / "cli_output.png")

    by_name = {c.name: c for c in report.columns}
    measured = {
        "sample": "synthetic seeded sample (driftwatch/sample.py), "
                  "2,000 reference rows vs 2,000 current rows, 8 columns",
        "reference_rows": report.reference_rows,
        "current_rows": report.current_rows,
        "columns_compared": len(report.columns),
        "overall_verdict": report.overall_verdict,
        "overall_drift_score": round(report.overall_score, 1),
        "column_counts": report.counts(),
        "cli_exit_code": proc.returncode,
        "per_column": {
            name: {"type": c.kind, "verdict": c.verdict,
                   "drift_score": round(c.score, 1),
                   "psi": round(c.metrics["psi"], 3),
                   **({"ks_statistic": round(c.metrics["ks_statistic"], 3),
                       "reference_mean": round(
                           c.metrics["reference_mean"], 4),
                       "current_mean": round(c.metrics["current_mean"], 4)}
                      if c.kind == "numeric" else
                      {"tvd": round(
                          c.metrics["total_variation_distance"], 3)}),
                   "missing_delta_pp": round(
                       c.metrics["missing_delta_pp"], 2)}
            for name, c in by_name.items()},
        "analysis_runtime_ms": round(runtime_ms, 1),
        "runtime_dependencies": 0,
    }
    (outputs / "measured.json").write_text(
        json.dumps(measured, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(measured, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
