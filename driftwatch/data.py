"""CSV loading, missing-value handling and column type inference."""
from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path

MISSING_TOKENS = {"", "na", "n/a", "null", "none", "nan", "nil", "-"}
NUMERIC_FRACTION = 0.90  # >=90% of present values parse as float -> numeric


def is_missing(raw: str | None) -> bool:
    return raw is None or raw.strip().lower() in MISSING_TOKENS


@dataclass
class Dataset:
    """A CSV file held as ordered columns of raw strings (None = missing)."""
    columns: list[str]
    rows: list[dict[str, str | None]] = field(default_factory=list)
    source: str = ""

    @property
    def row_count(self) -> int:
        return len(self.rows)

    def raw_values(self, column: str) -> list[str | None]:
        return [row.get(column) for row in self.rows]

    def present_values(self, column: str) -> list[str]:
        return [v for v in self.raw_values(column) if v is not None]

    def missing_count(self, column: str) -> int:
        return sum(1 for v in self.raw_values(column) if v is None)

    def numeric_values(self, column: str) -> list[float]:
        out: list[float] = []
        for v in self.present_values(column):
            try:
                out.append(float(v))
            except ValueError:
                continue  # non-numeric stragglers in a numeric column
        return out


def load_csv(path: str | Path) -> Dataset:
    """Load a CSV with a header row; BOM/CRLF tolerant, blanks -> None."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"CSV not found: {p}")
    with p.open(newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        if not reader.fieldnames:
            raise ValueError(f"CSV has no header row: {p}")
        columns = [c.strip() for c in reader.fieldnames if c and c.strip()]
        if not columns:
            raise ValueError(f"CSV header is empty: {p}")
        if len(set(columns)) != len(columns):
            raise ValueError(f"CSV has duplicate column names: {p}")
        rows: list[dict[str, str | None]] = []
        for record in reader:
            row: dict[str, str | None] = {}
            for col in columns:
                raw = record.get(col)
                row[col] = None if is_missing(raw) else raw.strip()  # type: ignore[union-attr]
            rows.append(row)
    if not rows:
        raise ValueError(f"CSV has a header but no data rows: {p}")
    return Dataset(columns=columns, rows=rows, source=str(p))


def infer_column_type(values: list[str]) -> str:
    """'numeric' when >=90% of present values parse as float, else
    'categorical'. An all-missing column is categorical (nothing to bin)."""
    if not values:
        return "categorical"
    parsed = 0
    for v in values:
        try:
            float(v)
            parsed += 1
        except ValueError:
            pass
    return "numeric" if parsed / len(values) >= NUMERIC_FRACTION \
        else "categorical"
