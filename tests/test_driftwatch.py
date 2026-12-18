"""DriftWatch AI tests -- known-value checks for the from-scratch stats."""
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from driftwatch import stats
from driftwatch.cli import main as cli_main
from driftwatch.data import Dataset, infer_column_type, is_missing, load_csv
from driftwatch.monitor import compare_datasets
from driftwatch.report import render_json, render_markdown
from driftwatch.sample import generate_sample


def make_dataset(columns: dict[str, list]) -> Dataset:
    names = list(columns)
    rows = [{name: (None if columns[name][i] is None
                    else str(columns[name][i]))
             for name in names}
            for i in range(len(columns[names[0]]))]
    return Dataset(columns=names, rows=rows, source="test")


class TestBasicStats(unittest.TestCase):
    def test_mean_known(self):
        self.assertAlmostEqual(stats.mean([1, 2, 3, 4]), 2.5)

    def test_std_sample_known(self):
        # classic textbook example: population std 2, sample std ~2.138
        data = [2, 4, 4, 4, 5, 5, 7, 9]
        self.assertAlmostEqual(stats.std(data, sample=False), 2.0)
        self.assertAlmostEqual(stats.std(data), math.sqrt(32 / 7))

    def test_std_single_value_zero(self):
        self.assertEqual(stats.std([7.0]), 0.0)

    def test_quantile_known(self):
        data = [1.0, 2.0, 3.0, 4.0]
        self.assertAlmostEqual(stats.quantile(data, 0.0), 1.0)
        self.assertAlmostEqual(stats.quantile(data, 0.5), 2.5)
        self.assertAlmostEqual(stats.quantile(data, 1.0), 4.0)
        self.assertAlmostEqual(stats.quantile(data, 0.25), 1.75)

    def test_quantile_bin_edges_deciles(self):
        edges = stats.quantile_bin_edges(list(range(101)), bins=10)
        self.assertEqual(len(edges), 9)
        self.assertAlmostEqual(edges[0], 10.0)
        self.assertAlmostEqual(edges[-1], 90.0)

    def test_constant_column_no_edges(self):
        self.assertEqual(stats.quantile_bin_edges([5.0] * 50), [])


class TestPSI(unittest.TestCase):
    def test_psi_identical_is_zero(self):
        data = [float(i) for i in range(100)]
        self.assertAlmostEqual(
            stats.population_stability_index(data, data)["psi"], 0.0,
            places=9)

    def test_psi_from_proportions_known_value(self):
        # (0.6-0.5)*ln(0.6/0.5) + (0.4-0.5)*ln(0.4/0.5)
        expected = 0.1 * math.log(1.2) - 0.1 * math.log(0.8)
        got = stats.psi_from_proportions([0.5, 0.5], [0.6, 0.4])
        self.assertAlmostEqual(got, expected, places=12)
        self.assertAlmostEqual(got, 0.0405465, places=6)

    def test_psi_grows_with_shift(self):
        ref = [float(i) for i in range(1000)]
        small = stats.population_stability_index(
            ref, [v + 20 for v in ref])["psi"]
        big = stats.population_stability_index(
            ref, [v + 300 for v in ref])["psi"]
        self.assertLess(small, big)
        self.assertGreater(big, 0.25)

    def test_psi_constant_vs_constant_zero(self):
        self.assertAlmostEqual(
            stats.population_stability_index([3.0] * 40, [3.0] * 40)["psi"],
            0.0, places=9)

    def test_categorical_psi_identical_zero(self):
        cats = ["a"] * 50 + ["b"] * 50
        self.assertAlmostEqual(
            stats.categorical_psi(cats, cats)["psi"], 0.0, places=9)

    def test_categorical_psi_known_value(self):
        ref = ["a"] * 50 + ["b"] * 50
        cur = ["a"] * 60 + ["b"] * 40
        self.assertAlmostEqual(stats.categorical_psi(ref, cur)["psi"],
                               0.0405465, places=6)


class TestKS(unittest.TestCase):
    def test_ks_identical_zero(self):
        self.assertEqual(stats.ks_statistic([1, 2, 3], [1, 2, 3]), 0.0)

    def test_ks_disjoint_is_one(self):
        self.assertEqual(stats.ks_statistic([1, 2, 3], [10, 20, 30]), 1.0)

    def test_ks_known_value(self):
        # ECDFs of [1,2,3] and [1,2,4] differ by 1/3 at x=3
        self.assertAlmostEqual(stats.ks_statistic([1, 2, 3], [1, 2, 4]),
                               1 / 3)

    def test_ks_critical_value_known(self):
        # 1.358 * sqrt((100+100)/(100*100)) = 1.358 * sqrt(0.02)
        self.assertAlmostEqual(stats.ks_critical_value(100, 100),
                               1.358 * math.sqrt(0.02), places=9)

    def test_ks_p_value_bounds(self):
        self.assertEqual(stats.ks_p_value(0.0, 100, 100), 1.0)
        self.assertLess(stats.ks_p_value(0.5, 500, 500), 1e-6)
        mid = stats.ks_p_value(0.1, 200, 200)
        self.assertTrue(0.0 < mid < 1.0)

    def test_ks_p_value_decreases_with_d(self):
        p_small = stats.ks_p_value(0.05, 300, 300)
        p_big = stats.ks_p_value(0.20, 300, 300)
        self.assertGreater(p_small, p_big)


class TestCategoricalAndMissing(unittest.TestCase):
    def test_tvd_known(self):
        ref = ["a"] * 50 + ["b"] * 50
        cur = ["a"] * 60 + ["b"] * 40
        self.assertAlmostEqual(
            stats.total_variation_distance(ref, cur), 0.1)

    def test_tvd_disjoint_is_one(self):
        self.assertAlmostEqual(
            stats.total_variation_distance(["a"] * 10, ["b"] * 10), 1.0)

    def test_chi_square_known(self):
        # expected 50/50, observed 60/40 -> 100/50 + 100/50 = 4
        ref = ["a"] * 50 + ["b"] * 50
        cur = ["a"] * 60 + ["b"] * 40
        result = stats.chi_square_shift(ref, cur)
        self.assertAlmostEqual(result["chi_square"], 4.0)
        self.assertEqual(result["degrees_of_freedom"], 1)

    def test_chi_square_new_category_reported(self):
        result = stats.chi_square_shift(["a"] * 10, ["a"] * 5 + ["z"] * 5)
        self.assertEqual(result["new_categories"], ["z"])

    def test_missing_rate_drift_known(self):
        result = stats.missing_rate_drift(1000, 10, 1000, 70)
        self.assertAlmostEqual(result["missing_delta_pp"], 6.0)

    def test_mean_std_shift_known(self):
        result = stats.mean_std_shift([10.0, 20.0, 30.0],
                                      [20.0, 30.0, 40.0])
        self.assertAlmostEqual(result["mean_shift"], 10.0)
        self.assertAlmostEqual(result["mean_shift_pct"], 50.0)
        self.assertAlmostEqual(result["std_ratio"], 1.0)
        self.assertAlmostEqual(result["cohens_d"], 1.0)  # pooled std = 10


class TestDataLoading(unittest.TestCase):
    def test_missing_tokens(self):
        for token in ["", "NA", "null", "None", " NaN ", None]:
            self.assertTrue(is_missing(token))
        self.assertFalse(is_missing("0"))

    def test_infer_numeric_and_categorical(self):
        self.assertEqual(infer_column_type(["1.5", "2", "-3"]), "numeric")
        self.assertEqual(infer_column_type(["red", "blue"]),
                         "categorical")
        self.assertEqual(infer_column_type([]), "categorical")

    def test_load_csv_with_missing_and_bom(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "data.csv"
            path.write_bytes("﻿a,b\n1,x\n,y\n3,NA\n".encode("utf-8"))
            ds = load_csv(path)
            self.assertEqual(ds.columns, ["a", "b"])
            self.assertEqual(ds.row_count, 3)
            self.assertEqual(ds.missing_count("a"), 1)
            self.assertEqual(ds.missing_count("b"), 1)
            self.assertEqual(ds.numeric_values("a"), [1.0, 3.0])

    def test_load_csv_missing_file(self):
        with self.assertRaises(FileNotFoundError):
            load_csv("/nonexistent/nope.csv")


class TestMonitor(unittest.TestCase):
    def test_identical_datasets_stable(self):
        data = {"x": [float(i % 50) for i in range(500)],
                "c": ["a", "b"] * 250}
        report = compare_datasets(make_dataset(data), make_dataset(data))
        self.assertEqual(report.overall_verdict, "STABLE")
        self.assertEqual(report.alerts, [])
        self.assertLess(report.overall_score, 5)

    def test_strong_shift_is_drift(self):
        ref = make_dataset({"x": [float(i % 50) for i in range(500)]})
        cur = make_dataset({"x": [float(i % 50) + 80 for i in range(500)]})
        report = compare_datasets(ref, cur)
        self.assertEqual(report.overall_verdict, "DRIFT")
        self.assertEqual(report.columns[0].verdict, "DRIFT")
        self.assertEqual(len(report.alerts), 1)

    def test_missing_jump_flagged(self):
        ref = make_dataset({"x": [1.0] * 100})
        cur = make_dataset({"x": [1.0] * 80 + [None] * 20})
        report = compare_datasets(ref, cur)
        self.assertEqual(report.columns[0].verdict, "DRIFT")
        self.assertAlmostEqual(
            report.columns[0].metrics["missing_delta_pp"], 20.0)

    def test_new_category_watch(self):
        ref = make_dataset({"c": ["a"] * 90 + ["b"] * 10})
        cur = make_dataset({"c": ["a"] * 89 + ["b"] * 10 + ["z"]})
        report = compare_datasets(ref, cur)
        self.assertIn(report.columns[0].verdict, ("WATCH", "DRIFT"))
        self.assertEqual(report.columns[0].metrics["new_categories"], ["z"])

    def test_schema_notes_for_unshared_columns(self):
        ref = make_dataset({"x": [1.0, 2.0], "old": [1.0, 2.0]})
        cur = make_dataset({"x": [1.0, 2.0], "new": [1.0, 2.0]})
        report = compare_datasets(ref, cur)
        self.assertEqual(len(report.columns), 1)
        self.assertEqual(len(report.schema_notes), 2)

    def test_no_shared_columns_raises(self):
        with self.assertRaises(ValueError):
            compare_datasets(make_dataset({"a": [1.0]}),
                             make_dataset({"b": [1.0]}))

    def test_score_bounds(self):
        ref = make_dataset({"x": [float(i) for i in range(200)],
                            "c": ["a"] * 200})
        cur = make_dataset({"x": [float(i) + 500 for i in range(200)],
                            "c": ["b"] * 200})
        report = compare_datasets(ref, cur)
        self.assertTrue(0 <= report.overall_score <= 100)
        for col in report.columns:
            self.assertTrue(0 <= col.score <= 100)


class TestReportsAndSample(unittest.TestCase):
    def test_json_and_markdown_render(self):
        ref = make_dataset({"x": [float(i % 50) for i in range(300)]})
        cur = make_dataset({"x": [float(i % 50) + 60 for i in range(300)]})
        report = compare_datasets(ref, cur)
        payload = json.loads(render_json(report))
        self.assertEqual(payload["overall"]["verdict"], "DRIFT")
        self.assertIn("psi", payload["columns"][0]["metrics"])
        md = render_markdown(report)
        self.assertIn("DRIFT", md)
        self.assertIn("| x | numeric |", md)

    def test_sample_deterministic_and_drifted(self):
        with tempfile.TemporaryDirectory() as tmp:
            ref1, cur1 = generate_sample(Path(tmp) / "a")
            ref2, _ = generate_sample(Path(tmp) / "b")
            self.assertEqual(ref1.read_bytes(), ref2.read_bytes())
            report = compare_datasets(load_csv(ref1), load_csv(cur1))
            verdicts = {c.name: c.verdict for c in report.columns}
            self.assertEqual(report.overall_verdict, "DRIFT")
            self.assertEqual(verdicts["age_years"], "STABLE")
            self.assertEqual(verdicts["device_type"], "STABLE")
            self.assertEqual(verdicts["income_usd"], "DRIFT")
            self.assertEqual(verdicts["model_prediction_prob"], "DRIFT")


class TestCLI(unittest.TestCase):
    def _write(self, path: Path, rows: list[str]) -> None:
        path.write_text("\n".join(rows) + "\n", encoding="utf-8")

    def test_cli_exit_codes(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            self._write(tmp / "ref.csv",
                        ["x"] + [str(i % 50) for i in range(300)])
            self._write(tmp / "same.csv",
                        ["x"] + [str(i % 50) for i in range(300)])
            self._write(tmp / "drift.csv",
                        ["x"] + [str(i % 50 + 90) for i in range(300)])
            out = str(tmp / "out")
            self.assertEqual(cli_main(
                ["check", "--reference", str(tmp / "ref.csv"),
                 "--current", str(tmp / "same.csv"),
                 "--out-dir", out, "--quiet"]), 0)
            self.assertEqual(cli_main(
                ["check", "--reference", str(tmp / "ref.csv"),
                 "--current", str(tmp / "drift.csv"),
                 "--out-dir", out, "--quiet"]), 1)
            self.assertEqual(cli_main(
                ["check", "--reference", str(tmp / "ref.csv"),
                 "--current", str(tmp / "drift.csv"),
                 "--out-dir", out, "--quiet",
                 "--fail-on", "never"]), 0)
            self.assertTrue((tmp / "out" / "drift_report.json").exists())
            self.assertTrue((tmp / "out" / "drift_report.md").exists())

    def test_cli_missing_file_exit_2(self):
        self.assertEqual(cli_main(
            ["check", "--reference", "/nonexistent/a.csv",
             "--current", "/nonexistent/b.csv", "--quiet"]), 2)


if __name__ == "__main__":
    unittest.main()
