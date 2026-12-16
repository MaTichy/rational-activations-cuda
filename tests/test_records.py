import csv
import statistics
import unittest
from pathlib import Path


def data(name):
    with (Path(__file__).resolve().parents[1] / "benchmarks/data" / name).open(
        newline=""
    ) as stream:
        return list(csv.DictReader(stream))


class Archive(unittest.TestCase):
    def test_july_means(self):
        rows = data("july-steps.csv")
        for backend, expected in (
            ("pytorch", [3.962, 3.030]),
            ("cuda", [3.855, 3.469]),
        ):
            records = [r for r in rows if r["implementation"] == backend]
            self.assertEqual([int(r["iteration"]) for r in records], list(range(1, 51)))
            means = [
                round(1000 * statistics.mean(float(r[key]) for r in records), 3)
                for key in ("train_step_mean_s", "validation_step_mean_s")
            ]
            self.assertEqual(means, expected)

    def test_september_optimizer_counts_differ(self):
        rows = data("september-profiles.csv")
        self.assertEqual(len(rows), 4)
        counts = {r["implementation"]: int(r["optimizer_calls"]) for r in rows}
        self.assertEqual(counts["Rationals Model"], 564)
        self.assertEqual(counts["Optimised CUDA"], 282)

    def test_october_comparison(self):
        profiles = data("fit-profiles.csv")
        rows = {(r["implementation"], int(r["report"])): r for r in profiles}
        self.assertEqual(len(rows), 22)
        source = rows["RationalsModel", 7]
        cuda = rows["hulk_boost_rationals", 5]
        for r in (source, cuda):
            self.assertEqual(int(r["training_batches"]), 282)
            self.assertEqual(int(r["optimizer_calls"]), 28)
        a, b = float(source["training_epoch_s"]), float(cuda["training_epoch_s"])
        self.assertEqual((a, b), (23.436, 12.668))
        self.assertEqual(round(a / b, 2), 1.85)
        self.assertEqual(round(100 * (1 - b / a), 1), 45.9)

    def test_gradient_records(self):
        rows = data("gradient-summary.csv")
        self.assertEqual(len(rows), 6)
        for group in ("input", "numerator", "denominator"):
            summaries = [r for r in rows if r["target"] == group]
            self.assertEqual(len(summaries), 2)
            for summary in summaries:
                self.assertLess(float(summary["min"]), float(summary["mean"]))
                self.assertLess(float(summary["mean"]), float(summary["max"]))
                self.assertGreater(float(summary["stddev"]), 0)
