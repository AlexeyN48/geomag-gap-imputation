import csv
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
os.environ.setdefault("IGF_SPLIT", "comp")
import bench_verdict_cluster as verdict


class VerdictTests(unittest.TestCase):
    def test_both_years_required(self):
        for result in (verdict.OK, verdict.BAD, verdict.UNPROVEN):
            for missing in (None, verdict.INCOMPLETE):
                self.assertEqual(verdict.combine([result, missing]), verdict.INCOMPLETE)
                self.assertEqual(verdict.combine([missing, result]), verdict.INCOMPLETE)
            self.assertEqual(verdict.combine([result, result]), result)
        self.assertEqual(verdict.combine([verdict.OK, verdict.BAD]), "зависит от обстановки")
        self.assertEqual(verdict.combine([None, None]), "нет данных")

    def test_missing_station_is_distinct_from_an_inconclusive_interval(self):
        def key(station):
            return ("all", station, "F", "moment_local", "unet_local", verdict.ALL)

        rows = {key(c): {"ci95_lo": "-2", "ci95_hi": "3"} for c in verdict.STATIONS}
        self.assertEqual(verdict.U22(rows)[0], verdict.OK)
        rows[key("HER")]["ci95_hi"] = "6"
        self.assertEqual(verdict.U22(rows)[0], verdict.UNPROVEN)
        rows[key("HER")]["ci95_lo"] = "5.5"
        self.assertEqual(verdict.U22(rows)[0], verdict.BAD)
        del rows[key("CMO")]
        self.assertEqual(verdict.U22(rows), (verdict.INCOMPLETE, ["CMO"], 5))

    def test_missing_comparisons(self):
        for claim in (verdict.U16, verdict.U17, verdict.U18, verdict.U19,
                      verdict.U20, verdict.U21, verdict.U22, verdict.U23):
            with self.subTest(claim=claim.__name__):
                status, missing, total = claim({})
                self.assertEqual(status, verdict.INCOMPLETE)
                self.assertEqual(len(missing), total)

    def test_interval_requires_all_runs_and_finite_bounds(self):
        row = dict(a="moment_local", b="seadec", seeds_a="5", seeds_b="1",
                   ci95_lo="1.00", ci95_hi="3.00", verdict="a лучше")
        self.assertTrue(verdict.complete_interval(row))
        for field, value in (("seeds_a", "4"), ("ci95_hi", "nan"), ("verdict", "")):
            with self.subTest(field=field):
                self.assertFalse(verdict.complete_interval({**row, field: value}))

    def test_seed_summary_with_one_unfinished_station(self):
        columns = ["model", "set", "metric", "gap", "mean", "std", "n_seeds", "seeds"]
        seeds = " ".join(map(str, verdict.C.SEEDS))
        rows = []
        for station in [verdict.C.CODE] + verdict.STATIONS:
            prefix = "unet" if station == verdict.C.CODE else f"unet_{station}"
            for suffix in ("", "_xyz"):
                rows.append([prefix + "_best" + suffix, verdict.C.setname(station, "test"),
                             "MAE", verdict.ALL, "10", "0.1", "5", seeds])
        with tempfile.TemporaryDirectory() as directory, patch.object(verdict.C, "OUT", directory):
            for count, expected in (("5", verdict.OK), ("4", verdict.INCOMPLETE)):
                rows[-1][-2] = count
                with (Path(directory) / "seeds_summary.csv").open("w", newline="", encoding="utf-8") as f:
                    writer = csv.writer(f)
                    writer.writerow(columns)
                    writer.writerows(rows)
                self.assertEqual(verdict.U24("test")[0], expected)
