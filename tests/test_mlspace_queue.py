import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "cluster" / "mlspace"))
import checks
import plan
import worker


def smoke(ident, output, command, *, inputs=(), deps=(), stage="smoke", split="val"):
    return dict(id=ident, stage=stage, split=split, cmd=["python", "-c", command],
                inputs=list(inputs), outputs=[output], deps=list(deps), gpu=False)


class QueueTests(unittest.TestCase):
    def setUp(self):
        self.scratch = tempfile.TemporaryDirectory()
        self.addCleanup(self.scratch.cleanup)
        self.root = Path(self.scratch.name).resolve()

    def test_matrices(self):
        validation = plan.validate_graph(plan.make_plan())
        self.assertEqual(50, sum(j["stage"] == "train" for j in validation.values()))
        self.assertEqual(350, sum(j["stage"] == "eval" for j in validation.values()))
        self.assertEqual(3, sum(j["stage"] == "intervals" for j in validation.values()))
        self.assertEqual({"val"}, {j["split"] for j in validation.values()})
        selected = [j for j in validation.values()
                    if (j["stage"], j.get("station"), j.get("input"), j.get("seed"))
                    == ("train", "WNG", "F", 1234)]
        self.assertEqual(["train.moment_WNG_best_s1234"], [j["id"] for j in selected])
        with self.assertRaisesRegex(ValueError, "Unknown scope"):
            plan.make_plan("test")
        csdi = plan.validate_graph(plan.make_plan("csdi", 5))
        self.assertEqual(20, sum(j["stage"] == "csdi" for j in csdi.values()))
        self.assertEqual(10, sum(j["stage"] == "csdi-summary" for j in csdi.values()))
        for job in (*validation.values(), *csdi.values()):
            self.assertFalse(any(("2021.npz" in path or "2024.npz" in path)
                                 for path in job["inputs"]))

    def test_rejects_aliases_traversal_and_missing_prerequisite(self):
        a = smoke("a", "work/A", "")
        alias = smoke("b", "work/a", "")
        with self.assertRaisesRegex(ValueError, "collision"):
            plan.validate_graph([a, alias])
        with self.assertRaisesRegex(ValueError, "Invalid relative"):
            plan.validate_graph([smoke("b", "../outside", "")])
        with self.assertRaisesRegex(ValueError, "Invalid dependency"):
            plan.validate_graph([smoke("b", "work/b", "", deps=["a"])])

    def test_real_worker_dependency_and_idempotence(self):
        maker = smoke("maker", "a", "from pathlib import Path; Path('a').write_text('x')")
        consumer = smoke("consumer", "b", "from pathlib import Path; Path('b').write_bytes(Path('a').read_bytes())",
                         inputs=("a",), deps=("maker",))
        graph = plan.validate_graph([maker, consumer])
        (self.root / "a").write_text("foreign")
        with self.assertRaisesRegex(ValueError, "completed dependency"):
            worker.run(consumer, root=self.root, by_id=graph)
        with self.assertRaisesRegex(ValueError, "Unverified"):
            worker.run(maker, root=self.root, by_id=graph)
        (self.root / "a").unlink()
        for job in (maker, consumer, consumer):
            worker.run(job, root=self.root, by_id=graph)
        self.assertEqual("x", (self.root / "b").read_text())
        self.assertEqual(1, worker.read_state(self.root, "consumer")["attempt"])
        (self.root / "a").write_text("corrupt")
        with self.assertRaisesRegex(ValueError, "Changed dependency outputs"):
            worker.run(consumer, root=self.root, by_id=graph)

    def test_retry_preserves_partial_and_writes_fresh_output(self):
        cmd = ("from pathlib import Path; p=Path('flag'); existed=p.exists(); "
               "p.touch(); Path('result').write_text('ready' if existed else 'partial'); "
               "raise SystemExit(0 if existed else 1)")
        job = smoke("try", "result", cmd)
        with self.assertRaises(worker.subprocess.CalledProcessError):
            worker.run(job, root=self.root)
        with self.assertRaisesRegex(ValueError, "explicit --retry"):
            worker.run(job, root=self.root)
        worker.run(job, root=self.root, retry=True)
        self.assertEqual("ready", (self.root / "result").read_text())
        partial = self.root / "cluster/mlspace/state/partial/try/2/result"
        self.assertEqual("partial", partial.read_text())

    def test_resume_preserves_trainer_owned_checkpoint(self):
        cmd = ("from pathlib import Path; r=Path('model.pt.resume'); existed=r.exists(); "
               "assert not existed or Path('model.pt').read_text() == 'best'; "
               "Path('model.pt').write_text('best'); r.touch(); "
               "Path('model.json').write_text('{}') if existed else None; "
               "raise SystemExit(0 if existed else 1)")
        job = smoke("train.demo", "model.pt", cmd, stage="train")
        job["outputs"].append("model.json")
        with patch.object(worker, "code_signature", return_value={}), patch.object(worker, "validate_output"):
            with self.assertRaises(worker.subprocess.CalledProcessError):
                worker.run(job, root=self.root)
            worker.run(job, root=self.root, retry=True)
        self.assertEqual(2, worker.read_state(self.root, "train.demo")["attempt"])

    def test_queue_rejects_test_jobs_and_old_exports(self):
        for split in ("test", "test_hard"):
            job = smoke("old.demo", "must_not_exist", "raise AssertionError()", split=split)
            path = self.root / "old.jsonl"
            path.write_text(json.dumps(job) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "validation jobs only"):
                worker.read_plan(path)
            with self.assertRaisesRegex(ValueError, "validation jobs only"):
                worker.run(job, root=self.root)
        job = smoke("bad.split", "must_not_exist", "raise AssertionError()")
        for suffix in (["--split", "test"], ["--splits", "val", "test_hard"], ["--split=test_hard"]):
            with self.assertRaisesRegex(ValueError, "val only"):
                plan.validate_graph([dict(job, cmd=job["cmd"] + suffix)])
        with self.assertRaisesRegex(ValueError, "test years are disabled"):
            plan.validate_graph([dict(job, inputs=["data/ARS_2024.npz"])])
        self.assertFalse((self.root / "must_not_exist").exists())

    def test_rejects_false_completion_with_missing_scientific_rows(self):
        job = next(j for j in plan.make_plan() if j["stage"] == "intervals")
        path = self.root / "empty.csv"
        path.write_text("split,subset,station,input,a,b,group\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "400 missing"):
            checks.validate_intervals(job, path)

    def test_actual_verdict_writer_accepts_a_complete_synthetic_validation(self):
        # This drives the real completeness rules and the gate, without opening
        # any field observations or performing a hypothesis test.
        jobs = plan.make_plan()
        results = self.root / "data/comp"
        results.mkdir(parents=True)
        for job in jobs:
            if job["stage"] == "eval":
                state = worker.state_path(self.root, job["id"])
                checks.atomic_json(state, dict(job=job, status="complete",
                                               input_hashes={p: p for p in job["inputs"][:2]}))
            if job["stage"] != "intervals":
                continue
            station_set = plan.STATIONS if job["group"] == "stations" else ("ARS",)
            groups = ("все длины", "≤120 мин", "120–1000 мин", ">1000 мин")
            if job["group"] == "ARS":
                groups += tuple(map(str, checks.LENGTHS))
            columns = ("split", "subset", "station", "input", "a", "b", "group",
                       "ci95_lo", "ci95_hi", "ci_family_lo", "ci_family_hi", "verdict", "seeds_a", "seeds_b")
            with (self.root / job["outputs"][0]).open("w", encoding="utf-8", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(columns)
                for station in station_set:
                    for inp in plan.INPUTS:
                        for a, b in checks.interval_pairs(station):
                            for group in groups:
                                writer.writerow(("val", job["subset"], station, inp, a, b, group,
                                                 -1, 1, -2, 2, "не различимы",
                                                 1 if a in ("seadec", "pchip") else 5,
                                                 1 if b in ("seadec", "pchip") else 5))
            checks.validate_intervals(job, self.root / job["outputs"][0])
        summary = results / "seeds.csv"
        with summary.open("w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(("model", "set", "metric", "gap", "mean", "std", "n_seeds", "seeds"))
            for station in plan.CODES:
                for inp in plan.INPUTS:
                    model = plan.name("unet", station, inp, 1234).removesuffix("_s1234")
                    writer.writerow((model, f"{station}_comp_val", "MAE", "все длины",
                                     5, 0.1, 5, " ".join(map(str, plan.SEEDS))))
        # Use the legacy verdict implementation against synthetic staged CSVs.
        import bench_verdict_cluster
        out = results / "verdict.json"
        with patch.object(checks, "ROOT", self.root), patch.object(checks, "load_project"),                 patch.object(bench_verdict_cluster.C, "OUT", str(results)):
            checks.write_verdict(["val"], str(summary), out)
        verdict = json.loads(out.read_text(encoding="utf-8"))
        self.assertTrue(verdict["complete"])
        self.assertEqual(9, len(verdict["per_split"]["val"]))
        self.assertEqual(600, len(verdict["validation_checkpoints"]))


if __name__ == "__main__":
    unittest.main()
