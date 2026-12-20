"""Scientific output checks for the queue and machine-readable verdicts."""
import argparse
import csv
from contextlib import nullcontext
import json
import math
import os
from pathlib import Path
import sys

from plan import ARCHS, CODES, INPUTS, SEEDS, STATIONS, VAL_YEAR, make_plan

ROOT = Path(__file__).resolve().parents[2]
LENGTHS = (5, 15, 60, 120, 240, 480, 720, 1000, 1440, 2160, 2880, 4320)


def atomic_json(path, value):
    import tempfile

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                     delete=False, suffix=".tmp") as stream:
        tmp = Path(stream.name)
        try:
            json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        except BaseException:
            stream.close()
            tmp.unlink(missing_ok=True)
            raise
    try:
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def load_project(root):
    if not (root / "scripts" / "bench_common.py").is_file():
        raise ValueError(f"Invalid project workspace: {root}")
    sys.path.insert(0, str(root / "scripts"))
    os.environ["IGF_SPLIT"] = "comp"
    os.environ["IGF_W"] = "8640"
    import bench_common as common

    if Path(common.DATA) != root / "data" or common.W != 8640:
        raise ValueError("Benchmark was imported from a different workspace")
    return common


def require_equal(actual, expected, label):
    import numpy as np

    if not np.array_equal(actual, expected, equal_nan=True):
        raise ValueError(f"Window metadata or observations differ: {label}")


def canonical_windows(dump, job, root):
    """Independently reconstruct the PCHIP reference from the versioned window protocol."""
    import numpy as np

    common = load_project(root)
    years = common.load_split(job["split"], code=job["station"])
    activities = {year: common.window_activity(values) for year, values in years.items()}
    for group in common.LENGTHS_RNG_GROUPS:
        rng = np.random.default_rng(common.SEED + 7)
        for length in group:
            samples = common.gather(years, length, 1024, rng)
            if len(samples) != 1024:
                raise ValueError(f"L{length}: source cannot supply 1024 windows")
            prefix = f"L{length}_"
            observed = np.full((len(samples), length + 2 * common.MARGIN), np.nan, np.float32)
            starts, gaps, weeks, activity = [], [], [], []
            for i, sample in enumerate(samples):
                year, start = sample["year"], sample["start"]
                gap = sample["pos"][0]
                left, right = gap - common.MARGIN, gap + length + common.MARGIN
                lo, hi = max(left, 0), min(right, common.W)
                observed[i, lo-left:hi-left] = sample["target"][lo:hi]
                starts.append(start)
                gaps.append(gap)
                weeks.append(year * 100 + (start + gap) // common.BLOCK)
                activity.append(activities[year][start])
            for key, expected in (
                ("true", observed), ("win0", starts), ("gap0", gaps),
                ("block", weeks), ("act", np.asarray(activity, np.float32)),
            ):
                require_equal(dump[prefix + key], expected, prefix + key)
            del samples


def validate_dump(job, root):
    import numpy as np

    path = root / job["outputs"][0]
    ref = job.get("reference")
    compare = np.load(root / ref, allow_pickle=False) if ref else nullcontext(None)
    with np.load(path, allow_pickle=False) as d, compare as baseline:
        split = job["split"]
        setname = f"{job['station']}_comp_{split}"
        if (str(d["setname"]) != setname or str(d["method"]) != job["method"]
                or tuple(d["lengths"]) != LENGTHS or d["margin"].item() != 180
                or d["seed"].item() != 1234 or d["inference_seed"].item() != 1234):
            raise ValueError(f"Wrong dataset, method, lengths or seed: {path}")
        margin = d["margin"].item()
        for length in LENGTHS:
            keys = [f"L{length}_{field}" for field in ("true", "pred", "block", "gap0", "win0", "act")]
            true, pred, blocks, gaps, starts, activity = (d[key] for key in keys)
            if (true.shape != (1024, length + 2 * margin) or pred.shape != true.shape
                    or any(a.shape != (1024,) for a in (blocks, gaps, starts, activity))
                    or not np.all(blocks // 100 == VAL_YEAR)
                    or not np.isfinite(activity).all()
                    or not np.isfinite(true[:, margin:margin+length]).all()
                    or not np.isfinite(pred[:, margin:margin+length]).all()):
                raise ValueError(f"Incomplete or invalid L{length} in {path}")
            if baseline is not None:
                for key in keys:
                    if key.endswith("_pred"):
                        continue
                    require_equal(d[key], baseline[key], key)
        if baseline is None:
            canonical_windows(d, job, root)


def verify_checkpoint_json(job, path):
    data = json.loads(path.read_text(encoding="utf-8"))
    arch = job.get("arch", "moment")
    origin = job.get("origin", job.get("station"))
    expected = {"arch": arch, "code": origin, "seed": job["seed"],
                "channels": 3 if job["input"] == "XYZ" else 1, "window": 8640}
    for key, value in expected.items():
        if data.get(key) != value:
            raise ValueError(f"{path}: {key} {data.get(key)!r} != {value!r}")
    return data


def validate_training(job, root):
    from zipfile import ZipFile

    pt, meta = (root / name for name in job["outputs"])
    data = verify_checkpoint_json(job, meta)
    config = json.loads((root / job["inputs"][0]).read_text(encoding="utf-8"))
    for key in ("lr", "steps", "batch", "accum", "patch", "kw", "amp"):
        if data.get(key) != config.get(key):
            raise ValueError(f"Training {key} differs from the selected configuration")
    if not 0 < data["best_step"] <= data["steps"] or not math.isfinite(data["best_val"]):
        raise ValueError(f"Invalid best checkpoint metadata: {meta}")
    with ZipFile(pt) as checkpoint:
        if not any(name.endswith("/data.pkl") for name in checkpoint.namelist()):
            raise ValueError(f"Checkpoint has no PyTorch data: {pt}")


def interval_pairs(station):
    labels = [f"{arch}_local" for arch in ARCHS]
    pairs = [(label, "seadec") for label in labels]
    pairs += [("seadec", "pchip"), ("moment_local", "unet_local")]
    if station != "ARS":
        pairs += [("moment_transfer", "seadec"), ("moment_transfer", "unet_local"),
                  ("moment_local", "moment_transfer")]
    return pairs


def validate_intervals(job, path):
    stations = STATIONS if job["group"] == "stations" else ("ARS",)
    groups = ("все длины", "≤120 мин", "120–1000 мин", ">1000 мин")
    if job["group"] == "ARS":
        groups += tuple(map(str, LENGTHS))
    expected = {(station, inp, a, b, group) for station in stations for inp in INPUTS
                for a, b in interval_pairs(station) for group in groups}
    seen = set()
    with path.open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            key = tuple(row[k] for k in ("station", "input", "a", "b", "group"))
            if key in seen or row["split"] != job["split"] or row["subset"] != job["subset"]:
                raise ValueError(f"Duplicate row or wrong split in {path}: {key}")
            for arm in ("a", "b"):
                expected_seeds = 1 if row[arm] in ("seadec", "pchip") else len(SEEDS)
                if int(row[f"seeds_{arm}"]) != expected_seeds:
                    raise ValueError(f"Wrong seed count in {path}: {key}")
            for lo, hi in (("ci95_lo", "ci95_hi"), ("ci_family_lo", "ci_family_hi")):
                low, high = float(row[lo]), float(row[hi])
                if not (math.isfinite(low) and math.isfinite(high) and low <= high):
                    raise ValueError(f"Invalid interval in {path}: {key}")
            seen.add(key)
    if seen != expected:
        raise ValueError(f"Interval coverage differs in {path}: {len(expected - seen)} missing, "
                         f"{len(seen - expected)} unexpected")


def validate_summary(splits, path):
    expected = {
        ("unet_best" if station == "ARS" else f"unet_{station}_best")
        + ("_xyz" if inp == "XYZ" else ""): station for station in CODES for inp in INPUTS
    }
    required = {(model, f"{station}_comp_{split}") for model, station in expected.items()
                for split in splits}
    seen = set()
    with path.open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            key = (row["model"], row["set"])
            if key not in required or row["metric"] != "MAE" or row["gap"] != "все длины":
                continue
            if (key in seen or int(row["n_seeds"]) != len(SEEDS)
                    or set(map(int, row["seeds"].split())) != set(SEEDS)
                    or not 0 < float(row["mean"]) < math.inf
                    or not 0 <= float(row["std"]) < math.inf):
                raise ValueError(f"Incomplete U-Net summary: {key}")
            seen.add(key)
    if seen != required:
        raise ValueError(f"U-Net summary missing {len(required - seen)} entries")


def validate_output(job, root):
    stage = job["stage"]
    if stage in ("baseline", "eval", "csdi"):
        validate_dump(job, root)
        if stage == "csdi":
            profile = json.loads((root / job["outputs"][1]).read_text(encoding="utf-8"))
            if (profile.get("samples") != job["samples"] or profile.get("input") != job["input"]
                    or profile.get("seed") != job["seed"] or profile.get("mode") != "full"):
                raise ValueError("Wrong CSDI profile")
    elif stage == "train":
        validate_training(job, root)
    elif stage == "intervals":
        validate_intervals(job, root / job["outputs"][0])
    elif stage == "summary":
        validate_summary(job["splits"], root / job["outputs"][0])
    elif stage == "verdict":
        report = json.loads((root / job["outputs"][0]).read_text(encoding="utf-8"))
        claims = {f"У{i}" for i in range(16, 25)}
        if (report.get("complete") is not True or set(report.get("per_split", ())) != set(job["splits"])
                or any(set(results) != claims for results in report["per_split"].values())):
            raise ValueError("Incomplete verification report")
    elif stage == "csdi-summary":
        report = json.loads((root / job["outputs"][0]).read_text(encoding="utf-8"))
        rows = report.get("rows", [])
        if (report.get("paired_windows_verified") is not True or len(rows) != 2 * len(LENGTHS)
                or {(row["length"], row["samples"]) for row in rows}
                != {(length, n) for length in LENGTHS for n in (1, job["samples"])}
                or any(row["windows"] != 1024 or not math.isfinite(row["mae"]) for row in rows)):
            raise ValueError("Incomplete CSDI comparisons")
    elif stage != "smoke":
        raise ValueError(f"No output validator for {stage}")


def write_verdict(splits, summary, output):
    if splits != ["val"]:
        raise ValueError("The queue verifies only the validation year")
    load_project(ROOT)
    import bench_verdict_cluster as verified

    validate_summary(splits, Path(summary))
    outcomes = {split: verified.verdicts(split, summary_path=summary) for split in splits}
    for split, items in outcomes.items():
        missing = [k for k, result in items.items() if result is None or result[0] == verified.INCOMPLETE]
        if missing:
            raise ValueError(f"{split}: incomplete protocol inputs: {missing}")
    checkpoints = {}
    for job in make_plan():
        if job["stage"] != "eval":
            continue
        state = ROOT / "cluster/mlspace/state" / f"{job['id']}.json"
        record = json.loads(state.read_text(encoding="utf-8"))
        if record["status"] != "complete" or record["job"] != job:
            raise ValueError(f"Missing completed evaluation for {job['id']}")
        for path in job["inputs"][:2]:
            checksum = record["input_hashes"][path]
            if checkpoints.setdefault(path, checksum) != checksum:
                raise ValueError(f"Different validated versions of {path}")
    atomic_json(output, {"complete": True, "per_split": outcomes,
                         "validation_checkpoints": checkpoints})


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="task", required=True)
    verdict = sub.add_parser("verdict")
    verdict.add_argument("--splits", nargs="+", required=True, choices=("val",))
    verdict.add_argument("--summary", required=True)
    verdict.add_argument("--out", required=True)
    args = ap.parse_args()
    write_verdict(args.splits, args.summary, args.out)


if __name__ == "__main__":
    main()
