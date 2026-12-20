"""Build the Geo_mag job manifest. Planning never starts a calculation."""
import argparse
from collections import Counter
import json
from pathlib import Path, PurePosixPath
import re

ROOT = Path(__file__).resolve().parents[2]
STATIONS = ("WNG", "CMO", "KAK", "HUA", "HER")
CODES = ("ARS", *STATIONS)
ARCHS = ("unet", "saits", "timesnet", "imputeformer", "moment")
INPUTS = ("F", "XYZ")
SEEDS = (1234, 2345, 3456, 4567, 5678)
TRAIN_YEARS = (2014, 2015, 2016, 2018, 2020, 2022, 2025)
VAL_YEAR = 2023
PRETRAINED = "models/pretrained/MOMENT-1-large"
CONFIG = "models/comp/moment_best.json"
OUT = "data/comp"
CSOUT = "cluster/mlspace/artifacts/csdi"
VAL_REPORT = f"{OUT}/mlspace_verdict_val.json"


def name(arch, station, inp, seed):
    origin = "" if station == "ARS" else f"_{station}"
    component = "_xyz" if inp == "XYZ" else ""
    return f"{arch}{origin}_best{component}_s{seed}"


def make_plan(scope="validation", csdi_samples=100):
    if scope not in ("validation", "csdi"):
        raise ValueError(f"Unknown scope: {scope}")
    if csdi_samples <= 1:
        raise ValueError("CSDI comparison requires more than one draw")
    jobs = []
    def add(ident, stage, cmd, inputs, outputs, *, deps=(), gpu=False, **meta):
        job = dict(id=ident, stage=stage, cmd=["python", "-u", *cmd],
                   inputs=list(inputs), outputs=list(outputs), deps=list(deps),
                   gpu=gpu, split="val", **meta)
        jobs.append(job)
        return job

    def baseline(method, station):
        ref = f"{OUT}/dump_pchip_{station}_comp_val.npz"
        output = f"{OUT}/dump_{method}_{station}_comp_val.npz"
        return add(f"baseline.{method}.{station}.val", "baseline",
                   ["scripts/bench_run.py", "--method", method, "--code", station,
                    "--split", "val", "--n", "1024", "--out", output],
                   [f"data/{station}_{VAL_YEAR}.npz", *([ref] if method != "pchip" else [])],
                   [output], deps=([f"baseline.pchip.{station}.val"] if method != "pchip" else []),
                   station=station, method=method,
                   reference=(ref if method != "pchip" else None))

    def evaluate(arch, origin, station, inp, seed):
        model = name(arch, origin, inp, seed)
        pt = f"models/comp/seeds/{model}.pt"
        ref = f"{OUT}/dump_pchip_{station}_comp_val.npz"
        out = f"{OUT}/seeds/dump_{model}_{station}_comp_val.npz"
        deps = [f"baseline.pchip.{station}.val"]
        if arch == "moment" and origin != "ARS":
            deps.append(f"train.{model}")
        return add(f"eval.{model}.{station}.val", "eval",
                   ["scripts/bench_run.py", "--method", model, "--code", station,
                    "--split", "val", "--n", "1024", "--ckpt", pt, "--out", out],
                   [pt, pt[:-3] + ".json", f"data/{station}_{VAL_YEAR}.npz", ref],
                   [out], deps=deps, gpu=True, station=station, method=model,
                   arch=arch, origin=origin, input=inp, seed=seed, reference=ref)

    if scope == "csdi":
        ref = baseline("pchip", "ARS")
        for inp in INPUTS:
            for seed in SEEDS:
                arms = []
                model = name("csdi", "ARS", inp, seed)
                for draws in (1, csdi_samples):
                    method = f"{model}_draws{draws}"
                    out = f"{CSOUT}/full/dump_{method}_ARS_comp_val.npz"
                    pt = f"models/comp/seeds/{model}.pt"
                    arms.append(add(f"csdi.{method}", "csdi",
                        ["cluster/mlspace/csdi.py", "run", "--input", inp, "--seed", str(seed),
                         "--samples", str(draws), "--output", CSOUT],
                        [pt, pt[:-3] + ".json", "data/ARS_2023.npz", *ref["outputs"]],
                        [out, out.removesuffix(".npz") + ".profile.json"], deps=[ref["id"]],
                        gpu=True, station="ARS", method=method, arch="csdi", origin="ARS",
                        input=inp, seed=seed, samples=draws, reference=ref["outputs"][0]))
                one, many = (item["outputs"][0] for item in arms)
                report = f"{CSOUT}/{model}_draws{csdi_samples}_comparison.json"
                add(f"csdi-summary.{model}.{csdi_samples}", "csdi-summary",
                    ["cluster/mlspace/csdi.py", "summarize", "--one", one, "--many", many,
                     "--output", report],
                    [p for arm in arms for p in arm["outputs"]], [report],
                    deps=[arm["id"] for arm in arms], station="ARS", input=inp,
                    seed=seed, samples=csdi_samples)
        return jobs

    for station in STATIONS:
        for inp in INPUTS:
            for seed in SEEDS:
                model = name("moment", station, inp, seed)
                pt = f"models/comp/seeds/{model}.pt"
                required = [CONFIG, f"{PRETRAINED}/config.json", f"{PRETRAINED}/model.safetensors"]
                required += [f"data/{station}_{y}.npz" for y in (*TRAIN_YEARS, VAL_YEAR)]
                required += [f"data/ARS_{y}.npz" for y in TRAIN_YEARS]
                command = ["scripts/bench_train.py", "--arch", "moment", "--code", station,
                           "--cfg", CONFIG, "--seed", str(seed), "--out", pt]
                if inp == "XYZ":
                    command.append("--comp")
                add(f"train.{model}", "train", command, required,
                    [pt, pt[:-3] + ".json"], gpu=True, station=station, input=inp, seed=seed)

    outputs = {}
    for station in CODES:
        outputs[station] = [baseline(m, station) for m in ("pchip", "seadec")]
        for inp in INPUTS:
            for seed in SEEDS:
                outputs[station] += [evaluate(arch, station, station, inp, seed) for arch in ARCHS]
                if station != "ARS":
                    outputs[station].append(evaluate("moment", "ARS", station, inp, seed))
    assessments = [job for group in outputs.values() for job in group]
    interval_jobs = []
    for group, subset, stations in (("stations", "all", STATIONS),
                                    ("ARS", "all", ("ARS",)), ("ARS", "act", ("ARS",))):
        suffix = "" if group == "stations" else "_ARS" + ("_act" if subset == "act" else "")
        report = f"{OUT}/station_ci_comp_val{suffix}.csv"
        parents = [job for station in stations for job in outputs[station]]
        cmd = ["scripts/bench_station_ci.py", "--split", "val", "--out", report]
        if group == "ARS":
            cmd += ["--stations", "ARS", "--per-length", "--subset", subset]
        interval_jobs.append(add(f"intervals.val.{group}.{subset}", "intervals", cmd,
                                 [p for job in parents for p in job["outputs"]], [report],
                                 deps=[job["id"] for job in parents], group=group, subset=subset))

    summary_path = f"{OUT}/mlspace_seeds_validation.csv"
    summary = add("summary.validation", "summary",
                  ["scripts/bench_seeds.py", "--out", summary_path, "--splits", "val"],
                  [p for job in assessments for p in job["outputs"]], [summary_path],
                  deps=[job["id"] for job in assessments], splits=["val"])
    deps = [*interval_jobs, summary]
    add("verdict.validation", "verdict",
        ["cluster/mlspace/checks.py", "verdict", "--summary", summary_path,
         "--out", VAL_REPORT, "--splits", "val"],
        [p for job in deps for p in job["outputs"]], [VAL_REPORT],
        deps=[job["id"] for job in deps], splits=["val"])
    return jobs


def require_validation_job(job):
    """Reject test plans, including exports created by previous versions."""
    ident = job["id"]
    if job.get("split") != "val" or job.get("splits", ["val"]) != ["val"]:
        raise ValueError(f"{ident}: the queue accepts validation jobs only")
    for path in job["inputs"]:
        if re.fullmatch(r"data/[A-Za-z]+_(?:2021|2024)\.npz", path, re.IGNORECASE):
            raise ValueError(f"{ident}: test years are disabled in this queue")
    command = job["cmd"]
    for i, arg in enumerate(command):
        flag, eq, value = arg.partition("=")
        if flag not in ("--split", "--splits"):
            continue
        values = [value] if eq else []
        if not eq:
            for item in command[i + 1:]:
                if item.startswith("-"):
                    break
                values.append(item)
                if flag == "--split":
                    break
        if values != ["val"]:
            raise ValueError(f"{ident}: the queue accepts {flag} val only")


def validate_graph(jobs):
    if not jobs:
        raise ValueError("Empty job plan")
    by_id = {}
    ids = set()
    outputs = set()
    for job in jobs:
        require_validation_job(job)
        ident = job["id"]
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", ident):
            raise ValueError(f"Invalid job ID: {ident}")
        if ident.casefold() in ids:
            raise ValueError(f"Duplicate job ID: {ident}")
        for name in (*job["inputs"], *job["outputs"]):
            if (not name or PurePosixPath(name).is_absolute() or ":" in name or "\\" in name
                    or ".." in name.split("/") or PurePosixPath(name).as_posix() != name or name == "."):
                raise ValueError(f"Invalid relative workspace path: {name}")
        targets = [name.casefold() for name in job["outputs"]]
        if not targets or len(set(targets)) != len(targets) or outputs.intersection(targets):
            raise ValueError(f"Output collision: {ident}")
        if {name.casefold() for name in job["inputs"]}.intersection(targets):
            raise ValueError(f"An output is also an input: {ident}")
        # The manifest is topologically ordered. This also detects cycles.
        for dep in job["deps"]:
            if dep not in by_id or not set(by_id[dep]["outputs"]).issubset(job["inputs"]):
                raise ValueError(f"Invalid dependency: {ident} -> {dep}")
        by_id[ident] = job
        ids.add(ident.casefold())
        outputs.update(targets)
    return by_id


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scope", choices=("validation", "csdi"), default="validation")
    ap.add_argument("--stage")
    ap.add_argument("--station", choices=CODES)
    ap.add_argument("--input", choices=INPUTS)
    ap.add_argument("--seed", type=int, choices=SEEDS)
    ap.add_argument("--samples", type=int, default=100)
    ap.add_argument("--jsonl", type=Path)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    if args.dry_run and args.jsonl:
        ap.error("--dry-run and --jsonl are mutually exclusive")
    jobs = make_plan(args.scope, args.samples)
    by_id = validate_graph(jobs)
    selected = [j for j in jobs if all(value is None or j.get(key) == value for key, value in (
        ("stage", args.stage), ("station", args.station), ("input", args.input), ("seed", args.seed)))]
    if not selected:
        ap.error("No jobs match the filters")
    print(f"{args.scope}: {dict(Counter(job['stage'] for job in jobs))}")
    print(f"Selected: {len(selected)}")
    generated = {name for job in jobs for name in job["outputs"]}
    absent = sorted({name for job in selected for name in job["inputs"]
                     if name not in generated and not (ROOT / name).is_file()})
    if absent:
        print(f"Missing external inputs in this checkout: {len(absent)}")
        for name in absent[:10]:
            print(f"  {name}")
    if not args.jsonl:
        for job in selected:
            print(json.dumps(job, ensure_ascii=False))
        return
    # An exported plan remains executable even when selected jobs have dependencies.
    keep = set()
    pending = [j["id"] for j in selected]
    while pending:
        ident = pending.pop()
        if ident not in keep:
            keep.add(ident)
            pending.extend(by_id[ident]["deps"])
    content = "".join(json.dumps(j, ensure_ascii=False) + "\n" for j in jobs if j["id"] in keep)
    try:
        with args.jsonl.open("x", encoding="utf-8", newline="\n") as file:
            file.write(content)
    except FileExistsError:
        if args.jsonl.read_text(encoding="utf-8") != content:
            raise SystemExit("Export collision: existing plan differs")
    print(f"Exported: {args.jsonl} ({len(keep)} including dependencies)")


if __name__ == "__main__":
    main()
