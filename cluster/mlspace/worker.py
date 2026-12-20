"""Run one planned task in a complete, isolated Geo_mag workspace."""
import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

from checks import atomic_json, validate_output, verify_checkpoint_json
from plan import require_validation_job, validate_graph

ROOT = Path(__file__).resolve().parents[2]
ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*\Z")
CHUNK = 8 * 1024 * 1024


def digest(path):
    with path.open("rb") as stream:
        h = hashlib.sha256()
        for block in iter(lambda: stream.read(CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def fingerprint(job):
    return hashlib.sha256(json.dumps(job, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def root_path(root, name):
    path = Path(name)
    dest = (root / path).resolve()
    if path.is_absolute() or path.drive or ".." in path.parts or not dest.is_relative_to(root):
        raise ValueError(f"Path outside the workspace: {name}")
    return dest


def hashes(root, names):
    return {name: digest(root_path(root, name)) for name in names}


def code_signature(root, job):
    if job["stage"] == "smoke":
        return hashes(root, job.get("code", []))
    # Dependencies must be calculated with the same code and protocol.
    paths = sorted(
        path.relative_to(root).as_posix()
        for folder in ("scripts", "cluster/mlspace")
        for path in (root / folder).glob("*.py")
    )
    paths += ["PROTOCOL.md", "requirements.txt", "report/ijcai/build/csdi_validation.py",
              "analysis/csdi-padding-8h-20261101/analyze_geomag_events.py"]
    return hashes(root, paths)


@contextmanager
def exclusive(path):
    """The OS releases the lock if the worker process dies."""
    with path.open("a+b") as file:
        file.seek(0)
        if not file.read(1):
            file.write(b"\0")
            file.flush()
        file.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise ValueError(f"Another worker owns {path.stem}") from exc
        try:
            yield
        finally:
            file.seek(0)
            if os.name == "nt":
                msvcrt.locking(file.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(file.fileno(), fcntl.LOCK_UN)


def state_path(root, ident):
    if not ID.fullmatch(ident):
        raise ValueError(f"Invalid job ID: {ident}")
    return root_path(root, f"cluster/mlspace/state/{ident}.json")


def read_state(root, ident):
    path = state_path(root, ident)
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def check_dependency(root, job, current_inputs, code):
    record = read_state(root, job["id"])
    if (not record or record.get("status") != "complete"
            or record.get("fingerprint") != fingerprint(job) or record.get("code") != code):
        raise ValueError(f"Missing or obsolete completed dependency: {job['id']}")
    actual = {name: current_inputs[name] for name in job["outputs"]}
    if record.get("output_hashes") != actual:
        raise ValueError(f"Changed dependency outputs: {job['id']}.")


def check_local_gpu(job):
    if job["gpu"]:
        import torch

        if not torch.cuda.is_available():
            raise ValueError("This job requires an available CUDA GPU")


def run(job, *, root=ROOT, by_id=None, retry=False):
    require_validation_job(job)
    root = root.resolve()
    ident = job["id"]
    state = state_path(root, ident)
    state.parent.mkdir(parents=True, exist_ok=True)
    with exclusive(state.with_suffix(".lock")):
        code = code_signature(root, job)
        inputs = hashes(root, job["inputs"])
        for dep in job["deps"]:
            if by_id is None or dep not in by_id:
                raise ValueError(f"Unknown dependency: {dep}")
            check_dependency(root, by_id[dep], inputs, code)
        outputs = [root_path(root, name) for name in job["outputs"]]
        if not outputs:
            raise ValueError(f"No declared outputs for {ident}")

        fp = fingerprint(job)
        previous = read_state(root, ident)
        matching = bool(previous and all(
            previous.get(key) == value for key, value in
            (("fingerprint", fp), ("input_hashes", inputs), ("code", code))))
        if previous and previous["status"] == "complete":
            if matching and previous.get("output_hashes") == hashes(root, job["outputs"]):
                print(f"Already complete: {ident}")
                return
            raise ValueError(f"Completed state has changed: {state}")
        partial = any(path.exists() for path in outputs)
        resume_file = outputs[0].with_suffix(outputs[0].suffix + ".resume")
        resumable = (job["stage"] == "train" and resume_file.is_file()
                     and not outputs[1].exists())
        if previous and (not retry or not matching):
            raise ValueError(f"Retry requires matching inputs, code and an explicit --retry: {state}")
        restartable = bool(matching and retry and job["stage"] != "train")
        if (partial or resume_file.exists()) and not (matching and retry and resumable) \
                and not restartable:
            raise ValueError(f"Unverified or non-resumable outputs for {ident}; use an isolated workspace")
        if job["stage"] in ("eval", "csdi"):
            verify_checkpoint_json(job, root_path(root, job["inputs"][1]))
        check_local_gpu(job)

        for path in outputs:
            path.parent.mkdir(parents=True, exist_ok=True)
        attempt = (previous["attempt"] + 1) if previous else 1
        if restartable and partial:
            # Keep partial output from our prior attempt for inspection.
            archive = state.parent / "partial" / ident / str(attempt)
            for name, path in zip(job["outputs"], outputs):
                if path.exists():
                    target = archive / name
                    target.parent.mkdir(parents=True, exist_ok=True)
                    if target.exists() or not path.is_file():
                        raise ValueError(f"Cannot preserve partial output: {path}")
                    path.rename(target)
        log = state.with_name(f"{ident}.{attempt}.log")
        record = dict(status="running", job=job, fingerprint=fp, code=code, attempt=attempt,
                      input_hashes=inputs, started=time.time(), log=log.name)
        atomic_json(state, record)
        env = dict(os.environ, IGF_SPLIT="comp", IGF_AUTO_RESUME="1", IGF_WEIGHTS_ONLY="1",
                   IGF_INFERENCE_SEED="1234", IGF_W="8640", PYTHONIOENCODING="utf-8",
                   PYTHONDONTWRITEBYTECODE="1", HF_HUB_OFFLINE="1")
        if not job["gpu"]:
            env["CUDA_VISIBLE_DEVICES"] = ""
        cmd = [sys.executable, *job["cmd"][1:]] if job["cmd"][0] == "python" else job["cmd"]
        try:
            with log.open("x", encoding="utf-8") as file:
                subprocess.run(cmd, cwd=root, env=env, stdout=file, stderr=subprocess.STDOUT, check=True)
            if any(not path.is_file() or path.stat().st_size == 0 for path in outputs):
                raise ValueError("Command returned without all expected outputs")
            validate_output(job, root)
            record.update(status="complete", output_hashes=hashes(root, job["outputs"]))
        except BaseException as exc:
            record.update(status="failed", error=str(exc))
            raise
        finally:
            record["finished"] = time.time()
            atomic_json(state, record)
        print(f"Complete: {ident} ({log})")


def read_plan(path):
    jobs = [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    return validate_graph(jobs)


def verify_execution_source(root):
    for file in ("worker.py", "checks.py", "plan.py"):
        relative = f"cluster/mlspace/{file}"
        if digest(ROOT / relative) != digest(root / relative):
            raise ValueError(f"Run the worker from the staged copy. Sources differ: {relative}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("id")
    parser.add_argument("--root", type=Path, default=ROOT, help="Isolated project copy used for calculation")
    parser.add_argument("--retry", action="store_true", help="Resume this task after its previous attempt stopped")
    args = parser.parse_args()
    try:
        if args.root.resolve() != ROOT:
            verify_execution_source(args.root.resolve())
        by_id = read_plan(args.plan)
        if args.id not in by_id:
            raise ValueError(f"Job not in plan: {args.id}")
        run(by_id[args.id], root=args.root, by_id=by_id, retry=args.retry)
    except (ValueError, KeyError, OSError, subprocess.CalledProcessError) as exc:
        raise SystemExit(str(exc))


if __name__ == "__main__":
    main()
