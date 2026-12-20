"""Exercise submission dependencies and concurrency limits without a cloud account."""
import argparse
import json
from pathlib import Path

from checks import atomic_json
from worker import exclusive, fingerprint, read_plan


def simulate(jobs, path, gpu_limit, complete):
    path.parent.mkdir(parents=True, exist_ok=True)
    with exclusive(path.with_suffix(path.suffix + ".lock")):
        state = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        if set(state) - set(jobs):
            raise ValueError("Use a state file dedicated to this plan")
        for ident, record in state.items():
            if record["fingerprint"] != fingerprint(jobs[ident]):
                raise ValueError(f"Job changed: {ident}")
        for ident in complete:
            if state.get(ident, {}).get("status") not in ("active", "complete"):
                raise ValueError(f"Cannot complete an unscheduled job: {ident}")
            state[ident]["status"] = "complete"
        active_gpu = sum(1 for record in state.values()
                         if record["status"] == "active" and record["gpu"])
        for ident, job in jobs.items():
            if ident in state or any(state.get(dep, {}).get("status") != "complete" for dep in job["deps"]):
                continue
            if job["gpu"] and active_gpu >= gpu_limit:
                continue
            mark = fingerprint(job)
            state[ident] = dict(status="active", gpu=job["gpu"], fingerprint=mark,
                                provider_id=f"sim-{mark[:16]}")
            active_gpu += int(job["gpu"])
        atomic_json(path, state)
    return state


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("plan", type=Path)
    ap.add_argument("--state", required=True, type=Path)
    ap.add_argument("--gpu-limit", type=int, default=1)
    ap.add_argument("--complete", nargs="+", default=[])
    args = ap.parse_args()
    if args.gpu_limit < 1:
        ap.error("--gpu-limit must be positive")
    try:
        state = simulate(read_plan(args.plan), args.state, args.gpu_limit, args.complete)
    except ValueError as exc:
        ap.error(str(exc))
    active = [record for record in state.values() if record["status"] == "active"]
    print(f"Simulation only. Active: {len(active)}, GPU: {sum(r['gpu'] for r in active)}, "
          f"complete: {len(state) - len(active)}")


if __name__ == "__main__":
    main()
