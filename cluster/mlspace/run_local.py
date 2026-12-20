"""Inspect or execute a job plan sequentially on this machine."""
import argparse
from pathlib import Path
import subprocess
import sys

from worker import ROOT, read_plan, read_state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--retry", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve()
    plan_path = args.plan.resolve()
    try:
        jobs = read_plan(plan_path)
    except (ValueError, KeyError, OSError) as exc:
        parser.error(str(exc))
    if not args.execute:
        for ident, job in jobs.items():
            state = read_state(root, ident) or {}
            dependencies = [dep for dep in job["deps"]
                            if (read_state(root, dep) or {}).get("status") != "complete"]
            print(f"{ident} [{state.get('status', 'pending')}]"
                  + (f" waiting for {len(dependencies)} dependencies" if dependencies else ""))
        return

    for ident in jobs:
        cmd = [sys.executable, str(root / "cluster/mlspace/worker.py"),
               str(plan_path), ident]
        if args.retry:
            cmd.append("--retry")
        subprocess.run(cmd, cwd=root, check=True)


if __name__ == "__main__":
    main()
