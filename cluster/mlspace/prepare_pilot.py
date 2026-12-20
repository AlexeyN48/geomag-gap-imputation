"""Package the first ML Space job without contacting the provider."""

import argparse
from copy import deepcopy
from io import BytesIO
import json
import os
from pathlib import Path, PurePosixPath
import shlex
import tarfile
from tempfile import TemporaryDirectory

from plan import CONFIG, ROOT, make_plan, validate_graph


TRAIN_ID = "train.moment_WNG_best_s1234"
PILOT_ID = TRAIN_ID + "_pilot"
PILOT_DIR = "cluster/mlspace/pilot"
PILOT_PLAN = f"{PILOT_DIR}/plan.jsonl"
PILOT_CONFIG = f"{PILOT_DIR}/moment_one_step.json"
DEFAULT_REMOTE = "/home/jovyan/geomag-pilot"
DEFAULT_IMAGE = "cr.ai.cloud.ru/aicloud-base-images/py3.12-torch2.8.0:0.0.42"
DEFAULT_INSTANCE = "a100.1gpu"


def build_pilot():
    original = validate_graph(make_plan())[TRAIN_ID]
    job = deepcopy(original)
    job["id"] = PILOT_ID
    job["inputs"][0] = PILOT_CONFIG
    job["outputs"] = [
        f"{PILOT_DIR}/output/{TRAIN_ID.removeprefix('train.')}.{ext}"
        for ext in ("pt", "json")
    ]
    job["cmd"][job["cmd"].index("--cfg") + 1] = PILOT_CONFIG
    job["cmd"][job["cmd"].index("--out") + 1] = job["outputs"][0]
    job["cmd"] += ["--every", "1", "--val-per-length", "1"]
    validate_graph([job])

    config = json.loads((ROOT / CONFIG).read_text(encoding="utf-8"))
    config["steps"] = 1
    return original, job, config


def code_paths():
    # Keep the source files that worker.code_signature() records.
    for folder in ("scripts", "cluster/mlspace"):
        yield from sorted((ROOT / folder).glob("*.py"))
    for name in (
        "PROTOCOL.md",
        "requirements.txt",
        "report/ijcai/build/csdi_validation.py",
        "analysis/csdi-padding-8h-20261101/analyze_geomag_events.py",
        "cluster/mlspace/run_pilot.sh",
    ):
        yield ROOT / name


def add_text(archive, path, text):
    data = text.encode("utf-8")
    info = tarfile.TarInfo(path)
    info.size = len(data)
    info.mode = 0o644
    archive.addfile(info, BytesIO(data))


def build_manifest(remote_root, image, instance_type, allocation_name, queue_name):
    if not remote_root.startswith(("/home/jovyan/", "/mnt/")) or ".." in PurePosixPath(remote_root).parts:
        raise ValueError("Choose a dedicated absolute path under /home/jovyan or a shared mount under /mnt")
    values = (remote_root, image, instance_type, allocation_name, queue_name)
    if any(value and ("\n" in value or "\r" in value) for value in values):
        raise ValueError("Job settings must fit on a single line")
    # The verified public example accepts a shell command in job.script.
    command = f"bash {shlex.quote(remote_root + '/cluster/mlspace/run_pilot.sh')}"
    policy = ["    internet_access: true"]
    if allocation_name:
        policy.append(f"    allocation_name: {json.dumps(allocation_name, ensure_ascii=False)}")
    if queue_name:
        policy.append(f"    queue_name: {json.dumps(queue_name, ensure_ascii=False)}")
    return "\n".join((
        "job:",
        '  description: "Geo_mag MOMENT Wingst F s1234 pilot (1 optimizer step)"',
        "  environment:",
        f"    image: {json.dumps(image)}",
        "  policy:",
        *policy,
        "  resource:",
        f"    instance_type: {json.dumps(instance_type)}",
        "    processes: 1",
        "    workers: 1",
        f"  script: {json.dumps(command, ensure_ascii=False)}",
        "  type: binary",
        "",
    ))


def package(output, manifest):
    archive_path, manifest_path = (output / name for name in ("geomag-pilot.tar", "geomag-pilot.yaml"))
    if archive_path.exists() or manifest_path.exists():
        raise FileExistsError("Use a new output directory to avoid replacing a previous pilot export")
    original, pilot, config = build_pilot()
    files = sorted({*code_paths(), *(ROOT / name for name in original["inputs"])})
    for path in files:
        if not path.is_file():
            raise FileNotFoundError(path)
        if not path.resolve().is_relative_to(ROOT):
            raise ValueError(f"Source outside the project: {path}")
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as temp:
        scratch = Path(temp)
        with tarfile.open(scratch / archive_path.name, "x", format=tarfile.PAX_FORMAT) as archive:
            for path in files:
                # Write regular files with archive paths relative to the project root.
                name = path.relative_to(ROOT).as_posix()
                info = tarfile.TarInfo(name)
                info.size = path.stat().st_size
                info.mode = 0o644
                with path.open("rb") as stream:
                    archive.addfile(info, stream)
            add_text(archive, PILOT_CONFIG, json.dumps(config, indent=2) + "\n")
            add_text(archive, PILOT_PLAN, json.dumps(pilot, ensure_ascii=False) + "\n")
        (scratch / manifest_path.name).write_text(manifest, encoding="utf-8", newline="\n")
        for path in (archive_path, manifest_path):
            # Same filesystem. Publish the completed file without overwriting.
            if os.name == "nt":
                (scratch / path.name).rename(path)
            else:
                os.link(scratch / path.name, path)
    return archive_path, manifest_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--remote-root", default=DEFAULT_REMOTE)
    parser.add_argument("--image", default=DEFAULT_IMAGE)
    parser.add_argument("--instance-type", default=DEFAULT_INSTANCE)
    parser.add_argument("--allocation-name")
    parser.add_argument("--queue-name")
    parser.add_argument("--manifest-only", action="store_true", help="Print YAML without rebuilding the tar")
    args = parser.parse_args()
    manifest = build_manifest(args.remote_root.rstrip("/"), args.image, args.instance_type,
                              args.allocation_name, args.queue_name)
    if args.manifest_only:
        print(manifest, end="")
        return
    if args.out is None:
        parser.error("--out is required when building the package")
    for path in package(args.out.resolve(), manifest):
        print(path)


if __name__ == "__main__":
    main()
