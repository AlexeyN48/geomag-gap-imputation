"""Isolated ARS 2023 CSDI inference and paired diagnostics.

The actual loading and inference live in report/ijcai/build/csdi_validation.py.
This wrapper redirects its output, prevents accidental replacement and records a
small provenance/profile sidecar. No training or test-year path is available.
"""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
SEEDS = (1234, 2345, 3456, 4567, 5678)
LENGTHS = (5, 15, 60, 120, 240, 480, 720, 1000, 1440, 2160, 2880, 4320)


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run(a):
    if os.environ.get('IGF_SPLIT') != 'comp':
        raise SystemExit('Set IGF_SPLIT=comp')
    if a.samples < 1:
        raise SystemExit('--samples must be positive')
    if (a.lengths is None) != (a.windows is None):
        raise SystemExit('Pilot requires both --lengths and --windows; full requires neither')
    if a.lengths is not None:
        if len(set(a.lengths)) != len(a.lengths):
            raise SystemExit('Duplicate lengths are not supported')
        try:
            indices = [int(i) for i in a.windows.split(',')]
        except ValueError:
            raise SystemExit('--windows must be comma-separated indices')
        if not indices or len(set(indices)) != len(indices) or any(i < 0 or i >= 1024 for i in indices):
            raise SystemExit('--windows must contain distinct indices in 0..1023')
    output = Path(a.output).resolve()
    for protected in ('data', 'models', 'results', 'report'):
        if output.is_relative_to((ROOT / protected).resolve()):
            raise SystemExit(f'CSDI output must be separate from {protected}/')
    mode = 'pilot' if a.windows is not None else 'full'
    suffix = '_xyz' if a.input == 'XYZ' else ''
    name = f'csdi_best{suffix}_s{a.seed}_draws{a.samples}'
    checkpoint = ROOT / 'models' / 'comp' / 'seeds' / f'csdi_best{suffix}_s{a.seed}.pt'
    dump = output / mode / f'dump_{name}_ARS_comp_val.npz'
    sidecar = dump.with_suffix('.profile.json')
    if dump.exists() or sidecar.exists():
        raise SystemExit(f'Output already exists: {dump} (choose a new output directory)')
    if not checkpoint.is_file():
        raise SystemExit(f'Missing checkpoint: {checkpoint}')
    os.environ['IGF_INFERENCE_SEED'] = str(a.inference_seed)
    import torch
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    source = load_module('csdi_validation', ROOT / 'report/ijcai/build/csdi_validation.py')
    source.OUTPUT = output
    old_argv = sys.argv
    sys.argv = ['csdi_validation.py', '--input', a.input, '--seed', str(a.seed), '--samples', str(a.samples)]
    if a.lengths is not None:
        sys.argv += ['--lengths', *map(str, a.lengths), '--windows', a.windows]
    started = time.perf_counter()
    try:
        source.main()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
    finally:
        sys.argv = old_argv
    if not dump.is_file():
        raise RuntimeError(f'Inference did not produce {dump}')
    profile = dict(input=a.input, seed=a.seed, samples=a.samples, inference_seed=a.inference_seed,
                   split='ARS_comp_val', mode=mode, lengths=a.lengths or list(LENGTHS),
                   windows=a.windows, seconds=time.perf_counter()-started,
                   cuda_peak_allocated_bytes=(torch.cuda.max_memory_allocated() if torch.cuda.is_available() else None),
                   checkpoint=str(checkpoint.relative_to(ROOT)), checkpoint_sha256=sha256(checkpoint),
                   dump_sha256=sha256(dump),
                   median_rule='torch.median(dim=1): for even sample counts, lower middle order statistic')
    sidecar.write_text(json.dumps(profile, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(profile, indent=2))


def summarize(a):
    import numpy as np
    event = load_module('event_features', ROOT / 'analysis/csdi-padding-8h-20261101/analyze_geomag_events.py')
    one_path, many_path = Path(a.one), Path(a.many)
    profiles = [json.loads(p.with_suffix('.profile.json').read_text(encoding='utf-8')) for p in (one_path, many_path)]
    p1, p2 = profiles
    for k in ('input', 'seed', 'inference_seed', 'split', 'mode', 'lengths', 'windows', 'checkpoint_sha256'):
        if p1[k] != p2[k]:
            raise ValueError(f'Profiles differ: {k}')
    if p1['samples'] != 1 or p2['samples'] <= 1:
        raise ValueError('Expected one sample first, multiple samples second')
    for path, profile in zip((one_path, many_path), profiles):
        if sha256(path) != profile['dump_sha256']:
            raise ValueError(f'Dump digest mismatch: {path}')
    rows = []
    with np.load(one_path, allow_pickle=False) as x, np.load(many_path, allow_pickle=False) as y:
        for field in ('setname', 'lengths', 'margin', 'seed', 'inference_seed'):
            if not np.array_equal(x[field], y[field]):
                raise ValueError(f'Metadata mismatch: {field}')
        if str(x['setname']) != 'ARS_comp_val':
            raise ValueError('Only ARS 2023 component split is supported')
        lengths = tuple(int(i) for i in x['lengths'])
        if lengths != tuple(p1['lengths']) or (p1['mode'] == 'full' and lengths != LENGTHS):
            raise ValueError('Unexpected lengths')
        margin = int(x['margin'])
        for length in lengths:
            for field in ('true', 'win0', 'gap0', 'block', 'act'):
                if not np.array_equal(x[f'L{length}_{field}'], y[f'L{length}_{field}'], equal_nan=True):
                    raise ValueError(f'Paired windows differ: L{length}_{field}')
            true = x[f'L{length}_true']
            n = len(true)
            if (p1['mode'] == 'full' and n != 1024) or not np.all(x[f'L{length}_block'] // 100 == 2023):
                raise ValueError(f'Incomplete or wrong-year data: L{length}')
            ref = event.reference(true, margin, length)
            for label, z in (('one', x), ('many', y)):
                pred = z[f'L{length}_pred'][:, margin:margin+length].astype(float)
                if pred.shape != (n, length) or not np.isfinite(pred).all():
                    raise ValueError(f'Invalid predictions: {label}, L{length}')
                features = event.features(pred, ref)
                truth = ref['t']
                # The five-point edge metric uses the same definition as the
                # project's existing csdi_padding_experiment.py.
                first = np.abs(pred[:, :5] - truth[:, :5]).mean()
                last = np.abs(pred[:, -5:] - truth[:, -5:]).mean()
                row = dict(length=length, arm=label, samples=(p1 if label == 'one' else p2)['samples'],
                           windows=n, mae=float(features['mae'].mean()), edge5_mae=float((first+last)/2))
                if 'd5_mae' in features:
                    row['d5_mae'] = float(features['d5_mae'].mean())
                    row['d5_max_error'] = float(features['d5_max_error'].mean())
                rows.append(row)
    out = Path(a.output)
    if out.exists():
        raise SystemExit(f'Output exists: {out}')
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(profiles=profiles, paired_windows_verified=True, rows=rows), indent=2, allow_nan=False)+'\n', encoding='utf-8')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest='command', required=True)
    runp = sub.add_parser('run')
    runp.add_argument('--input', choices=('F', 'XYZ'), required=True)
    runp.add_argument('--seed', type=int, choices=SEEDS, required=True)
    runp.add_argument('--samples', type=int, required=True)
    runp.add_argument('--inference-seed', type=int, default=1234)
    runp.add_argument('--lengths', nargs='+', type=int, choices=LENGTHS)
    runp.add_argument('--windows')
    runp.add_argument('--output', required=True, help='Isolated output root')
    summary = sub.add_parser('summarize')
    summary.add_argument('--one', required=True)
    summary.add_argument('--many', required=True)
    summary.add_argument('--output', required=True)
    a = ap.parse_args()
    (run if a.command == 'run' else summarize)(a)


if __name__ == '__main__':
    main()
