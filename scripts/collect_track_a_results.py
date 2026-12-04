#!/usr/bin/env python3
"""Collect the Track A probe reports into results_track_a.yaml, in the bench shape.

Each probe writes its own JSON under .verify/track-a/ with a frozen bar, a
measured block and a PASS/FAIL status. This turns those into the repository's
results shape without editing any number: every measured value is copied through,
and the entries are refused if a bar or a verdict is missing.

    python -m scripts.probe_kv_eviction --out .verify/track-a/kv-eviction.json
    python -m scripts.probe_cached_mask_skip --out .verify/track-a/cached-mask-skip.json
    python -m scripts.collect_track_a_results
"""
import argparse
import json
from pathlib import Path
import statistics
import sys

import torch
import yaml

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.track_a_probes import provenance, source_sha256

PROBES = ('kv-eviction', 'cached-mask-skip')
NOTES = [
    'Both probes ran on CPU at the probe_git_commit below; this file was collected at '
    'git_commit, whose only change is this record.', 
    'Both probes run a reduced-width 8-layer D1 hybrid with random weights on CPU FP32.',
    'These are parity/decode-equivalence results only: no CUDA, T4, throughput or '
    'model-quality claim, and random weights are not a trained-model result.',
    'A FAIL is a finished result; no bar in results was moved after a run.',
]


def load(directory: Path, name: str) -> dict:
    report = json.loads((directory / f'{name}.json').read_text())
    if report.get('status') not in ('PASS', 'FAIL'):
        raise ValueError(f'{name}: report carries no PASS/FAIL verdict')
    if 'frozen_bar' not in report or 'measured' not in report:
        raise ValueError(f'{name}: report is missing its frozen bar or measured block')
    return report


_DECODE_KEYS = ('seed', 'batch', 'steps', 'prompts', 'prompt_tokens',
                'generated_tokens_per_prompt', 'weights', 'decoder')


def entry(name: str, report: dict) -> dict:
    """One results entry: metadata, the frozen bar, and the measured numbers verbatim."""
    config = report['config']
    if 'model' in config:
        # The decode probe records its own model under 'model'; report that model's
        # dimensions, not the wider one the family shares.
        config = {**config['model'], **{k: config[k] for k in _DECODE_KEYS if k in config}}
    row = {'id': report['id'], 'backend': 'custom', 'repo': None,
           'note': f"{name} probe; random weights, no checkpoint",
           'weights': config.get('weights'), 'device': report['provenance']['device'],
           'dtype': report['provenance']['dtype'],
           'config': config, 'probe': {'status': report['status'],
                                       'frozen_bar': report['frozen_bar'],
                                       'measured': report['measured'],
                                       'scope': report['scope'],
                                       'frozen_source_sha256': report['frozen_source_sha256'],
                                       'elapsed_seconds': report['elapsed_seconds']}}
    if name == 'cached-mask-skip':
        rows = report['per_prompt']
        variant = [row['variant_ms'] for row in rows]
        baseline = [row['reference_ms'] for row in rows]
        row['speed'] = {
            'policy': 'cached-mask skip (exact round-skip)',
            'median_tps': round(1000.0 * report['config']['generated_tokens_per_prompt']
                                / statistics.median(variant), 3),
            'min_tps': round(1000.0 * report['config']['generated_tokens_per_prompt']
                             / max(variant), 3),
            'max_tps': round(1000.0 * report['config']['generated_tokens_per_prompt']
                             / min(variant), 3),
            'runs': len(rows),
            'tokens_per_run': [report['config']['generated_tokens_per_prompt']] * len(rows),
            'prompt_tokens': report['config']['prompt_tokens']}
        row['probe']['reference'] = {
            'policy': 'D1LM.generate reference decoder',
            'median_tps': round(1000.0 * report['config']['generated_tokens_per_prompt']
                                / statistics.median(baseline), 3),
            'median_ms_per_prompt': round(statistics.median(baseline), 1),
            'passes': report['measured']['reference_passes']}
    if name == 'kv-eviction':
        row['speed'] = None  # parity probe: no timed decode, so no TPS row
    return row


def collect(directory: Path) -> dict:
    reports = {name: load(directory, name) for name in PROBES}
    rows = [entry(name, reports[name]) for name in PROBES]
    return {
        'elapsed_seconds': round(sum(r['elapsed_seconds'] for r in reports.values()), 1),
        'provenance': {'git_commit': provenance(torch.device('cpu'))['git_commit'],
                       'probe_git_commit': reports['kv-eviction']['provenance']['git_commit'],
                       'torch': reports['kv-eviction']['provenance']['torch'],
                       'python': reports['kv-eviction']['provenance']['python'],
                       'gpu': None, 'cuda_version': None,
                       'collector_source_sha256': source_sha256('collect_track_a_results.py')},
        'common': {'prompt_len': reports['cached-mask-skip']['config']['prompt_tokens'],
                   'out_len': reports['cached-mask-skip']['config']['generated_tokens_per_prompt'],
                   'runs': reports['cached-mask-skip']['config']['prompts'],
                   'batch': 1, 'seed': reports['cached-mask-skip']['config']['seed'],
                   'dtype': 'float32', 'quant': None, 'humaneval': False, 'warmup': 0},
        'results': rows,
        'notes': NOTES,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dir', type=Path, default=Path('.verify/track-a'))
    parser.add_argument('--out', type=Path, default=Path('results_track_a.yaml'))
    args = parser.parse_args(argv)
    out = collect(args.dir)
    args.out.write_text(yaml.safe_dump(out, sort_keys=False))
    print(f"wrote {args.out}: " + ', '.join(f"{r['id']}={r['probe']['status']}"
                                           for r in out['results']))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
