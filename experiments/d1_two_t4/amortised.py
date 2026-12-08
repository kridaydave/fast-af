#!/usr/bin/env python3
"""Measure the amortised rate of the compiled D1 configuration as its own named run.

The frozen gate pools over a six-update window, and the compiled lever pays a
one-time compile inside that window. That makes the gate's number the right judge of
a steady-state claim and the wrong instrument for a lever whose whole benefit is
amortised: the same code measures 3.68x on timed compute and reports below the stop
because the window contains a cost a training run pays once.

This run is a **second, named configuration** with no threshold attached. It measures
`guard` and `compiled` over **18 timed updates** instead of six, so the one-time cost
is amortised over three times the work, and it reports:

- each condition's wall and steady-window rates with the update count they cover,
- the timed and untimed seconds, so the one-time cost stays visible rather than hidden
  inside a rate,
- the ratio between the two conditions, which is the lever's size, and
- `clears_stop: null` on every row: **no bar is attached to this configuration.** A bar
  needs a baseline for this recipe before it can have one, and choosing it is not this
  run's to do.

Caps are stated for this configuration and are not the frozen gate's: a 630 s phase per
timed condition, of which the probe's own 600 s wall ceiling takes 570 s after its
30 s boot allowance, and 420 s for the compile, inside a 2,400 s job budget. The
probe raises when its wall cap is reached, so the update count has to fit rather than
be truncated — which is what an 870 s wall cap into a 600 s ceiling got wrong. Thresholds, tolerance
and the six-update gate are untouched and are not reproduced here.
"""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.d1_two_t4.qualify import (SCHEMA, SOURCE, child, kill_process_tree,
                                           load_manifest, bundle_vocab)
from scripts.benchmark_d1_parallel import WALL_CAP_CEILING, validate_settings

CONFIGURATION = 'compiled-amortised/v1'
# 3 windows of 6 = 18 timed updates against the frozen gate's 6. Not 24: the bounded
# probe's own wall ceiling is 600 s and it RAISES when it is reached, so a 24-update
# guard pass at the measured ~25.7 s/update would abort the phase rather than report
# 24. 18 keeps ~110 s of margin on the slower condition and still amortises the
# one-time compile over three times the gate's work.
TIMED_UPDATES = 18
# Built from TIMED_UPDATES, never typed out: a note that says "24" beside a
# `timed_updates` field of 18 is the record contradicting itself in the same file.
NOTE = ('named configuration with no threshold attached: it measures how the compiled '
        f'lever amortises over {TIMED_UPDATES} timed updates, and it is not the '
        'frozen six-update gate')
PHASE_CAPS = {'hardware': 60, 'compile': 420, 'guard': 630, 'compiled': 630}
JOB_CAP = 2400
WARMUP_UPDATES = 1
WINDOWS = 3
UPDATES_PER_WINDOW = 6


def wall_cap_for(phase_cap):
    """The probe's wall budget never exceeds its own ceiling, whatever our phase cap is."""
    return min(phase_cap - 30, WALL_CAP_CEILING)


def phase(out, rows, name, argv, cap, started, extra_env=None):
    """Run one bounded child and retain its log even when it is killed."""
    remaining = JOB_CAP - (time.monotonic() - started)
    if remaining < cap:
        rows.append({'phase': name, 'status': 'NOT_TRIED_BUDGET', 'remaining_seconds': remaining})
        (out/'phases.json').write_text(json.dumps(rows, indent=2) + '\n')
        return 125
    env = dict(os.environ, CUBLAS_WORKSPACE_CONFIG=':4096:8', OMP_NUM_THREADS='1',
               **(extra_env or {}))
    begin = time.monotonic()
    with (out/f'{name}.log').open('w') as log:
        proc = subprocess.Popen([sys.executable, '-u', *argv], stdout=log,
                                stderr=subprocess.STDOUT, cwd=SOURCE,
                                start_new_session=True, env=env)
        try:
            code = proc.wait(timeout=cap)
        except subprocess.TimeoutExpired:
            kill_process_tree(proc.pid)
            code = 124
        except BaseException:
            kill_process_tree(proc.pid)
            raise
    row = {'phase': name, 'status': 'PASS' if code == 0 else 'FAIL', 'exit_code': code,
           'seconds': time.monotonic() - begin, 'cap_seconds': cap}
    rows.append(row)
    (out/'phases.json').write_text(json.dumps(rows, indent=2) + '\n')
    print(json.dumps(row), flush=True)
    return code


def condition_arguments(bundle, path, micro, backend, cap, extra, reference=False):
    """The exact argv one condition runs with, built in one place so it can be validated."""
    argv = [str(SOURCE/'scripts'/'benchmark_d1_parallel.py'),
            '--bundle', str(bundle), '--world-size', '1', '--micro', str(micro),
            '--backend', backend, '--fused', '--supervision', 'all-blocks',
            '--warmup', str(WARMUP_UPDATES), '--windows', str(WINDOWS),
            '--window-updates', str(UPDATES_PER_WINDOW),
            '--out', str(path), '--wall-cap', str(wall_cap_for(cap)), *extra]
    if reference:
        argv.append('--reference-device')
    validate_settings(world_size=1, micro=micro, warmup=WARMUP_UPDATES,
                      window_updates=UPDATES_PER_WINDOW, windows=WINDOWS,
                      wall_cap=wall_cap_for(cap), mode='uniform',
                      supervision='all-blocks', staging='guarded', compile_mode='default')
    return argv


def diagnostics_row(first_path, trace_path, trace_code, again_path, again_code):
    """Where the compiled warmup's seconds go, and whether a second process pays them again.

    Read from three artifacts, each written by its own process: the compiled condition, the
    same condition with the warmup profiled, and the same condition run a second time against
    the cache the first one left. Nothing here feeds a rate.
    """
    row = {'first_process': None, 'second_process': None, 'trace': None,
           'timed_windows_added_cache_entries': None, 'timed_windows_dynamo_changes': None}
    first_path = Path(first_path)
    if first_path.exists():
        first = json.loads(first_path.read_text())
        windows = first.get('windows', [])
        row['first_process'] = {
            'warmup_seconds': first.get('warmup_seconds'),
            'fx_cache_added_by_warmup': (first.get('fx_cache') or {}).get('added_by_warmup'),
            'timed_seconds': sum(window['seconds'] for window in windows),
            'windows': [{'window': window['window'],
                         'fx_cache_added_in_window': window.get('fx_cache_added_in_window'),
                         'dynamo_in_window': window.get('dynamo_in_window')}
                        for window in windows]}
        row['timed_windows_added_cache_entries'] = sum(
            window.get('fx_cache_added_in_window') or 0 for window in windows)
        row['timed_windows_dynamo_changes'] = sum(
            len(window.get('dynamo_in_window') or {}) for window in windows)
    again_path = Path(again_path)
    if again_code == 0 and again_path.exists():
        again = json.loads(again_path.read_text())
        row['second_process'] = {
            'warmup_seconds': again.get('warmup_seconds'),
            'fx_cache_added_by_warmup': (again.get('fx_cache') or {}).get('added_by_warmup'),
            'timed_seconds': sum(window['seconds'] for window in again.get('windows', []))}
    trace_path = Path(trace_path)
    if trace_code == 0 and trace_path.exists():
        trace = json.loads(trace_path.read_text()).get('warmup_trace')
        if trace is not None:
            row['trace'] = trace
    return row


def attribute_warmup(out, phases, bundle, micro, backend, reference, started, env):
    """Run both diagnostics in their own processes, after a measurement that has landed."""
    out = Path(out)
    compiled = ['--staging', 'guarded', '--compile', '--compile-mode', 'default']
    trace_path = out/'warmup-trace.json'
    again_path = out/'compiled-again.json'
    for stale in (trace_path, again_path):
        stale.unlink(missing_ok=True)
    trace_argv = condition_arguments(bundle, trace_path, micro, backend, PHASE_CAPS['compiled'],
                                     compiled + ['--trace-warmup'], reference)
    trace_code = phase(out, phases, 'warmup-trace', trace_argv, PHASE_CAPS['compiled'], started, env)
    again_argv = condition_arguments(bundle, again_path, micro, backend, PHASE_CAPS['compiled'],
                                     compiled, reference)
    again_code = phase(out, phases, 'compiled-again', again_argv, PHASE_CAPS['compiled'], started, env)
    return diagnostics_row(out/'compiled.json', trace_path, trace_code, again_path, again_code)


def condition_row(name, benchmark, seconds_including_untimed):
    """One condition's both poolings, its update count, and its lever ratio inputs."""
    windows = benchmark['windows']
    timed = benchmark.get('timed_seconds') or sum(w['seconds'] for w in windows)
    processed = sum(w['processed'] for w in windows)
    warmup = benchmark.get('warmup_seconds') or 0.0
    steady = (sum(w['processed']/w['seconds'] for w in windows) / len(windows))
    row = {
        'name': name, 'status': 'PASS', 'timed_updates': len(windows) * UPDATES_PER_WINDOW,
        'processed_tokens': processed,
        'timed_seconds': timed, 'warmup_seconds': warmup,
        'untimed_seconds': seconds_including_untimed - timed - warmup,
        'processed_input_tokens_per_second_wall': processed / timed,
        'processed_input_tokens_per_second_steady_windows': steady,
        'peak_allocated_bytes_per_device': max(w['peak_allocated_per_rank'] for w in windows),
        'peak_reserved_bytes_per_device': max(w['peak_reserved_per_rank'] for w in windows),
        'timed_seconds_per_update': timed / (len(windows) * UPDATES_PER_WINDOW),
        'clears_stop': None,
        'gate_verdict': 'named configuration: no threshold attached',
        'updates': [{'window': w['window'], 'seconds': u.get('seconds'),
                     'window_seconds': w['seconds'],
                     'stage_seconds': u.get('stage_seconds'),
                     'compute_seconds': u.get('compute_seconds'),
                     'step_seconds': u.get('step_seconds')}
                    for w in windows for u in w.get('updates', [])],
        'fx_cache': benchmark.get('fx_cache'),
    }
    return row


def run(bundle, out, micro, backend, reference=False):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    rows, phases = [], []
    result = {'schema': SCHEMA, 'configuration': CONFIGURATION, 'status': 'RUNNING',
              'timed_updates': TIMED_UPDATES, 'warmup_updates': WARMUP_UPDATES,
              'thresholds': None,
              'note': NOTE}
    cache = out/'inductor-cache'
    cache.mkdir(parents=True, exist_ok=True)
    env = {'TORCHINDUCTOR_FX_GRAPH_CACHE': '1', 'TORCHINDUCTOR_CACHE_DIR': str(cache)}
    try:
        meta = load_manifest(bundle, verify_hashes=True)
        if meta['seq_len'] != 1024 or bundle_vocab(bundle) != 32000:
            raise ValueError('amortised run requires context 1024 and the 32000-token vocabulary')
        result['bundle'] = {'verified_hashes': True, 'seq_len': meta['seq_len'], 'vocab': 32000}
        common = ['-m', 'experiments.d1_two_t4.qualify', '--phase', 'hardware', '--out', str(out)]
        phase(out, phases, 'hardware', common, PHASE_CAPS['hardware'], started)
        hardware = json.loads((out/'hardware.json').read_text())
        result['device'] = {'names': [d['name'] for d in hardware['devices']],
                            'capabilities': [list(d['capability']) for d in hardware['devices']],
                            't4': all(d['name'] == 'Tesla T4' and tuple(d['capability']) == (7, 5)
                                      for d in hardware['devices'])}
        if not result['device']['t4'] and not reference:
            raise RuntimeError(f"device is {result['device']['names'][0]}, not a Tesla T4")
        if backend is None:
            backend = 'chunk-tc' if hardware.get('tensorcore_bmm') else 'chunk'
        conditions = []
        for name, extra, cap, phase_env in (
                ('guard', ['--staging', 'guarded'], PHASE_CAPS['guard'], None),
                ('compiled', ['--staging', 'guarded', '--compile', '--compile-mode', 'default'],
                 PHASE_CAPS['compiled'], env)):
            if name == 'compiled':
                # Pay Inductor in its own bounded phase first, into the same cache directory
                # the timed process then reads.
                compile_argv = [str(SOURCE/'scripts'/'benchmark_d1_parallel.py'),
                                '--bundle', str(bundle), '--out', str(out/'compile-compiled.json'),
                                '--world-size', '1', '--micro', str(micro), '--backend', backend,
                                '--fused', '--supervision', 'all-blocks', '--staging', 'guarded',
                                '--compile-only', '--compile-mode', 'default']
                if reference:
                    compile_argv.append('--reference-device')
                code = phase(out, phases, 'compile-compiled', compile_argv,
                             PHASE_CAPS['compile'], started, env)
                if code != 0:
                    conditions.append({'name': 'compiled', 'status': 'COMPILE_FAILED',
                                       'exit_code': code,
                                       'reason': 'the compile phase did not finish inside its '
                                                 '420 s budget; nothing was extended'})
                    break
            path = out/f'{name}.json'
            path.unlink(missing_ok=True)
            argv = condition_arguments(bundle, path, micro, backend, cap, extra, reference)
            begin = time.monotonic()
            code = phase(out, phases, name, argv, cap, started, phase_env)
            elapsed = time.monotonic() - begin
            if code != 0 or not path.exists():
                conditions.append({'name': name, 'status': 'NOT_TRIED_BUDGET' if code == 125
                                   else 'FAIL', 'exit_code': code})
                break
            conditions.append(condition_row(name, json.loads(path.read_text()), elapsed))
        result['conditions'] = conditions
        if (len(conditions) == 2 and conditions[0]['status'] == 'PASS'
                and conditions[1]['status'] == 'PASS'):
            guard, compiled = conditions
            per_update = guard['timed_seconds_per_update'] / compiled['timed_seconds_per_update']
            steady = (compiled['processed_input_tokens_per_second_steady_windows']
                      / guard['processed_input_tokens_per_second_steady_windows'])
            result['lever'] = {'timed_seconds_per_update_guard': guard['timed_seconds_per_update'],
                               'timed_seconds_per_update_compiled': compiled['timed_seconds_per_update'],
                               'speedup_timed_per_update': per_update,
                               'speedup_steady_windows': steady,
                               'peak_ratio': (compiled['peak_allocated_bytes_per_device']
                                              / guard['peak_allocated_bytes_per_device'])}
            result['status'] = 'MEASURED'
            # TBE-203: only after a measurement has landed, and in their own processes,
            # so the timed configuration above is unchanged and nothing here can void it.
            try:
                result['diagnostics'] = attribute_warmup(out, phases, bundle, micro, backend,
                                                         reference, started, env)
            except BaseException as error:
                result['diagnostics'] = {'status': f'{type(error).__name__}: {error}'[:500]}
        elif any(row['status'] != 'PASS' for row in conditions):
            result['status'] = conditions[-1]['status']
        else:
            result['status'] = 'PARTIAL'
    except BaseException as error:
        import traceback
        result.update(status='FAIL', error=str(error), failure=type(error).__name__)
        (out/'failure.txt').write_text(traceback.format_exc())
        print(traceback.format_exc(), flush=True)
    finally:
        result['wall_seconds'] = time.monotonic() - started
        result['phases'] = phases
        (out/'amortised.json').write_text(json.dumps(result, indent=2) + '\n')
        print('AMORTISED:', json.dumps({k: result.get(k) for k in
                                        ('status', 'timed_updates', 'lever')}, sort_keys=True),
              flush=True)
        print('EVIDENCE JSON:', out/'amortised.json', flush=True)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--micro', type=int, default=2)
    parser.add_argument('--backend', choices=('chunk', 'chunk-tc'), default=None)
    parser.add_argument('--reference-device', action='store_true',
                        help='record a non-T4 host as a separate configuration; nothing here '
                             'clears the frozen 6,000 T4 stop either way')
    args = parser.parse_args(argv)
    result = run(args.bundle, args.out, args.micro, args.backend, args.reference_device)
    return 0 if result['status'] == 'MEASURED' else 1


if __name__ == '__main__':
    raise SystemExit(main())
