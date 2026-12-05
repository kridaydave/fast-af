#!/usr/bin/env python3
"""CPU dry run of the two-T4 qualification harness and checker logic.

This is a LOGIC CHECK on synthetic numbers and a tiny real CPU model. It
measures no GPU, CUDA, T4 throughput, memory or model quality, and it does not
run the two-rank CUDA path. It exercises exactly four things the kit relies on:
buffered multiline log parsing, micro-batch selection from measured peak
allocation, killing a real worker tree that created its own session, and
checkpoint comparison on real CPU training plus deliberate drift.

Writes `.verify/d1-two-t4-dense/kit-dry-run.json`.
"""
from __future__ import annotations
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import select
import subprocess
import sys
import time
import traceback

import torch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.d1_two_t4.qualify import (continuity, select_micro, summarize_windows,
                                           MEMORY_MARGIN)
from scripts.check_d1_parallel import interruption_worker, kill_process_tree, training_rows
from scripts.train_diffusion import load_checkpoint, save_checkpoint

SOURCE = Path(__file__).resolve().parents[2]


def parsing_check():
    """One communicate() chunk can hold several records plus a warning."""
    chunks = ['{"step": 1, "masked_ce": 4}\n',
              '{"step": 2, "masked_ce": 3}\n{"step": 3, "masked_ce": 2}\nwarning\n',
              '{"params": 109137632}\n']
    steps = [row['step'] for row in training_rows(chunks)]
    assert steps == [1, 2, 3], steps
    return {'status': 'PASS', 'parsed_steps': steps}


def selection_check():
    """Selection follows measured peak allocation, not an inherited micro 8."""
    total = 15_000_000_000
    rows = [{'micro_batch': 16, 'status': 'PASS', 'peak_allocated_bytes': int(0.96 * total),
             'optimizer_step_skipped': False},
            {'micro_batch': 8, 'status': 'PASS', 'peak_allocated_bytes': int(0.60 * total),
             'optimizer_step_skipped': False},
            {'micro_batch': 4, 'status': 'NOT_TRIED_BUDGET'}]
    chosen = select_micro(rows, total)
    assert chosen['micro_batch'] == 8 and chosen['grad_accum'] == 8, chosen
    assert [row['micro_batch'] for row in chosen['rejected']] == [4, 16]
    skipped = [{'micro_batch': 8, 'status': 'PASS', 'peak_allocated_bytes': 1,
                'optimizer_step_skipped': True}]
    try:
        select_micro(skipped, total)
    except ValueError:
        pass
    else:
        raise AssertionError('selection accepted a skipped update')
    try:
        select_micro([{'micro_batch': 8, 'status': 'OOM'}], total)
    except ValueError:
        pass
    else:
        raise AssertionError('selection accepted an OOM screen')
    windows = [{'seconds': 2.0, 'consumed': 30000, 'processed': 20000, 'scored': 500,
                'skipped': 0, 'peak_allocated_per_rank': 3, 'peak_reserved_per_rank': 4},
               {'seconds': 4.0, 'consumed': 60000, 'processed': 50000, 'scored': 1000,
                'skipped': 0, 'peak_allocated_per_rank': 5, 'peak_reserved_per_rank': 6}]
    summary = summarize_windows(windows)
    assert abs(summary['processed_tokens_per_second'] - 70000 / 6) < 1e-9, summary
    assert summary['band'] == 'ABOVE_STOP_BELOW_GREEN_BAND', summary
    return {'status': 'PASS', 'selected_micro': chosen['micro_batch'],
            'margin': MEMORY_MARGIN, 'aggregate_processed_tokens_per_second':
                summary['processed_tokens_per_second']}


def kill_check(root):
    """A worker in its own session must die with the launcher's tree."""
    heartbeat = root / 'heartbeat'
    worker = ('from pathlib import Path\nimport time\np=Path(' + repr(str(heartbeat)) + ')\n'
              'p.write_text("ready")\nprint("worker-ready",flush=True)\n'
              'while True:\n p.write_text(str(time.time_ns()))\n time.sleep(.01)\n')
    parent = ('import subprocess,sys,time\nsubprocess.Popen([sys.executable,"-u","-c",'
              + repr(worker) + '],start_new_session=True)\ntime.sleep(30)\n')
    process = subprocess.Popen([sys.executable, '-u', '-c', parent], stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, text=True, start_new_session=True)
    try:
        assert process.stdout is not None
        ready, _, _ = select.select([process.stdout], [], [], 10)
        assert ready and process.stdout.readline().strip() == 'worker-ready'
        kill_process_tree(process.pid)
        process.communicate(timeout=5)
        assert process.returncode == -9, process.returncode
        before = heartbeat.read_text()
        time.sleep(.1)
        assert heartbeat.read_text() == before, 'worker survived the kill'
    finally:
        if process.poll() is None:
            kill_process_tree(process.pid)
            process.wait()
    return {'status': 'PASS', 'exit_code': process.returncode,
            'worker_session_separate': True, 'heartbeat_frozen': True}


def tiny_resume(root):
    """Real CPU training killed at update 4, restarted from checkpoint 3."""
    from tests.test_train_diffusion import make_bundle, tiny_d1
    bundle = make_bundle(root, shard_sequences=5)
    config = root / 'd1.json'
    config.write_text(json.dumps(asdict(tiny_d1())))
    worker = root / 'interrupt_worker.py'
    interruption_worker(worker, 4)
    base = [sys.executable, '-u', str(worker), '--bundle', str(bundle), '--profile', 'd1',
            '--d1-config', str(config), '--gdn-backend', 'chunk', '--d1-supervision',
            'all-blocks', '--steps', '6', '--warmup', '1', '--batch-size', '1',
            '--grad-accum', '1', '--checkpoint-every', '3', '--eval-every', '0']
    full = root / 'full'
    interrupted = root / 'interrupted'
    restarted = root / 'restarted'
    # Restart with the real trainer: the interruption worker always pauses at step 4.
    trainer = [str(SOURCE/'scripts'/'train_diffusion.py') if index == 2 else value
               for index, value in enumerate(base)]
    complete = subprocess.run(trainer + ['--out', str(full)], stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True, timeout=180, cwd=SOURCE,
                              check=True)
    full_rows = [row['step'] for row in training_rows([complete.stdout])]
    assert full_rows == [1, 2, 3, 4, 5, 6], full_rows
    process = subprocess.Popen(base + ['--out', str(interrupted)], stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, text=True, start_new_session=True)
    lines = []
    try:
        assert process.stdout is not None
        for line in process.stdout:
            lines.append(line)
            if line.startswith('{') and json.loads(line).get('step') == 4:
                kill_process_tree(process.pid)
                break
        rest, _ = process.communicate(timeout=30)
        lines.append(rest)
    finally:
        if process.poll() is None:
            kill_process_tree(process.pid)
            process.wait()
    assert process.returncode == -9, (process.returncode, ''.join(lines)[-3000:])
    interrupted_rows = [row['step'] for row in training_rows(lines)]
    assert interrupted_rows == [1, 2, 3, 4], interrupted_rows
    assert (interrupted / 'checkpoint-000003.pt').is_file()
    assert not (interrupted / 'checkpoint-000006.pt').exists()
    resumed = subprocess.run(trainer + ['--out', str(restarted), '--resume',
                                        str(interrupted / 'checkpoint-000003.pt')],
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                             check=True, timeout=120, cwd=SOURCE)
    restarted_rows = [row['step'] for row in training_rows([resumed.stdout])]
    assert restarted_rows == [4, 5, 6], restarted_rows
    sequences = {'full': full_rows, 'interrupted': interrupted_rows,
                 'restarted': restarted_rows}
    boundary = {'interrupted_last': 'checkpoint-000003.pt',
                'interrupted_completed_exists': False,
                'restarted_final': 'checkpoint-000006.pt'}
    left = load_checkpoint(full / 'checkpoint-000006.pt')
    right = load_checkpoint(restarted / 'checkpoint-000006.pt')
    report = continuity(left, right, sequences, boundary)
    assert report['status'] == 'PASS', (report['failed'], sequences)
    drift = {key: value for key, value in right.items()}
    drift['tokens_seen'] = right['tokens_seen'] + 1
    save_checkpoint(root / 'drifted-counts.pt', drift)
    drifted = continuity(left, load_checkpoint(root / 'drifted-counts.pt'), sequences, boundary)
    assert drifted['status'] == 'FAIL' and 'tokens_seen' in drifted['failed'], drifted['failed']
    rng = {key: value for key, value in right.items()}
    rng['rng'] = {key: (value.clone() if torch.is_tensor(value) else value)
                  for key, value in right['rng'].items()}
    rng['rng']['torch'][0] = int(rng['rng']['torch'][0]) ^ 1
    save_checkpoint(root / 'drifted-rng.pt', rng)
    rng_report = continuity(left, load_checkpoint(root / 'drifted-rng.pt'), sequences, boundary)
    assert rng_report['status'] == 'FAIL' and 'cpu_cuda_rng' in rng_report['failed'], rng_report
    return {'status': 'PASS', 'world_size': 1, 'device': 'cpu',
            'interrupted_steps': interrupted_rows, 'restarted_steps': restarted_rows,
            'tokens_seen': report['tokens_seen'], 'optimizer_steps': report['optimizer_steps'],
            'continuity_checks': report['checks'],
            'detected_drift': {'counts': drifted['failed'], 'rng': rng_report['failed']},
            'note': 'tiny CPU model; logic check only, not two-T4 resume evidence'}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path,
                        default=SOURCE/'.verify'/'d1-two-t4-dense'/'kit-dry-run.json')
    args = parser.parse_args(argv)
    started = time.monotonic()
    import tempfile
    report = {'schema': 'd1-two-t4-dry-run/v1', 'status': 'RUNNING',
              'scope': ('CPU logic check of parsing, micro-batch selection, kill-tree and '
                        'checkpoint comparison; no GPU, CUDA, T4, throughput or quality '
                        'measurement'),
              'python': sys.version.split()[0], 'torch': torch.__version__,
              'checks': {}}
    try:
        report['checks']['parsing'] = parsing_check()
        report['checks']['selection'] = selection_check()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            report['checks']['kill_tree'] = kill_check(root)
            report['checks']['tiny_resume'] = tiny_resume(root)
        report['status'] = 'PASS'
    except BaseException as error:
        report.update(status='FAIL', error=str(error))
        report['failure'] = traceback.format_exc()
        print(traceback.format_exc(), flush=True)
    finally:
        report['wall_seconds'] = time.monotonic() - started
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + '\n')
        print(json.dumps({'status': report['status'], 'out': str(args.out)}), flush=True)
    return 0 if report['status'] == 'PASS' else 1


if __name__ == '__main__':
    sys.exit(main())
