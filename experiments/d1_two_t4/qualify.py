#!/usr/bin/env python3
"""Bounded dense D1 GPU qualification for one Colab (or Kaggle) session.

The controller verifies the bundle hashes, measures the peak allocation of
dense all-block training at each candidate global micro-batch, selects the
largest micro-batch that keeps the existing 85% device-memory margin, kills
the real worker tree after update 4, restarts from checkpoint 3, and requires
exact continuation of update/checkpoint boundaries, token counters, optimizer
steps and RNG. Only then does it time the configuration.

The primary runtime is a single Colab T4 through the Colab CLI; `--world-size 2`
runs the documented one-process-per-T4 option under torchrun. Every GPU number
this writes is MEASURED by this run on the hardware it actually saw. Nothing
here is pretraining: the attempt is capped at 1,200 provider seconds and 1,100
internal seconds. The CPU dry run exercises the same checker logic against a
tiny model and is a logic check, never a throughput result.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import select
import shutil
import subprocess
import sys
import time
import traceback
import zipfile

import torch
from torch.optim.lr_scheduler import LambdaLR

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.check_d1_parallel import interruption_worker, kill_process_tree, training_rows
from scripts.check_gdn_t4 import comparison
from scripts.distributed_training import DistributedTraining
from scripts.train_diffusion import (TrainConfig, ShardLoader, all_blocks_diffusion_mask,
    build_model, build_optimizer, optimizer_step, load_manifest, bundle_vocab,
    bundle_provenance, d1_training_execution, load_checkpoint, git_commit)

SOURCE = Path(__file__).resolve().parents[2]
SCHEMA = 'd1-dense-qualification/v1'
CANDIDATES = {1: (8, 4, 2, 1), 2: (16, 8, 4, 2)}
GLOBAL_BATCH = 64
STOP_PROCESSED_TOKENS_PER_SECOND = 6000.0
GREEN_BAND_PROCESSED_TOKENS_PER_SECOND = 13000.0
MEMORY_MARGIN = 0.85
T4_NAME = 'Tesla T4'
T4_CAPABILITY = (7, 5)
LONG_SESSION_SECONDS = 1800.0
GATE_RULE = ('aggregate over wall_seconds below 1800 s; at or above 1800 s the steady-window mean is the gate and its untimed overhead is stated')
JOB_CAP_SECONDS = 1100.0
# The gate's measured record (docs/T4_QUALIFICATION.md, 2026-12-04, one Colab T4,
# synthetic fixture): the number every candidate reports its delta against. It is
# that record's own value and is never recomputed, replaced or re-baselined here.
RECORD_PROCESSED_TOKENS_PER_SECOND = 5171.927727988421
# Pure-overhead candidates, in measurement order, each timed by the frozen recipe
# in its own process: the shipped guarded staging reproduces the record, `fast`
# is the same ids, masks and counts with fewer host synchronizes, `alloc` is the
# guarded path under the expandable-segments allocator. None changes the model,
# objective, corpus, tokenizer, global batch or micro-batch.
THROUGHPUT_CANDIDATES = (
    # `compiled` is the compute lever: 99.66% of a timed update is compute, and
    # Inductor reorders reductions, so its numerics are a changed configuration
    # that needs its own requalification - never bit-identical, and the accepted
    # tolerance is stated in docs/T4_OVERHEAD_ATTRIBUTION.md before the run.
    {'name': 'compiled', 'staging': 'guarded', 'compile': True, 'allocator': None,
     'profile': True},
    {'name': 'prefetch', 'staging': 'prefetch', 'compile': False, 'allocator': None,
     'profile': False},
    # Control, never a candidate: one staged update reused for every window, so it
    # trains on the same 131,072 tokens six times. That measures a different
    # workload, not this one faster; its rate is never a throughput result.
    {'name': 'prebuilt-repeated', 'staging': 'prebuilt', 'compile': False,
     'allocator': None, 'profile': False, 'candidate': False})
# The batch this session runs, fixed before dispatch. `prefetch` is not in it: it
# measured a zero (+18.48 processed/s, +0.36% of wall, stage 0.0584 s against
# 0.0259 s) and is not tuned further. `prebuilt-repeated` is not in it: it is a
# control for a question this batch does not ask.
THROUGHPUT_BATCH = ('compiled',)
# The baseline the candidates are compared against: today's shipped path.
BASELINE_CANDIDATE = 'guard'
BASELINE_SPEC = {'name': 'guard', 'staging': 'guarded', 'compile': False, 'allocator': None,
                 'profile': True}
# The gate verdict stays on the shipped training path until a candidate is
# measured and promoted; every candidate still reports its own verdict.
DEFAULT_CANDIDATE = 'guard'
PHASE_CAPS = {'hardware': 60, 'screen': 100, 'resume': 480, 'throughput': 300,
              # Its own cap, stated before the run: a compiling candidate pays
              # Inductor here, through the FX graph cache, instead of inside the
              # throughput cap that also covers load, warmup and three windows.
              # Not extended mid-run: a compile that does not finish records
              # NOT_TRIED_BUDGET.
              'compile': 420}
RESUME_STEPS, RESUME_WARMUP, RESUME_KILL_AFTER, RESUME_CHECKPOINT_EVERY = 6, 2, 4, 3
SCREEN_UPDATES = 2


def filehash(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def select_micro(rows, total_memory, world_size=1, margin=MEMORY_MARGIN):
    """Pick the largest measured micro-batch that keeps the device-memory margin.

    `rows` hold measured screens. A row is usable only when it passed, applied a
    successful update and measured peak allocation under `margin * total_memory`.
    """
    usable = [row for row in rows
              if row.get('status') == 'PASS' and not row.get('optimizer_step_skipped')
              and row.get('finite', True)
              and row['peak_allocated_bytes'] < margin * total_memory]
    if not usable:
        raise ValueError('no measured micro-batch fits the 85% device-memory margin')
    chosen = max(usable, key=lambda row: row['micro_batch'])
    measured = sorted(row['micro_batch'] for row in rows if row.get('status') == 'PASS')
    rejected = sorted(({'micro_batch': row['micro_batch'], 'status': row.get('status'),
                        'peak_allocated_bytes': row.get('peak_allocated_bytes'),
                        'optimizer_step_skipped': bool(row.get('optimizer_step_skipped'))}
                       for row in rows if row is not chosen),
                      key=lambda row: row['micro_batch'])
    return {
        'micro_batch': chosen['micro_batch'],
        'grad_accum': GLOBAL_BATCH // chosen['micro_batch'],
        'per_device_micro': chosen['micro_batch'] // world_size,
        'world_size': world_size, 'global_batch': GLOBAL_BATCH,
        'peak_allocated_bytes': chosen['peak_allocated_bytes'],
        'peak_reserved_bytes': chosen.get('peak_reserved_bytes'),
        'memory_margin': margin, 'margin_bytes': int(margin * total_memory),
        'device_total_memory_bytes': int(total_memory),
        'measured_micro_batches': measured, 'rejected': rejected,
        'source': 'auto (85% of measured peak allocation per device)',
        'reason': (f'micro {chosen["micro_batch"]} measured peak '
                   f'{chosen["peak_allocated_bytes"]} B < margin '
                   f'{int(margin * total_memory)} B; larger candidates were rejected '
                   'or not measured'),
    }


def rng_state_equal(left, right):
    """Compare a Torch RNG state: a tensor, None, or a list of per-device tensors."""
    if left is None or right is None:
        return left is None and right is None
    if torch.is_tensor(left) or torch.is_tensor(right):
        return torch.is_tensor(left) and torch.is_tensor(right) and torch.equal(left, right)
    if len(left) != len(right):
        return False
    return all(torch.is_tensor(a) and torch.is_tensor(b) and torch.equal(a, b)
               for a, b in zip(left, right))


def continuity(full, restarted, sequences=None, boundary=None, expected_sequences=None,
               expected_boundary=None, world_size=1):
    """Compare two checkpoint payloads for exact continuation.

    Counters, optimizer steps, loader/scheduler/scaler state, update and
    checkpoint boundaries and RNG must match exactly. Model weights and
    optimizer tensors use the repository's 0.003 relative L2 / 1e-5 absolute
    tolerance, the same bounds the existing dense resume check applies.
    """
    expected_sequences = expected_sequences or {
        'full': list(range(1, RESUME_STEPS + 1)),
        'interrupted': list(range(1, RESUME_KILL_AFTER + 1)),
        'restarted': list(range(RESUME_KILL_AFTER, RESUME_STEPS + 1))}
    expected_boundary = expected_boundary or {
        'interrupted_last': f'checkpoint-{RESUME_CHECKPOINT_EVERY:06d}.pt',
        'interrupted_completed_exists': False,
        'restarted_final': f'checkpoint-{RESUME_STEPS:06d}.pt'}
    checks = {}
    for key in ('step', 'tokens_seen', 'tokens_processed', 'tokens_scored'):
        checks[key] = full[key] == restarted[key]
    checks['optimizer_steps'] = (full['scheduler']['last_epoch']
                                 == restarted['scheduler']['last_epoch'])
    checks['loader'] = full['loader'] == restarted['loader']
    checks['scheduler'] = full['scheduler'] == restarted['scheduler']
    checks['scaler'] = full['scaler'] == restarted['scaler']
    if 'distributed' in full and 'distributed' in restarted:
        checks['corruption_rng'] = torch.equal(full['corruption_rng'],
                                               restarted['corruption_rng'])
        checks['cpu_cuda_rng'] = all(
            torch.equal(a['cpu'], b['cpu']) and torch.equal(a['cuda'], b['cuda'])
            for a, b in zip(full['distributed']['ranks'], restarted['distributed']['ranks']))
    else:
        # The CPU dry run saves one rank, without a separate corruption generator.
        checks['corruption_rng'] = ('corruption_rng' not in full
                                    and 'corruption_rng' not in restarted)
        checks['cpu_cuda_rng'] = (rng_state_equal(full['rng'].get('torch'),
                                                  restarted['rng'].get('torch'))
                                  and rng_state_equal(full['rng'].get('cuda'),
                                                      restarted['rng'].get('cuda')))
    checks['update_sequences'] = sequences is None or (
        {name: list(steps) for name, steps in sequences.items()} == expected_sequences)
    checks['checkpoint_boundary'] = boundary is None or boundary == expected_boundary
    weights, weight_ok = {}, True
    for name, value in full['model'].items():
        try:
            weights[name] = comparison(value, restarted['model'][name], 0.003, 1e-5, name)
        except AssertionError as error:
            weights[name], weight_ok = {'error': str(error)}, False
    optimizer_max, optimizer_ok = 0.0, True
    for index, state in full['optimizer']['state'].items():
        for key, value in state.items():
            try:
                metric = comparison(value, restarted['optimizer']['state'][index][key],
                                    0.003, 1e-5, f'optimizer {index} {key}')
                optimizer_max = max(optimizer_max, metric['max_abs'])
            except AssertionError:
                optimizer_ok = False
    checks['model_weights'] = weight_ok
    checks['optimizer_state'] = optimizer_ok
    failed = sorted(name for name, ok in checks.items() if not ok)
    return {'status': 'PASS' if not failed else 'FAIL', 'failed': failed, 'checks': checks,
            'world_size': world_size, 'step': int(full['step']),
            'tokens_seen': int(full['tokens_seen']),
            'tokens_processed': int(full['tokens_processed']),
            'tokens_scored': int(full['tokens_scored']),
            'optimizer_steps': int(full['scheduler']['last_epoch']),
            'rng_equal': bool(checks['corruption_rng'] and checks['cpu_cuda_rng']),
            'weight_metrics': weights, 'optimizer_max_abs_error': optimizer_max,
            'update_sequences': sequences, 'checkpoint_boundary': boundary}


def assert_continuity(report):
    if report['status'] != 'PASS':
        raise ValueError(f"resume continuity failed: {report['failed']}")


def band_for(processed_tokens_per_second):
    if processed_tokens_per_second >= GREEN_BAND_PROCESSED_TOKENS_PER_SECOND:
        return 'GREEN_BAND'
    if processed_tokens_per_second >= STOP_PROCESSED_TOKENS_PER_SECOND:
        return 'ABOVE_STOP_BELOW_GREEN_BAND'
    return 'BELOW_STOP_THRESHOLD'


def summarize_windows(windows, wall_seconds=None, warmup_seconds=None):
    """Report both poolings and gate on the protocol's frozen choice.

    The gate is the aggregate over `wall_seconds` for sessions under 1,800 s,
    because a short screen is mostly untimed overhead and the threshold is a
    session property. At or above 1,800 s the steady-window mean is the gate.
    Both rates are always reported, each labelled, because they can disagree.
    """
    totals = {key: sum(window[key] for window in windows)
              for key in ('consumed', 'processed', 'scored', 'skipped')}
    timed = sum(window['seconds'] for window in windows)
    steady = {f'{key}_tokens_per_second': totals[key] / timed
              for key in ('consumed', 'processed', 'scored')}
    wall = ({f'{key}_tokens_per_second': totals[key] / wall_seconds
             for key in ('consumed', 'processed', 'scored')} if wall_seconds else None)
    duration = ('short' if wall_seconds is None or wall_seconds < LONG_SESSION_SECONDS
                else 'long')
    gate = steady if duration == 'long' or wall is None else wall
    pooling = 'timed_windows' if duration == 'long' or wall is None else 'wall_seconds'
    rates = {'processed_tokens_per_second': gate['processed_tokens_per_second'],
             'consumed_tokens_per_second': gate['consumed_tokens_per_second'],
             'scored_tokens_per_second': gate['scored_tokens_per_second']}
    return {'pooling': pooling, 'duration': duration, 'gate_rule': GATE_RULE,
            'seconds': timed, 'timed_seconds': timed,
            'wall_seconds': wall_seconds, 'warmup_seconds': warmup_seconds,
            'untimed_seconds': (wall_seconds - timed if wall_seconds is not None else None),
            **totals, **rates,
            'band': band_for(gate['processed_tokens_per_second']),
            'bands': {'steady_windows': band_for(steady['processed_tokens_per_second']),
                      'wall': (band_for(wall['processed_tokens_per_second'])
                               if wall else None)},
            'steady_windows': steady, 'wall': wall,
            'processed_tokens_per_second_thresholds': {
                'stop': STOP_PROCESSED_TOKENS_PER_SECOND,
                'green_band': GREEN_BAND_PROCESSED_TOKENS_PER_SECOND},
            'peak_allocated_bytes': max(window['peak_allocated_per_rank'] for window in windows),
            'peak_reserved_bytes': max(window['peak_reserved_per_rank'] for window in windows),
            'windows': len(windows)}


def hardware(out, reference=False):
    """Probe the runtime in a child so the controller holds no CUDA context."""
    devices = [{'name': torch.cuda.get_device_name(i),
                'capability': torch.cuda.get_device_capability(i),
                'total_memory': torch.cuda.get_device_properties(i).total_memory}
               for i in range(torch.cuda.device_count())]
    report = {'torch': torch.__version__, 'cuda': torch.version.cuda, 'devices': devices,
              'nvidia_smi': subprocess.run(['nvidia-smi'], capture_output=True, text=True).stdout,
              'topology': subprocess.run(['nvidia-smi', 'topo', '-m'], capture_output=True,
                                         text=True).stdout}
    try:
        a = torch.randn(1, 8, 8, device='cuda', dtype=torch.float16)
        torch.bmm(a, a, out_dtype=torch.float32)
        del a
        torch.cuda.empty_cache()
        report['tensorcore_bmm'] = True
    except (TypeError, RuntimeError) as error:
        report['tensorcore_bmm'] = False
        report['tensorcore_bmm_error'] = str(error)
    out.write_text(json.dumps(report, indent=2) + '\n')
    assert devices, report
    if not reference and not all(d['name'] == T4_NAME and tuple(d['capability']) == T4_CAPABILITY
                                 for d in devices):
        raise ValueError(
            f'measured device is {devices[0]["name"]} {tuple(devices[0]["capability"])}, '
            f'not a {T4_NAME} {T4_CAPABILITY}; the frozen 6,000 stop is a T4 number. '
            'Re-run with --reference-device to record this host as a separate configuration.')
    print(json.dumps({'hardware': report}), flush=True)


def screen(bundle, out, micro, backend, world_size, reference=False):
    """Two bounded dense updates at one candidate global micro-batch.

    A single update under-reports the peak because the first backward holds
    only one micro-batch of activations at a time. Two updates expose the
    steady allocation the timed windows will use.
    """
    if micro not in CANDIDATES[world_size] or GLOBAL_BATCH % micro or micro % world_size:
        raise ValueError('screen micro-batch is not a candidate for this world size')
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    with d1_training_execution('all-blocks', 'cuda'):
        d = DistributedTraining(world_size, 'cuda')
        try:
            if not reference and torch.cuda.get_device_name(d.device) != T4_NAME:
                raise ValueError(
                    f'screen measured {torch.cuda.get_device_name(d.device)}, '
                    f'not a {T4_NAME}; pass --reference-device to screen a reference host')
            torch.manual_seed(73)
            torch.cuda.manual_seed_all(73)
            cfg = TrainConfig(bundle=str(bundle), out=str(out/'unused'), profile='d1',
                              mask_mode='blockwise', gdn_backend=backend, fused_optimizer=True,
                              world_size=world_size, d1_supervision='all-blocks',
                              device='cuda', amp=True, amp_init_scale=8, batch_size=micro,
                              grad_accum=GLOBAL_BATCH // micro, steps=1, warmup=0,
                              checkpoint_every=1, eval_every=0)
            model = build_model(cfg, 32000, 1024).to(d.device).train()
            parallel = d.wrap(model)
            optimizer = build_optimizer(model, cfg)
            scheduler = LambdaLR(optimizer, lambda _: 1.0)
            scaler = torch.amp.GradScaler('cuda', init_scale=8)
            loader = ShardLoader(bundle, 'train', micro, 17, True, vocab=32000)
            generator = torch.Generator(device=d.device).manual_seed(1001)
            staged, consumed, processed, scored = [], 0, 0, 0
            for _ in range(cfg.grad_accum):
                targets = next(loader).to(d.device)
                inputs, mask = all_blocks_diffusion_mask(targets, 32, generator=generator)
                count = int(mask.sum())
                if not count:
                    raise ValueError('empty global loss mask in screen')
                staged.append((inputs, targets[:, :inputs.shape[1]], mask, count))
                consumed += targets.numel()
                processed += inputs.numel() * 2
                scored += count
            def one_update():
                optimizer.zero_grad(set_to_none=True)
                loss_sum = torch.zeros((), device=d.device)
                for index, (inputs, targets, mask, count) in enumerate(staged):
                    with d.sync_context(parallel, index == len(staged) - 1):
                        with torch.autocast('cuda', dtype=torch.float16):
                            summed = d.loss(parallel, inputs, targets, mask, 32,
                                            clean_inputs=targets)
                            weighted = summed.float() * (d.world_size / scored)
                        if not d.finite(summed):
                            raise FloatingPointError('non-finite screen loss')
                        scaler.scale(weighted).backward()
                        loss_sum += summed.detach()
                norm, skipped = optimizer_step(model, optimizer, scheduler, scaler, 1.0)
                torch.cuda.synchronize(d.device)
                return norm, skipped, d.loss_sum(loss_sum) / scored

            torch.cuda.synchronize(d.device)
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(d.device)
            total_seconds, updates = 0.0, SCREEN_UPDATES
            for _ in range(updates):
                begin = time.monotonic()
                norm, skipped, loss = one_update()
                total_seconds += time.monotonic() - begin
            consumed, processed, scored = consumed * updates, processed * updates, scored * updates
            seconds = total_seconds / updates
            local = [torch.cuda.max_memory_allocated(d.device),
                     torch.cuda.max_memory_reserved(d.device)]
            if d.world_size > 1:
                import torch.distributed as dist
                peak = torch.tensor(local, device=d.device)
                dist.all_reduce(peak, op=dist.ReduceOp.MAX)
                local = peak.tolist()
            if d.rank == 0:
                (out/f'screen-micro{micro:02d}.json').write_text(json.dumps({
                    'status': 'PASS', 'micro_batch': micro, 'grad_accum': cfg.grad_accum,
                    'per_device_micro': micro // world_size, 'world_size': world_size,
                    'updates': updates, 'seconds': seconds, 'consumed': consumed,
                    'processed': processed,
                    'scored': scored, 'masked_ce': loss, 'grad_norm': norm,
                    'optimizer_step_skipped': bool(skipped), 'finite': math.isfinite(loss),
                    'peak_allocated_bytes': int(local[0]), 'peak_reserved_bytes': int(local[1]),
                    'device_total_memory_bytes':
                        torch.cuda.get_device_properties(d.device).total_memory,
                }, indent=2) + '\n')
        finally:
            d.close()


def phase(out, phases, name, argv, cap, started, required=True, job_cap=JOB_CAP_SECONDS,
          extra_env=None):
    """Run one bounded child, retaining its full log even when killed."""
    remaining = job_cap - (time.monotonic() - started)
    if remaining < cap:
        row = {'phase': name, 'status': 'SKIP_BUDGET', 'remaining_seconds': remaining}
        phases.append(row)
        (out/'phases.json').write_text(json.dumps(phases, indent=2) + '\n')
        print(json.dumps(row), flush=True)
        return 125
    begin = time.monotonic()
    env = dict(os.environ, CUBLAS_WORKSPACE_CONFIG=':4096:8', OMP_NUM_THREADS='1',
               **(extra_env or {}))
    with (out/f'{name}.log').open('w') as log:
        child = subprocess.Popen([sys.executable, '-u', *argv], stdout=log,
                                 stderr=subprocess.STDOUT, cwd=SOURCE,
                                 start_new_session=True, env=env)
        try:
            code = child.wait(timeout=cap)
        except subprocess.TimeoutExpired:
            kill_process_tree(child.pid)
            code = 124
        except BaseException:
            kill_process_tree(child.pid)
            raise
    row = {'phase': name, 'status': 'PASS' if code == 0 else 'FAIL', 'exit_code': code,
           'seconds': time.monotonic() - begin, 'external_phase_cap_seconds': cap}
    phases.append(row)
    (out/'phases.json').write_text(json.dumps(phases, indent=2) + '\n')
    print(json.dumps(row), flush=True)
    if code and required:
        raise RuntimeError(f'{name}: qualification failed; see retained log')
    return code


def distributed(script, *args):
    return ['-m', 'torch.distributed.run', '--standalone', '--nproc-per-node=2',
            str(script), *args]


def child(script, *args, world_size):
    return [*distributed(script, *args)] if world_size > 1 else [str(script), *args]


def trainer_arguments(bundle, out, backend, micro, grad_accum, world_size):
    return ['--bundle', str(bundle), '--out', str(out), '--profile', 'd1',
            '--gdn-backend', backend, '--device', 'cuda', '--amp',
            '--amp-init-scale', '8', '--fused-optimizer', '--d1-supervision', 'all-blocks',
            '--world-size', str(world_size), '--batch-size', str(micro),
            '--grad-accum', str(grad_accum), '--steps', str(RESUME_STEPS),
            '--warmup', str(RESUME_WARMUP), '--checkpoint-every',
            str(RESUME_CHECKPOINT_EVERY), '--eval-every', str(RESUME_CHECKPOINT_EVERY),
            '--eval-batches', '1', '--lr', '0.0001', '--seed', '1001']


def stream_trainer(argv, log_path, cap, kill_after=None):
    """Run a trainer, watching newline-delimited JSON for the kill point."""
    begin = time.monotonic()
    lines = []
    with log_path.open('w') as log:
        child_process = subprocess.Popen([sys.executable, '-u', *argv], stdout=subprocess.PIPE,
                                         stderr=subprocess.STDOUT, text=True, cwd=SOURCE,
                                         start_new_session=True,
                                         env=dict(os.environ, CUBLAS_WORKSPACE_CONFIG=':4096:8',
                                                  OMP_NUM_THREADS='1'))
        try:
            assert child_process.stdout is not None
            while True:
                remaining = cap - (time.monotonic() - begin)
                if remaining <= 0:
                    kill_process_tree(child_process.pid)
                    child_process.wait()
                    raise TimeoutError(f'trainer exceeded {cap} seconds')
                ready, _, _ = select.select([child_process.stdout], [], [], min(remaining, 1.0))
                if not ready:
                    if child_process.poll() is not None:
                        break
                    continue
                line = child_process.stdout.readline()
                if not line:
                    break
                lines.append(line)
                log.write(line)
                log.flush()
                if kill_after is not None and line.startswith('{'):
                    try:
                        row = json.loads(line)
                    except json.JSONDecodeError:
                        row = {}
                    if isinstance(row, dict) and row.get('step') == kill_after:
                        kill_process_tree(child_process.pid)
                        break
            tail, _ = child_process.communicate(timeout=30)
            lines.append(tail)
            log.write(tail)
        finally:
            if child_process.poll() is None:
                kill_process_tree(child_process.pid)
                child_process.wait()
    return child_process.returncode, training_rows(lines), time.monotonic() - begin


def resume_phase(out, bundle, backend, micro, grad_accum, world_size, started):
    """Kill the real worker tree, restart, and require exact continuation."""
    root = out/'resume'
    root.mkdir(parents=True, exist_ok=True)
    worker = root/'interrupt_worker.py'
    interruption_worker(worker, RESUME_KILL_AFTER)
    plans = [('full', SOURCE/'scripts'/'train_diffusion.py', None, None),
             ('interrupted', worker, None, RESUME_KILL_AFTER),
             ('restarted', SOURCE/'scripts'/'train_diffusion.py',
              root/'interrupted'/f'checkpoint-{RESUME_CHECKPOINT_EVERY:06d}.pt', None)]
    runs = {}
    for name, script, resume, kill_after in plans:
        argv = child(script, *trainer_arguments(
            bundle, root/name, backend, micro, grad_accum, world_size), world_size=world_size)
        if resume is not None:
            argv += ['--resume', str(resume)]
        expected_code = -9 if kill_after else 0
        code, rows, seconds = stream_trainer(
            argv, root/f'{name}.log', PHASE_CAPS['resume'] - (time.monotonic() - started),
            kill_after)
        assert code == expected_code, (name, code, [row['step'] for row in rows])
        runs[name] = {'seconds': seconds, 'steps': [row['step'] for row in rows],
                      'exit_code': code}
        if kill_after:
            assert not (root/name/f'checkpoint-{RESUME_STEPS:06d}.pt').exists(), (
                'job finished before interruption')
        assert all(not row['optimizer_step_skipped'] for row in rows), name
    sequences = {name: runs[name]['steps'] for name in ('full', 'interrupted', 'restarted')}
    boundary = {'interrupted_last': f'checkpoint-{RESUME_CHECKPOINT_EVERY:06d}.pt',
                'interrupted_completed_exists':
                    (root/'interrupted'/f'checkpoint-{RESUME_STEPS:06d}.pt').exists(),
                'restarted_final': f'checkpoint-{RESUME_STEPS:06d}.pt'}
    report = continuity(
        load_checkpoint(root/'full'/f'checkpoint-{RESUME_STEPS:06d}.pt'),
        load_checkpoint(root/'restarted'/f'checkpoint-{RESUME_STEPS:06d}.pt'),
        sequences, boundary, world_size=world_size)
    assert_continuity(report)
    report.update(kill_after=RESUME_KILL_AFTER, resume_from=RESUME_CHECKPOINT_EVERY,
                  micro_batch=micro, grad_accum=grad_accum,
                  resume_global_batch=micro * world_size, runs=runs,
                  worker_tree_killed=True)
    return report


def candidate_attribution(windows):
    """Per-update stage, compute and step seconds, straight from the timed rows."""
    rows = []
    for window in windows:
        for index, update in enumerate(window.get('updates', [])):
            rows.append({'window': window['window'], 'update': index + 1,
                         'seconds': update.get('seconds'),
                         'stage_seconds': update.get('stage_seconds'),
                         'compute_seconds': update.get('compute_seconds'),
                         'step_seconds': update.get('step_seconds'),
                         'stage_segments': update.get('stage_segments')})
    return rows


def summarize_candidate(spec, benchmark, total_memory, baseline=None):
    """One candidate's both poolings, its gate band and its deltas, nothing new."""
    summary = summarize_windows(benchmark['windows'], benchmark.get('wall_seconds'),
                                benchmark.get('warmup_seconds'))
    gate = summary['processed_tokens_per_second']
    candidate = spec.get('candidate', True)
    numerics = ('bit-identical: the same ids, masks, counts and arithmetic'
                if spec['allocator'] is None else
                'bit-identical arithmetic under a different allocator')
    if spec.get('compile'):
        numerics = ('changed configuration: Inductor reorders reductions, so this is '
                    'equivalent only within the stated tolerance and needs its own '
                    'requalification')
    row = {'name': spec['name'], 'staging': spec['staging'], 'allocator': spec['allocator'],
           'compile': bool(spec.get('compile')), 'status': 'PASS', 'candidate': candidate,
           'numerics': numerics,
           'processed_input_tokens_per_second': gate,
           'processed_input_tokens_per_second_pooling': summary['pooling'],
           'processed_input_tokens_per_second_steady_windows':
               summary['steady_windows']['processed_tokens_per_second'],
           'processed_input_tokens_per_second_wall':
               (summary['wall']['processed_tokens_per_second'] if summary['wall'] else None),
           'band': summary['band'], 'bands': summary['bands'],
           'clears_stop': (gate >= STOP_PROCESSED_TOKENS_PER_SECOND) if candidate else None,
           'gate_verdict': ('not a candidate: reused tokens, different workload'
                            if not candidate else summary['band']),
           'delta_vs_record': gate - RECORD_PROCESSED_TOKENS_PER_SECOND,
           'warmup_seconds': summary['warmup_seconds'],
           'timed_seconds': summary['timed_seconds'],
           'untimed_seconds': summary['untimed_seconds'],
           'peak_allocated_bytes_per_device': summary['peak_allocated_bytes'],
           'peak_reserved_bytes_per_device': summary['peak_reserved_bytes'],
           'peak_margin_ok': summary['peak_allocated_bytes'] < MEMORY_MARGIN * total_memory,
           'updates': candidate_attribution(benchmark['windows']),
           'throughput': summary}
    if baseline is not None:
        row['delta_vs_baseline'] = gate - baseline
    return row


def measure_candidates(out, phases, bundle, micro, backend, world_size, started, job_cap,
                       total_memory, reference=False):
    """Time each pure-overhead candidate with the frozen recipe, in its own process."""
    candidates, baseline = [], None
    inductor_cache = out/'inductor-cache'
    inductor_cache.mkdir(parents=True, exist_ok=True)
    batch = tuple(spec for spec in THROUGHPUT_CANDIDATES if spec['name'] in THROUGHPUT_BATCH)
    for spec in (BASELINE_SPEC, *batch):
        path = out/f"throughput-{spec['name']}.json"
        path.unlink(missing_ok=True)
        profile = out/f"profile-{spec['name']}.txt" if spec['profile'] else None
        argv = child(SOURCE/'scripts'/'benchmark_d1_parallel.py', '--bundle', str(bundle),
                     '--out', str(path), '--world-size', str(world_size),
                     '--micro', str(micro), '--backend', backend, '--fused',
                     '--supervision', 'all-blocks', '--warmup', '1', '--windows', '3',
                     '--window-updates', '2', '--staging', spec['staging'],
                     '--wall-cap', str(PHASE_CAPS['throughput'] - 30), world_size=world_size)
        if spec.get('compile'):
            # Pay the compile in its own bounded phase first, under the FX graph
            # cache, so the timed process starts on a warm cache and the throughput
            # cap is spent on windows rather than on Inductor.
            compile_path = out/f"compile-{spec['name']}.json"
            compile_path.unlink(missing_ok=True)
            compile_argv = child(SOURCE/'scripts'/'benchmark_d1_parallel.py',
                                 '--bundle', str(bundle), '--out', str(compile_path),
                                 '--world-size', str(world_size), '--micro', str(micro),
                                 '--backend', backend, '--fused', '--supervision',
                                 'all-blocks', '--staging', 'guarded', '--compile-only',
                                 '--compile-mode', spec.get('compile_mode', 'default'),
                                 world_size=world_size)
            compile_env = {'TORCHINDUCTOR_FX_GRAPH_CACHE': '1',
                           'TORCHINDUCTOR_CACHE_DIR': str(inductor_cache),
                           'TORCH_LOGS': 'fx_graph_cache'}
            compile_code = phase(out, phases, f"compile-{spec['name']}", compile_argv,
                                 PHASE_CAPS['compile'], started, required=False,
                                 job_cap=job_cap, extra_env=compile_env)
            if compile_code != 0:
                candidates.append({'name': spec['name'], 'staging': spec['staging'],
                                   'allocator': spec['allocator'], 'compile': True,
                                   'status': ('NOT_TRIED_BUDGET' if compile_code == 125
                                              else 'COMPILE_FAILED'),
                                   'exit_code': compile_code,
                                   'reason': ('the compile phase did not finish inside its '
                                              '420 s budget; the throughput cap was not '
                                              'extended')})
                (out/'candidates.json').write_text(json.dumps(candidates, indent=2) + '\n')
                continue
            argv += ['--compile', '--compile-mode', spec.get('compile_mode', 'default')]
        if profile is not None:
            argv += ['--profile', str(profile)]
        code = phase(out, phases, f"throughput-{spec['name']}", argv,
                     PHASE_CAPS['throughput'], started, required=False, job_cap=job_cap,
                     extra_env={**({'PYTORCH_CUDA_ALLOC_CONF': spec['allocator']}
                                   if spec['allocator'] else {}),
                                **({'TORCHINDUCTOR_FX_GRAPH_CACHE': '1',
                                   'TORCHINDUCTOR_CACHE_DIR': str(inductor_cache),
                                   'TORCH_LOGS': 'fx_graph_cache'}
                                   if spec.get('compile') else {})} or None)
        if code != 0 or not path.exists():
            candidates.append({'name': spec['name'], 'staging': spec['staging'],
                               'allocator': spec['allocator'],
                               'status': 'NOT_TRIED_BUDGET' if code == 125 else 'FAIL',
                               'exit_code': code})
            continue
        benchmark = json.loads(path.read_text())
        row = summarize_candidate(spec, benchmark, total_memory, baseline)
        row['profile_status'] = benchmark.get('profile_status')
        if profile is not None and profile.exists():
            row['profile_path'] = profile.name
        compile_report = out/f"compile-{spec['name']}.json"
        if compile_report.exists():
            report = json.loads(compile_report.read_text())
            row['compile_wrap_seconds'] = report.get('wrap_seconds')
            row['compile_first_update_seconds'] = report.get('first_update_seconds')
            row['fx_cache'] = {'dir': report.get('fx_cache_dir'),
                               'entries_after_compile': report.get('fx_cache_entries'),
                               'hits': report.get('fx_cache_hits'),
                               'misses': report.get('fx_cache_misses')}
        if spec['name'] == BASELINE_CANDIDATE:
            baseline = row['processed_input_tokens_per_second']
        candidates.append(row)
        (out/'candidates.json').write_text(json.dumps(candidates, indent=2) + '\n')
    return candidates


def device_report(hardware_report, reference=False):
    """Name the device the numbers came from and whether they may claim the T4 stop."""
    devices = hardware_report['devices']
    names = [d['name'] for d in devices]
    capabilities = [list(d['capability']) for d in devices]
    on_t4 = all(name == T4_NAME and tuple(capability) == T4_CAPABILITY
                for name, capability in zip(names, capabilities))
    if not on_t4 and not reference:
        raise RuntimeError(
            f'measured device is {names[0]} {capabilities[0]}, not a {T4_NAME}; '
            'the frozen 6,000 stop is a T4 number and this run is not it')
    return {'names': names, 'capabilities': capabilities, 't4': on_t4}


def verdict_from(chosen, resume, device):
    """The gate verdict and its numbers, read off the measured candidate's own row.

    The peak-margin flag sits on the candidate row beside the memory figures it
    judges, never inside the timing summary the row carries under 'throughput'.
    """
    if not chosen['peak_margin_ok']:
        raise RuntimeError('throughput peak allocation exceeds the 85% device-memory margin')
    throughput = chosen['throughput']
    status = ('PASS' if throughput['band'] != 'BELOW_STOP_THRESHOLD'
              else 'REJECT_BELOW_STOP_THRESHOLD')
    if not device['t4']:
        status = 'REFERENCE_ONLY_DEVICE'
    verdict = {
        'status': status,
        'device': device['names'][0], 'device_capability': device['capabilities'][0],
        'clears_t4_stop': bool(device['t4'] and status == 'PASS'),
        'processed_tokens_per_second': throughput['processed_tokens_per_second'],
        'pooling': throughput['pooling'], 'bands': throughput['bands'],
        'band': throughput['band'],
        'resume_exact': resume['status'] == 'PASS',
        'note': ('short bounded screen, not production P0; quality, long-run AMP '
                 'stability and full-corpus validation remain UNMEASURED')}
    return status, throughput, verdict


def write_evidence(out):
    """Zip one run's text artifacts, plus the host record written beside it.

    The host record is written by the notebook or the kernel, not by the controller,
    and it carries the card, the torch build and the embedded-tree hash. Without it
    the zip cannot say which device and which sources a rate belongs to.
    """
    out = Path(out)
    evidence = out.parent/'d1-dense-evidence.zip'
    with zipfile.ZipFile(evidence, 'w', zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(out.rglob('*')):
            if path.is_file() and path.suffix in ('.json', '.log', '.txt'):
                archive.write(path, str(path.relative_to(out)))
        host_path = out.parent/'host.json'
        if host_path.is_file():
            archive.write(host_path, 'host.json')
    return evidence


def run(bundle, out, world_size=1, backend=None, job_cap=JOB_CAP_SECONDS,
        attempt_cap=1200, reference=False):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    phases, screens = [], []
    result = {'schema': SCHEMA, 'status': 'RUNNING',
              'scope': 'bounded dense D1 GPU qualification; no pretraining',
              'runtime': 'Colab T4 (primary) or paired T4 option',
              'labels': {'gpu_numbers': 'MEASURED by this run on the hardware it saw',
                         'cpu_dry_run': 'logic check only; never throughput'},
              'limits': {'provider_attempt_cap_seconds': attempt_cap,
                         'job_cap_seconds': job_cap, 'global_batch': GLOBAL_BATCH,
                         'context': 1024, 'block_size': 32, 'world_size': world_size,
                         'resume_steps': RESUME_STEPS, 'kill_after': RESUME_KILL_AFTER,
                         'resume_from': RESUME_CHECKPOINT_EVERY},
              'thresholds': {'stop_processed_tokens_per_second':
                                 STOP_PROCESSED_TOKENS_PER_SECOND,
                             'green_band_processed_tokens_per_second':
                                 GREEN_BAND_PROCESSED_TOKENS_PER_SECOND,
                             'device_memory_margin': MEMORY_MARGIN},
              'source_sha256': {}, 'bundle': {}, 'phases': phases}
    try:
        meta = load_manifest(bundle, verify_hashes=True)
        if meta['seq_len'] != 1024 or bundle_vocab(bundle) != 32000:
            raise ValueError('qualification requires context 1024 and the 32000-token vocabulary')
        provenance = bundle_provenance(bundle, meta)
        scope = meta.get('scope', 'training-mixture/v1')
        synthetic = scope == 'synthetic-qualification-fixture'
        result['bundle'] = {'verified_hashes': True, 'seq_len': meta['seq_len'],
                            'vocab': 32000, 'scope': scope, 'synthetic': synthetic,
                            **provenance}
        result['labels']['bundle'] = ('SYNTHETIC seeded random ids; not the training-v1 '
                                      'corpus, so scored-target rates differ from real text'
                                      if synthetic else 'verified real-token bundle')
        result['source_sha256'] = {
            str(path.relative_to(SOURCE)): filehash(path)
            for root in (SOURCE/'scripts', SOURCE/'experiments'/'d1_two_t4')
            for path in sorted(root.glob('*.py'))}
        result['git_commit'] = git_commit()
        host_path = Path(out).parent/'host.json'
        if host_path.is_file():
            host = json.loads(host_path.read_text())
            result['host'] = host.get('device')
            result['session'] = host.get('session')
            result['source_commit'] = host.get('source_commit') or result['git_commit']
            result['embedded_sha256'] = host.get('embedded_sha256')
            result['sources_sha256'] = host.get('sources_sha256')
            result['git_dirty'] = host.get('git_dirty')
        phase(out, phases, 'hardware',
              ['-m', 'experiments.d1_two_t4.qualify', '--phase', 'hardware', '--out', str(out),
               *(['--reference-device'] if reference else [])],
              PHASE_CAPS['hardware'], started, job_cap=job_cap)
        hardware_report = json.loads((out/'hardware.json').read_text())
        result['hardware'] = hardware_report
        device = device_report(hardware_report, reference)
        result['device'] = device
        if len(hardware_report['devices']) != world_size:
            raise RuntimeError(
                f'requested world_size {world_size} but the runtime has '
                f'{len(hardware_report["devices"])} visible device(s)')
        if backend is None:
            backend = 'chunk-tc' if hardware_report['tensorcore_bmm'] else 'chunk'
            result['backend_source'] = 'hardware probe: tensorcore bmm with fp32 output'
        result['backend'] = backend
        total_memory = min(device['total_memory'] for device in hardware_report['devices'])
        reserve = PHASE_CAPS['resume'] + PHASE_CAPS['throughput'] + 30
        for micro in CANDIDATES[world_size]:
            if time.monotonic() - started + PHASE_CAPS['screen'] + reserve > job_cap:
                screens.append({'micro_batch': micro, 'status': 'NOT_TRIED_BUDGET'})
                continue
            name = f'screen-micro{micro:02d}'
            row_path = out/f'screen-micro{micro:02d}.json'
            row_path.unlink(missing_ok=True)
            phase(out, phases, name, child(
                SOURCE/'experiments'/'d1_two_t4'/'qualify.py', '--phase', 'screen',
                '--bundle', str(bundle), '--out', str(out), '--micro', str(micro),
                '--backend', backend, '--world-size', str(world_size),
                *(['--reference-device'] if reference else []),
                world_size=world_size), PHASE_CAPS['screen'], started,
                required=False, job_cap=job_cap)
            if row_path.exists():
                screens.append(json.loads(row_path.read_text()))
            else:
                tail = (out/f'{name}.log').read_text(errors='replace')[-4000:]
                oom = 'OutOfMemoryError' in tail or 'out of memory' in tail.lower()
                screens.append({'micro_batch': micro, 'status': 'OOM' if oom else 'FAIL',
                                'exit_code': None, 'log_tail': None if oom else tail})
            (out/'screens.json').write_text(json.dumps(screens, indent=2) + '\n')
            current = screens[-1]
            if (current.get('status') == 'PASS'
                    and current['peak_allocated_bytes'] < MEMORY_MARGIN * total_memory):
                break
        try:
            selection = select_micro(screens, total_memory, world_size)
        except ValueError as error:
            raise RuntimeError(f'screen: {error}') from error
        result['screen'] = {'candidates': screens, 'selection': selection}
        micro, grad_accum = selection['micro_batch'], selection['grad_accum']
        # Resume continuities are per-update, not throughput: keep the frozen
        # check's global batch equal to the micro-batch so all three runs fit.
        resume = resume_phase(out, bundle, backend, micro, 1, world_size, started)
        phases.append({'phase': 'resume', 'status': 'PASS',
                       'seconds': sum(run['seconds'] for run in resume['runs'].values())})
        result['resume'] = resume
        candidates = measure_candidates(out, phases, bundle, micro, backend, world_size,
                                         started, job_cap, total_memory, reference)
        result['candidates'] = candidates
        chosen = next((row for row in candidates if row['name'] == DEFAULT_CANDIDATE), None)
        if chosen is None or chosen.get('status') != 'PASS':
            reason = (chosen or {}).get('status', 'NOT_RUN')
            raise RuntimeError(f'the default candidate {DEFAULT_CANDIDATE} did not measure: {reason}')
        result['status'], throughput, result['verdict'] = verdict_from(chosen, resume, device)
        result['throughput'] = throughput
        result['metrics'] = {
            'selected_micro_batch': micro, 'grad_accum': grad_accum,
            'processed_input_tokens_per_second':
                throughput['processed_tokens_per_second'],
            'processed_input_tokens_per_second_pooling': throughput['pooling'],
            'processed_input_tokens_per_second_steady_windows':
                throughput['steady_windows']['processed_tokens_per_second'],
            'processed_input_tokens_per_second_wall':
                (throughput['wall']['processed_tokens_per_second']
                 if throughput['wall'] else None),
            'consumed_corpus_tokens_per_second': throughput['consumed_tokens_per_second'],
            'scored_targets_per_second': throughput['scored_tokens_per_second'],
            'bands': throughput['bands'], 'gate_rule': GATE_RULE,
            'warmup_seconds': throughput['warmup_seconds'],
            'timed_seconds': throughput['timed_seconds'],
            'untimed_seconds': throughput['untimed_seconds'],
            'peak_allocated_bytes_per_device': throughput['peak_allocated_bytes'],
            'peak_reserved_bytes_per_device': throughput['peak_reserved_bytes'],
            'resume_exact': resume['status'] == 'PASS',
            'resume_tokens_seen': resume['tokens_seen'],
            'resume_optimizer_steps': resume['optimizer_steps'],
            'resume_rng_equal': resume['rng_equal'], 'band': throughput['band'],
            'bundle_kind': 'synthetic-fixture' if synthetic else 'real-token',
            'verdict': result['status']}
        result['unmeasured'] = [
            'trained-model quality and coherent conversation',
            'long-run AMP overflow behaviour beyond six resume updates',
            'full-corpus validation latency and checkpoint upload/retention',
            'production P0 throughput confidence intervals',
            'two-T4 scaling unless --world-size 2 was selected']
    except BaseException as error:
        result.update(status='FAIL', error=str(error), failure=type(error).__name__)
        (out/'failure.txt').write_text(traceback.format_exc())
        print(traceback.format_exc(), flush=True)
    finally:
        result['wall_seconds'] = time.monotonic() - started
        result['phases'] = phases
        (out/'qualification.json').write_text(json.dumps(result, indent=2) + '\n')
        for name in ('full', 'interrupted', 'restarted'):
            path = out/'resume'/name
            if path.is_dir():
                shutil.rmtree(path, ignore_errors=True)
        evidence = write_evidence(out)
        print('SOURCES:', result.get('sources_sha256'), 'GIT', result.get('git_dirty'),
              flush=True)
        print('VERDICT:', json.dumps(result.get('verdict'), sort_keys=True), flush=True)
        print('METRICS:', json.dumps(result.get('metrics'), sort_keys=True), flush=True)
        print('EVIDENCE:', evidence, flush=True)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', choices=('hardware', 'screen'), default=None,
                        help='child phase; omit to run the controller')
    parser.add_argument('--bundle', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--world-size', type=int, choices=(1, 2), default=1)
    parser.add_argument('--backend', choices=('chunk', 'chunk-tc'), default=None)
    parser.add_argument('--micro', type=int)
    parser.add_argument('--reference-device', action='store_true',
                        help='record a non-T4 host as a separate configuration; it cannot '
                             'clear the frozen 6,000 T4 stop')
    parser.add_argument('--job-cap', type=float, default=JOB_CAP_SECONDS,
                        help='internal phase budget in seconds')
    parser.add_argument('--attempt-cap', type=int, default=1200,
                        help='provider session cap, recorded in the evidence JSON')
    args = parser.parse_args(argv)
    if args.phase == 'hardware':
        hardware(args.out/'hardware.json', args.reference_device)
        return 0
    if args.phase == 'screen':
        if args.bundle is None or args.micro is None:
            parser.error('screen needs --bundle and --micro')
        screen(args.bundle, args.out, args.micro, args.backend or 'chunk-tc', args.world_size,
               args.reference_device)
        return 0
    if args.bundle is None:
        parser.error('the controller needs --bundle')
    result = run(args.bundle, args.out, args.world_size, args.backend, args.job_cap,
                 args.attempt_cap, args.reference_device)
    return 0 if result['status'] == 'PASS' else 1


if __name__ == '__main__':
    sys.exit(main())
