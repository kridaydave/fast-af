#!/usr/bin/env python3
"""Bounded 109M D1 throughput probe, on one or two T4s. Never pretraining.

Use torchrun --standalone --nproc-per-node=2 ... --world-size 2. Batch size is
GLOBAL per micro-batch, so --micro 8 compares identical work across 1/2 GPUs.
No checkpoints or validation in timing windows; report both token accounting and
GPU-seconds. Maximum 32 updates, 600 seconds, with mandatory real T4 hardware.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time

import torch

if not __package__:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.distributed_training import DistributedTraining
from scripts.train_diffusion import (TrainConfig, ShardLoader, Prefetch, block_diffusion_mask,
    all_blocks_diffusion_mask, build_model, build_optimizer, model_masked_loss, optimizer_step,
    load_manifest, bundle_vocab, bundle_provenance, d1_training_execution, stage_update,
    scaled_backward)


WALL_CAP_CEILING = 600


def validate_settings(*, world_size, micro, warmup, window_updates, windows, wall_cap,
                      mode, supervision, staging, compile_mode):
    """The bounded probe's own limits, in one place so a caller can be checked against them.

    A caller that builds these arguments from its own budget instead of asking this
    function is how a 900 s phase passed an 870 s wall cap into a 600 s ceiling and
    died before loading a model. Any new caller validates here, in a test, first.
    """
    if (world_size not in (1, 2) or micro not in (1, 2, 4, 8, 16) or 64 % micro or micro % world_size
            or not 1 <= warmup <= 4 or not 1 <= windows <= 3 or not 1 <= window_updates <= 8
            or warmup + windows * window_updates > 32 or not 0 < wall_cap <= WALL_CAP_CEILING
            or mode not in ('uniform', 'full') or supervision not in ('frontier', 'all-blocks')
            or supervision == 'all-blocks' and mode != 'uniform'
            or staging not in ('guarded', 'fast', 'prefetch', 'prebuilt')
            or compile_mode not in ('default', 'max-autotune')):
        raise ValueError('invalid bounded probe settings')


def run(bundle, output, world_size=1, micro=8, backend='chunk', fused=False, mode='uniform',
        warmup=4, window_updates=4, windows=3, wall_cap=600, supervision='frontier',
        staging='guarded', profile=None, compile=False, compile_mode='default',
        reference=False, trace_warmup=False):
    validate_settings(world_size=world_size, micro=micro, warmup=warmup,
                      window_updates=window_updates, windows=windows, wall_cap=wall_cap,
                      mode=mode, supervision=supervision, staging=staging,
                      compile_mode=compile_mode)
    with d1_training_execution(supervision, 'cuda'):
        d = DistributedTraining(world_size, 'cuda')
        try:
            return measure(d, bundle, output, micro, backend, fused, mode, warmup,
                           window_updates, windows, wall_cap, supervision, staging, profile,
                           compile, compile_mode, reference, trace_warmup)
        finally:
            d.close()


def fx_cache_stats():
    """Where Inductor's on-disk graph cache is and how many files it holds.

    A compiled candidate's timed process should start on a cache a previous process
    filled. Counting entries before and after the untimed warmup says whether it did,
    which is the difference between an amortised lever and a second compile.
    """
    root = os.environ.get('TORCHINDUCTOR_CACHE_DIR')
    if not root:
        return {'dir': None, 'entries': None}
    path = Path(root)
    entries = sum(1 for item in path.rglob('*') if item.is_file()) if path.is_dir() else 0
    return {'dir': root, 'entries': entries}


def dynamo_counters():
    """torch._dynamo's own tallies as a flat dict, so a graph break is counted not inferred."""
    try:
        from torch._dynamo.utils import counters
    except Exception:
        return None
    flat = {}
    for group, values in counters.items():
        if not isinstance(values, dict):
            continue
        for key, value in values.items():
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                flat[f'{group}.{key}'] = value
    return flat


def counter_delta(before, after):
    """Counters that moved, and only those: an unchanged tally is the zero-recompile witness."""
    if before is None or after is None:
        return None
    return {key: after[key] - before.get(key, 0) for key in after if after[key] != before.get(key, 0)}


WARMUP_CATEGORIES = (
    ('dynamo', ('torchdynamo', 'torch-compiled region', 'compile_fx', 'fx_graph')),
    ('inductor', ('compiledfunction', 'async_compile', 'pycodecache', 'graphlowering',
                  'scheduler', 'inductor')),
    ('triton', ('triton', 'autotuner', 'benchmark', 'max_autotune')),
    ('optimizer', ('optimizer', 'adam', 'multi_tensor')),
    ('allocator', ('cudamalloc', 'cudacachingallocator', 'aten::empty', 'aten::zeros', 'aten::to')),
)


def warmup_categories(events):
    """Sum each event's larger of self CPU and self device seconds into a named bucket.

    A name-matching heuristic, published beside the raw events so a reader can check the
    assignment. CPU and device work overlap, so the buckets do not sum to the warmup.
    """
    totals = {name: 0.0 for name, _ in WARMUP_CATEGORIES}
    totals['other'] = 0.0
    for event in events:
        lowered = event['name'].lower()
        seconds = max(event['cpu_self_s'], event['cuda_self_s'])
        for name, patterns in WARMUP_CATEGORIES:
            if any(pattern in lowered for pattern in patterns):
                totals[name] += seconds
                break
        else:
            totals['other'] += seconds
    return totals


def measure(d, bundle, output, micro, backend, fused, mode, warmup, window_updates, windows, wall_cap,
            supervision, staging='guarded', profile=None, compile=False, compile_mode='default',
            reference=False, trace_warmup=False):
    device = d.device
    manifest = load_manifest(bundle, verify_hashes=True)
    if manifest['seq_len'] != 1024 or bundle_vocab(bundle) != 32000:
        raise ValueError('probe requires context 1024 and the 32000-token vocabulary')
    if (not reference and (torch.cuda.get_device_name(device) != 'Tesla T4'
                           or torch.cuda.get_device_capability(device) != (7, 5))):
        raise ValueError('probe requires actual Tesla T4 / SM75 hardware on every rank; '
                         'pass --reference-device to time a reference host')
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(73)
    torch.cuda.manual_seed_all(73)
    cfg = TrainConfig(bundle=str(bundle), out='unused', profile='d1', mask_mode='blockwise',
                      gdn_backend=backend, fused_optimizer=fused, world_size=d.world_size,
                      d1_supervision=supervision,
                      staging='guarded' if staging == 'prebuilt' else staging,
                      torch_compile=compile, compile_mode=compile_mode,
                      device='cuda', amp=True, amp_init_scale=8, batch_size=micro, grad_accum=64 // micro)
    cache_before = fx_cache_stats()
    model = build_model(cfg, 32000, 1024).to(device).train()
    if compile:
        # Compiled before wrap and optimizer; Inductor compiles on the first
        # forward, which is the single untimed warmup update above the windows.
        model = torch.compile(model, mode=compile_mode)
    parallel = d.wrap(model)
    optimizer = build_optimizer(model, cfg)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)
    scaler = torch.amp.GradScaler('cuda', init_scale=8)
    loader = ShardLoader(bundle, batch_size=micro, seed=17, vocab=32000)
    generator = torch.Generator(device=device).manual_seed(1001)
    result = {'status': 'RUNNING', 'gpu': torch.cuda.get_device_name(device), 'devices': d.world_size,
              'torch': torch.__version__, 'cuda': torch.version.cuda, 'params': sum(p.numel() for p in model.parameters()),
              'context': 1024, 'global_batch': 64, 'global_micro': micro, 'per_gpu_micro': micro // d.world_size,
              'backend': backend, 'fused_optimizer': fused, 'mode': mode, 'supervision': supervision,
              'staging': staging, 'torch_compile': compile, 'compile_mode': compile_mode,
              'deterministic_algorithms': torch.are_deterministic_algorithms_enabled(),
              'precision': 'fp16 autocast; fp32 state/solve/optimizer',
              'validation_included': False, 'checkpoint_included': False,
              'provenance': bundle_provenance(bundle, manifest),
              'source_sha256': {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                for p in Path(__file__).parent.glob('*.py')}, 'windows': []}
    started = time.monotonic()
    if staging == 'prebuilt':
        # Attribution control, never a candidate: one staged update reused for
        # every timed window. It trains on the same 131,072 tokens six times, so
        # it measures a different workload, not this one faster.
        prebuilt = stage_update(cfg, loader, generator, staging='guarded', device=device)
    elif staging == 'prefetch':
        prefetch = Prefetch(cfg, loader, generator, staging='guarded', device=device)

    def staged_now():
        if staging == 'prebuilt':
            return prebuilt
        if staging == 'prefetch':
            return prefetch.next()
        return stage_update(cfg, loader, generator, staging=staging, device=device)

    def update():
        if time.monotonic() - started >= wall_cap:
            raise TimeoutError('bounded probe wall cap reached')
        begin = time.monotonic()
        staged_update = staged_now()
        staged = staged_update.micro
        consumed, processed, scored = (staged_update.consumed, staged_update.processed,
                                       staged_update.scored)
        staged_at = time.monotonic()
        optimizer.zero_grad(set_to_none=True)
        loss_sum = torch.zeros((), device=device)
        for index, (inputs, target, mask, count) in enumerate(staged):
            with d.sync_context(parallel, index == len(staged) - 1):
                with torch.autocast('cuda', dtype=torch.float16):
                    if d.world_size > 1:
                        summed = d.loss(parallel, inputs, target, mask, 32,
                                        clean_inputs=target if supervision == 'all-blocks' else None)
                        weighted = summed.float() * (d.world_size / scored)
                    else:
                        loss = model_masked_loss(model, inputs, target, mask,
                                                 clean_inputs=target if supervision == 'all-blocks' else None)
                        summed = loss.float() * count
                        weighted = summed / scored
                if not d.finite(summed):
                    raise FloatingPointError('nonfinite probe loss')
                scaler.scale(weighted).backward()
                loss_sum += summed.detach()
        computed_at = time.monotonic()
        norm, skipped = optimizer_step(model, optimizer, scheduler, scaler, 1.0)
        loss = d.loss_sum(loss_sum) / scored
        ended = time.monotonic()
        return {'consumed': consumed, 'processed': processed, 'scored': scored,
                'skipped': int(skipped), 'masked_ce': loss, 'grad_norm': norm,
                'seconds': ended - begin,
                'stage_seconds': staged_update.stage_seconds,
                'compute_seconds': computed_at - staged_at,
                'step_seconds': ended - computed_at,
                'stage_segments': dict(staged_update.segments)}
    trace = None
    warm_begin = time.monotonic()
    trace_counters_before = dynamo_counters() if trace_warmup else None
    trace_cache_before = fx_cache_stats() if trace_warmup else None
    if trace_warmup:
        from torch.profiler import profile as torch_profile, ProfilerActivity
        with torch_profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as profiled:
            warm = [update() for _ in range(warmup)]
            torch.cuda.synchronize(device)
    else:
        warm = [update() for _ in range(warmup)]
        torch.cuda.synchronize(device)
    warmup_seconds = time.monotonic() - warm_begin
    cache_after = fx_cache_stats()
    if trace_warmup:
        events = [{'name': event.key, 'calls': event.count,
                   'cpu_self_s': event.self_cpu_time_total / 1e6,
                   'cuda_self_s': getattr(event, 'self_device_time_total', 0) / 1e6}
                  for event in profiled.key_averages()]
        events.sort(key=lambda row: row['cpu_self_s'] + row['cuda_self_s'], reverse=True)
        trace = {'seconds_under_profiler': warmup_seconds,
                 'counters': counter_delta(trace_counters_before, dynamo_counters()),
                 'fx_cache': {'before': trace_cache_before, 'after': cache_after},
                 'categories': warmup_categories(events),
                 'top_events': events[:25],
                 'note': ('the warmup only, profiler attached: these seconds are not the '
                          'untraced warmup, and the categories do not sum to them because '
                          'host and device work overlap')}
    result['warmup'] = warm
    # Read after the untimed update, not before the windows: the field answers
    # "did this process start on a cache a previous process filled", so the
    # after-reading has to include what this process's own warmup compiled.
    result['fx_cache'] = {'before_warmup': cache_before, 'after_warmup': cache_after,
                          'added_by_warmup': (None if cache_before['entries'] is None
                                              or cache_after['entries'] is None else
                                              cache_after['entries'] - cache_before['entries'])}
    if trace is not None:
        result['warmup_trace'] = trace
    for window in range(windows):
        d.barrier(); torch.cuda.synchronize(device); torch.cuda.reset_peak_memory_stats(device)
        window_counters = dynamo_counters()
        window_cache = fx_cache_stats()
        start = time.monotonic()
        rows = [update() for _ in range(window_updates)]
        torch.cuda.synchronize(device); d.barrier()
        seconds = time.monotonic() - start
        after_window_cache = fx_cache_stats()
        totals = {key: sum(row[key] for row in rows) for key in ('consumed', 'processed', 'scored', 'skipped')}
        window_row = {'window': window, 'seconds': seconds, 'gpu_seconds': seconds * d.world_size,
                      **totals, 'updates': rows, 'peak_allocated_per_rank': torch.cuda.max_memory_allocated(device),
                      'peak_reserved_per_rank': torch.cuda.max_memory_reserved(device),
                      'fx_cache_entries': window_cache['entries'],
                      'fx_cache_added_in_window': (None if window_cache['entries'] is None
                                                   or after_window_cache['entries'] is None else
                                                   after_window_cache['entries'] - window_cache['entries']),
                      'dynamo_in_window': counter_delta(window_counters, dynamo_counters()),
                      **{key + '_tokens_per_second': totals[key] / seconds for key in ('consumed', 'processed', 'scored')}}
        if d.world_size > 1:
            import torch.distributed as dist
            memory = torch.tensor([window_row['peak_allocated_per_rank'], window_row['peak_reserved_per_rank']], device=device)
            dist.all_reduce(memory, op=dist.ReduceOp.MAX)
            window_row['peak_allocated_per_rank'], window_row['peak_reserved_per_rank'] = memory.tolist()
        result['windows'].append(window_row)
        if d.rank == 0:
            Path(output).write_text(json.dumps(result, indent=2) + '\n')
            print(json.dumps(window_row), flush=True)
    if any(w['skipped'] for w in result['windows']):
        raise AssertionError('timed AMP skips; throughput is not qualified')
    timed_seconds = sum(window['seconds'] for window in result['windows'])
    wall_seconds = time.monotonic() - started
    result.update(status='PASS', wall_seconds=wall_seconds,
                  warmup_seconds=warmup_seconds,
                  timing_accounting={'warmup_seconds': warmup_seconds,
                                     'timed_seconds': timed_seconds,
                                     'other_untimed_seconds': wall_seconds - warmup_seconds - timed_seconds},
                  final_scale=scaler.get_scale())
    if d.rank == 0:
        # The measured numbers land before the profile pass, so a provider that
        # takes the VM mid-profile cannot cost the record its result.
        Path(output).write_text(json.dumps(result, indent=2) + '\n')
    if profile is not None and d.rank == 0:
        # After the windows, so it never warms or times the record, and never able
        # to void it: a diagnostic that fails is reported beside a measurement that
        # stands, because a phase whose numbers landed is not a failed phase.
        try:
            result['profile'] = profile_update(d, model, parallel, cfg, loader, generator,
                                               device, profile)
            result['profile_status'] = 'PASS'
        except BaseException as error:
            result['profile_status'] = f'{type(error).__name__}: {error}'[:500]
        Path(output).write_text(json.dumps(result, indent=2) + '\n')
    return result


def compile_only(d, bundle, output, micro, backend, fused, mode, supervision,
                 compile_mode='default', reference=False):
    """Pay Inductor's compilation once, outside any throughput budget.

    Builds the model exactly as the probe does, compiles it, and runs one full
    update so every graph the timed windows will use is compiled and cached. The
    throughput phase then starts on a warm Inductor cache instead of spending its
    own cap on a first compile. This phase measures compile time; it is not a
    throughput measurement and reports none.
    """
    device = d.device
    manifest = load_manifest(bundle, verify_hashes=True)
    if manifest['seq_len'] != 1024 or bundle_vocab(bundle) != 32000:
        raise ValueError('probe requires context 1024 and the 32000-token vocabulary')
    if (not reference and (torch.cuda.get_device_name(device) != 'Tesla T4'
                           or torch.cuda.get_device_capability(device) != (7, 5))):
        raise ValueError('probe requires actual Tesla T4 / SM75 hardware; '
                         'pass --reference-device to compile on a reference host')
    torch.set_num_threads(1)
    torch.manual_seed(73)
    torch.cuda.manual_seed_all(73)
    cfg = TrainConfig(bundle=str(bundle), out='unused', profile='d1', mask_mode='blockwise',
                      gdn_backend=backend, fused_optimizer=fused, world_size=d.world_size,
                      d1_supervision=supervision, staging='guarded',
                      torch_compile=True, compile_mode=compile_mode,
                      device='cuda', amp=True, amp_init_scale=8, batch_size=micro,
                      grad_accum=64 // micro)
    model = build_model(cfg, 32000, 1024).to(device).train()
    begin = time.monotonic()
    model = torch.compile(model, mode=compile_mode)
    wrapped_at = time.monotonic()
    parallel = d.wrap(model)
    optimizer = build_optimizer(model, cfg)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)
    scaler = torch.amp.GradScaler('cuda', init_scale=8)
    loader = ShardLoader(bundle, batch_size=micro, seed=17, vocab=32000)
    generator = torch.Generator(device=device).manual_seed(1001)
    staged = stage_update(cfg, loader, generator, staging='guarded', device=device)
    optimizer.zero_grad(set_to_none=True)
    loss_sum = torch.zeros((), device=device)
    for index, (inputs, targets, mask, count) in enumerate(staged.micro):
        with d.sync_context(parallel, index == len(staged.micro) - 1):
            with torch.autocast('cuda', dtype=torch.float16):
                loss = model_masked_loss(model, inputs, targets, mask,
                                         clean_inputs=targets if supervision == 'all-blocks' else None)
            scaled_backward(scaler, loss.float() * count / staged.scored)
        loss_sum += (loss.float() * count).detach()
    cache_before = fx_cache_stats()
    optimizer_step(model, optimizer, scheduler, scaler, 1.0)
    torch.cuda.synchronize(device)
    warm = time.monotonic() - wrapped_at
    cache_after = fx_cache_stats()
    report = {'status': 'PASS', 'phase': 'compile', 'gpu': torch.cuda.get_device_name(device),
              'torch': torch.__version__, 'cuda': torch.version.cuda,
              'compile_mode': compile_mode, 'wrap_seconds': wrapped_at - begin,
              'first_update_seconds': warm, 'micro_batch': micro,
              'fx_cache_dir': cache_after['dir'],
              'fx_cache_entries': cache_after['entries'],
              'fx_cache_added_by_first_update': (None if cache_before['entries'] is None
                                                 or cache_after['entries'] is None else
                                                 cache_after['entries'] - cache_before['entries']),
              'global_micro': micro, 'global_batch': 64,
              'peak_allocated_bytes_per_device': torch.cuda.max_memory_allocated(device),
              'peak_reserved_bytes_per_device': torch.cuda.max_memory_reserved(device),
              'note': ('compile time only; this phase reports no throughput and its '
                       'first update is untimed by construction')}
    if d.rank == 0:
        Path(output).write_text(json.dumps(report, indent=2) + '\n')
    return report


def profile_update(d, model, parallel, cfg, loader, generator, device, output, rows=25):
    """One micro-step under the Torch profiler: where the steady-state GPU time goes.

    So one stage, and a single micro-step of one update. The table names the same
    kernels as a whole update at a thirty-second of the recording overhead, which
    is what let a full-update profile outlive its provider cap. It runs after the
    timed windows, so it never warms the measurement, and it writes its own table
    rather than a throughput number.
    """
    from torch.profiler import ProfilerActivity, profile
    staged = stage_update(cfg, loader, generator, staging=cfg.staging, device=device)
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                 profile_memory=False, record_shapes=False) as prof:
        inputs, targets, mask, count = staged.micro[0]
        with d.sync_context(parallel, len(staged.micro) == 1):
            with torch.autocast('cuda', dtype=torch.float16):
                loss = model_masked_loss(model, inputs, targets, mask,
                                          clean_inputs=targets if cfg.d1_supervision == 'all-blocks' else None)
            (loss.float() * count / staged.scored).backward()
        torch.cuda.synchronize(device)
    table = prof.key_averages().table(sort_by='device_time_total', row_limit=rows)
    Path(output).write_text(table + chr(10), encoding='utf-8')
    entries = [{'key': item.key, 'count': item.count,
                'device_time_total_microseconds': item.device_time_total,
                'cpu_time_total_microseconds': item.cpu_time_total}
               for item in prof.key_averages()][:rows]
    return {'table_path': str(output), 'top': entries}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bundle', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--world-size', type=int, default=1)
    p.add_argument('--micro', type=int, default=8)
    p.add_argument('--backend', choices=('chunk', 'chunk-tc'), default='chunk')
    p.add_argument('--fused', action='store_true')
    p.add_argument('--mode', choices=('uniform', 'full'), default='uniform')
    p.add_argument('--supervision', choices=('frontier', 'all-blocks'), default='frontier')
    p.add_argument('--warmup', type=int, default=4)
    p.add_argument('--window-updates', type=int, default=4)
    p.add_argument('--windows', type=int, default=3)
    p.add_argument('--wall-cap', type=float, default=600)
    p.add_argument('--staging', choices=('guarded', 'fast', 'prefetch', 'prebuilt'),
                   default='guarded')
    p.add_argument('--compile', action='store_true')
    p.add_argument('--compile-mode', choices=('default', 'max-autotune'), default='default')
    p.add_argument('--profile', type=Path)
    p.add_argument('--trace-warmup', action='store_true',
                   help='profile the untimed warmup and report where its seconds go; the '
                        'timed windows are untouched and its numbers are the timed ones')
    p.add_argument('--reference-device', action='store_true',
                   help='time a non-T4 host as a separate configuration; it cannot clear '
                        'the frozen 6,000 T4 stop')
    p.add_argument('--compile-only', action='store_true',
                   help='pay compilation outside a throughput budget; reports no throughput')
    a = p.parse_args()
    if a.compile_only:
        with d1_training_execution(a.supervision, 'cuda'):
            d = DistributedTraining(a.world_size, 'cuda')
            try:
                compile_only(d, a.bundle, a.out, a.micro, a.backend, a.fused, a.mode,
                             a.supervision, a.compile_mode, a.reference_device)
            finally:
                d.close()
        return
    run(a.bundle, a.out, a.world_size, a.micro, a.backend, a.fused, a.mode,
        a.warmup, a.window_updates, a.windows, a.wall_cap, a.supervision,
        a.staging, a.profile, a.compile, a.compile_mode, a.reference_device,
        a.trace_warmup)


if __name__ == '__main__':
    main()
