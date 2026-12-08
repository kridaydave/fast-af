import ast
import json
from pathlib import Path
import re
import zipfile

import pytest
import torch

from experiments.d1_two_t4.package import (NOTEBOOK, package, provenance_record,
                                           sources_sha256)
from experiments.d1_two_t4.qualify import (RECORD_PROCESSED_TOKENS_PER_SECOND, continuity,
                                           device_report, rng_state_equal, select_micro,
                                           summarize_candidate, summarize_windows, verdict_from,
                                           write_evidence)
from scripts.prepare_corpus import filehash, write_manifest
from scripts.train_diffusion import (SPECIAL_IDS, ShardLoader, TrainConfig, scaled_backward,
                                     stage_update)


T4_DEVICE = {'names': ['Tesla T4'], 'capabilities': [[7, 5]], 't4': True}
P100_DEVICE = {'names': ['Tesla P100-PCIE-16GB'], 'capabilities': [[6, 0]], 't4': False}


def fake_bundle(root):
    """A tiny bundle with the real context-1024 / 32000-vocabulary shape."""
    root.mkdir()
    splits = {}
    for name, sequences in (('train', 2), ('validation', 1)):
        tokens = sequences * 1024
        path = root / f'{name}-00000.u16'
        path.write_bytes(b'\x01\x00' * tokens)
        splits[name] = {'shards': [{'path': path.name, 'tokens': tokens,
                                    'sequences': sequences, 'sha256': filehash(path)}],
                        'tokens': tokens, 'sequences': sequences}
    write_manifest(root / 'manifest.json', {
        'schema': 'training-mixture/v1', 'seq_len': 1024, 'dtype': '<u2',
        'special_ids': SPECIAL_IDS, 'splits': splits})
    write_manifest(root / 'tokenizer_manifest.json', {
        'schema': 'tokenizer/v1', 'vocab_size': 32000, 'special_ids': SPECIAL_IDS})
    return root


def test_select_micro_uses_measured_peak_allocation_not_an_inherited_batch():
    total = 15_000_000_000
    rows = [{'micro_batch': 16, 'status': 'PASS', 'peak_allocated_bytes': int(0.95 * total),
             'optimizer_step_skipped': False},
            {'micro_batch': 8, 'status': 'PASS', 'peak_allocated_bytes': int(0.71 * total),
             'optimizer_step_skipped': False},
            {'micro_batch': 4, 'status': 'PASS', 'peak_allocated_bytes': int(0.41 * total),
             'optimizer_step_skipped': False}]
    chosen = select_micro(rows, total, world_size=2)
    assert chosen['micro_batch'] == 8 and chosen['grad_accum'] == 8
    assert chosen['per_device_micro'] == 4 and chosen['global_batch'] == 64
    single = select_micro(rows, total)
    assert single['micro_batch'] == 8 and single['per_device_micro'] == 8
    assert single['world_size'] == 1
    assert [row['micro_batch'] for row in chosen['rejected']] == [4, 16]
    assert chosen['peak_allocated_bytes'] == int(0.71 * total)


def test_select_micro_refuses_skipped_oom_or_over_margin_screens():
    total = 15_000_000_000
    for rows in ([{'micro_batch': 8, 'status': 'PASS', 'peak_allocated_bytes': 1,
                   'optimizer_step_skipped': True}],
                 [{'micro_batch': 8, 'status': 'OOM'}],
                 [{'micro_batch': 8, 'status': 'PASS', 'peak_allocated_bytes': total,
                   'optimizer_step_skipped': False}]):
        try:
            select_micro(rows, total)
        except ValueError:
            continue
        raise AssertionError(f'selection accepted {rows}')


def test_summarize_windows_divides_summed_counts_by_summed_seconds():
    windows = [{'seconds': 2.0, 'consumed': 30000, 'processed': 20000, 'scored': 500,
                'skipped': 0, 'peak_allocated_per_rank': 3, 'peak_reserved_per_rank': 4},
               {'seconds': 4.0, 'consumed': 60000, 'processed': 50000, 'scored': 1000,
                'skipped': 0, 'peak_allocated_per_rank': 5, 'peak_reserved_per_rank': 6}]
    summary = summarize_windows(windows)
    assert abs(summary['processed_tokens_per_second'] - 70000 / 6) < 1e-9
    assert summary['band'] == 'ABOVE_STOP_BELOW_GREEN_BAND'
    assert summary['peak_allocated_bytes'] == 5


def payload(tokens_seen=640, optimizer_steps=6):
    return {
        'step': 6, 'tokens_seen': tokens_seen, 'tokens_processed': 512,
        'tokens_scored': 64, 'loader': {'epoch': 0, 'position': 0, 'sequence': 0},
        'scheduler': {'last_epoch': optimizer_steps}, 'scaler': {'scale': 8.0},
        'corruption_rng': torch.tensor([3, 4], dtype=torch.int64),
        'rng': {'torch': torch.tensor([7], dtype=torch.int64), 'cuda': None},
        'distributed': {'ranks': [{'cpu': torch.tensor([1]), 'cuda': torch.tensor([2])},
                                  {'cpu': torch.tensor([5]), 'cuda': torch.tensor([6])}]},
        'model': {'w': torch.ones(2)},
        'optimizer': {'state': {0: {'exp_avg': torch.ones(2)}}},
    }


def test_continuity_requires_exact_counters_boundaries_and_rng():
    sequences = {'full': [1, 2, 3, 4, 5, 6], 'interrupted': [1, 2, 3, 4],
                 'restarted': [4, 5, 6]}
    boundary = {'interrupted_last': 'checkpoint-000003.pt',
                'interrupted_completed_exists': False,
                'restarted_final': 'checkpoint-000006.pt'}
    report = continuity(payload(), payload(), sequences, boundary)
    assert report['status'] == 'PASS' and report['failed'] == []
    assert report['rng_equal'] and report['tokens_seen'] == 640
    assert continuity(payload(), payload(tokens_seen=641), sequences)['failed'] == ['tokens_seen']
    assert continuity(payload(), payload(optimizer_steps=5), sequences)['failed'] == [
        'optimizer_steps', 'scheduler']
    single = {key: value for key, value in payload().items()
              if key not in ('distributed', 'corruption_rng')}
    assert continuity(single, single, sequences)['status'] == 'PASS'
    assert continuity(single, {**single, 'rng': {'torch': torch.tensor([9]), 'cuda': None}},
                      sequences)['failed'] == ['cpu_cuda_rng']
    shifted = {'full': [1, 2, 3, 4, 5, 6], 'interrupted': [1, 2, 3],
               'restarted': [4, 5, 6]}
    assert continuity(payload(), payload(), shifted)['failed'] == ['update_sequences']
    assert continuity(payload(), payload(), sequences, {**boundary, 'interrupted_last':
                                                        'checkpoint-000006.pt'})['failed'] == [
        'checkpoint_boundary']


def test_package_embeds_sources_and_a_verified_bundle_in_one_notebook(tmp_path):
    import base64
    import io
    import zipfile

    bundle = fake_bundle(tmp_path / 'bundle')
    out = package(bundle, tmp_path / 'package', 'kridaydave')
    notebook = json.loads((out / NOTEBOOK).read_text())
    assert notebook['nbformat'] == 4 and len(notebook['cells']) == 5
    for cell in notebook['cells']:
        if cell['cell_type'] == 'code':
            compile(''.join(cell['source']), '<notebook cell>', 'exec')
    metadata = json.loads((out / 'kernel-metadata.json').read_text())
    assert metadata['enable_gpu'] is True and metadata['enable_internet'] is False
    assert metadata['machine_shape'] == 'NvidiaTeslaT4'
    assert metadata['is_private'] is True
    assert notebook['metadata']['colab']['gpuType'] == 'T4'
    encoded = re.search(r"b64decode\(('(?:[^'\\]|\\.)*')\)",
                        ''.join(notebook['cells'][1]['source'])).group(1)
    archive = zipfile.ZipFile(io.BytesIO(base64.b64decode(ast.literal_eval(encoded))))
    names = set(archive.namelist())
    assert {'scripts/train_diffusion.py',
            'experiments/d1_two_t4/qualify.py',
            'probe-bundle/manifest.json',
            'probe-bundle/tokenizer_manifest.json'} <= names
    manifest = json.loads((out / 'package.json').read_text())
    assert manifest['bundle']['seq_len'] == 1024
    assert len(manifest['source_commit']) == 40
    build = json.loads(archive.read('BUILD.json'))
    assert build['source_commit'] == manifest['source_commit']
    assert manifest['sources']['experiments/d1_two_t4/qualify.py'] == filehash(
        Path(__file__).resolve().parents[1] / 'experiments/d1_two_t4/qualify.py')


def test_synthetic_fixture_is_labelled_and_reads_back(tmp_path):
    from experiments.d1_two_t4.synthetic_bundle import build
    from scripts.train_diffusion import ShardLoader, load_manifest, bundle_vocab

    bundle = tmp_path / 'fixture'
    build(bundle, train_sequences=8, validation_sequences=4)
    meta = load_manifest(bundle, verify_hashes=True)
    assert meta['scope'] == 'synthetic-qualification-fixture'
    assert bundle_vocab(bundle) == 32000 and meta['seq_len'] == 1024
    batch = next(ShardLoader(bundle, 'train', 2, 11, True, vocab=32000))
    assert batch.shape == (2, 1024) and int(batch.min()) >= 5


def test_rng_state_comparison_handles_cuda_device_lists():
    assert rng_state_equal(None, None)
    assert not rng_state_equal(torch.tensor([1]), None)
    assert rng_state_equal(torch.tensor([1, 2]), torch.tensor([1, 2]))
    assert not rng_state_equal(torch.tensor([1, 2]), torch.tensor([1, 3]))
    left = [torch.tensor([1]), torch.tensor([2])]
    right = [torch.tensor([1]), torch.tensor([2])]
    assert rng_state_equal(left, right)
    assert not rng_state_equal(left, [torch.tensor([1]), torch.tensor([9])])
    assert not rng_state_equal(left, [torch.tensor([1])])


def test_short_session_gate_uses_wall_pooling_and_reports_both_rates():
    windows = [{'seconds': seconds, 'consumed': 131072, 'processed': 262144,
                'scored': 65557, 'skipped': 0, 'peak_allocated_per_rank': 1,
                'peak_reserved_per_rank': 2}
               for seconds in (42.17, 42.72, 42.64)]
    summary = summarize_windows(windows, wall_seconds=149.93, warmup_seconds=21.0)
    assert summary['pooling'] == 'wall_seconds' and summary['duration'] == 'short'
    assert abs(summary['processed_tokens_per_second'] - 786432 / 149.93) < 1e-6
    assert abs(summary['steady_windows']['processed_tokens_per_second']
               - 786432 / 127.53) < 1e-6
    assert summary['band'] == 'BELOW_STOP_THRESHOLD'
    assert summary['bands'] == {'steady_windows': 'ABOVE_STOP_BELOW_GREEN_BAND',
                                'wall': 'BELOW_STOP_THRESHOLD'}
    assert abs(summary['untimed_seconds'] - (149.93 - 127.53)) < 1e-6
    long = summarize_windows(windows, wall_seconds=3600.0)
    assert long['pooling'] == 'timed_windows' and long['duration'] == 'long'
    assert long['band'] == 'ABOVE_STOP_BELOW_GREEN_BAND'


def test_staging_moves_the_same_ids_and_masks(tmp_path):
    """`fast` staging is the same draw, not a different one: one synchronize fewer."""
    from experiments.d1_two_t4.synthetic_bundle import build
    bundle = tmp_path / 'fixture'
    build(bundle, train_sequences=2, validation_sequences=1)
    cfg = TrainConfig(bundle=str(bundle), out='unused', profile='d1', mask_mode='blockwise',
                      d1_supervision='all-blocks', device='cpu', batch_size=1, grad_accum=2,
                      steps=1, warmup=0)
    runs = {}
    for staging in ('guarded', 'fast'):
        loader = ShardLoader(bundle, 'train', 1, 17, True, vocab=32000)
        generator = torch.Generator().manual_seed(1001)
        runs[staging] = stage_update(cfg, loader, generator, staging=staging, device='cpu')
    guarded, fast = runs['guarded'], runs['fast']
    assert (guarded.consumed, guarded.processed, guarded.scored) == \
           (fast.consumed, fast.processed, fast.scored)
    assert len(guarded.micro) == len(fast.micro) == 2
    for left, right in zip(guarded.micro, fast.micro):
        for index in range(3):
            assert torch.equal(left[index], right[index])
        assert left[3] == right[3]
    assert set(guarded.segments) == set(fast.segments) == {'ids', 'mask', 'count'}
    assert guarded.stage_seconds >= 0.0 and fast.stage_seconds >= 0.0


def test_candidate_summary_reports_both_poolings_band_and_deltas():
    windows = [{'window': index, 'seconds': seconds, 'gpu_seconds': seconds,
                'consumed': 131072, 'processed': 262144, 'scored': 65557, 'skipped': 0,
                'peak_allocated_per_rank': 10, 'peak_reserved_per_rank': 20,
                'updates': [{'seconds': seconds / 2, 'stage_seconds': 5.0,
                             'compute_seconds': seconds / 2 - 5.5, 'step_seconds': 0.5,
                             'stage_segments': {'ids': 1.0, 'mask': 3.0, 'count': 1.0}}
                            for _ in range(2)]}
               for index, seconds in enumerate((43.28, 42.74, 42.78))]
    benchmark = {'windows': windows, 'wall_seconds': 152.06, 'warmup_seconds': 23.26}
    spec = {'name': 'guard', 'staging': 'guarded', 'compile': False, 'allocator': None}
    row = summarize_candidate(spec, benchmark, total_memory=15_637_086_208)
    assert row['processed_input_tokens_per_second_pooling'] == 'wall_seconds'
    assert row['band'] == 'BELOW_STOP_THRESHOLD' and row['clears_stop'] is False
    assert abs(row['processed_input_tokens_per_second']
               - 786432 / 152.06) < 1e-6
    assert abs(row['delta_vs_record'] - (786432 / 152.06 - RECORD_PROCESSED_TOKENS_PER_SECOND)) < 1e-6
    assert 'delta_vs_baseline' not in row
    assert len(row['updates']) == 6 and row['updates'][0]['window'] == 0
    assert row['updates'][0]['stage_segments'] == {'ids': 1.0, 'mask': 3.0, 'count': 1.0}
    assert row['peak_margin_ok'] is True and row['numerics'].startswith('bit-identical')
    faster = summarize_candidate(spec, benchmark, total_memory=15_637_086_208,
                                 baseline=4000.0)
    assert abs(faster['delta_vs_baseline'] - (786432 / 152.06 - 4000.0)) < 1e-6


def test_prefetch_draws_the_same_micro_batches_as_inline(tmp_path):
    """Prefetch is one update ahead, so its ids, masks and counts are identical."""
    from experiments.d1_two_t4.synthetic_bundle import build
    from scripts.train_diffusion import Prefetch

    bundle = tmp_path / 'fixture'
    build(bundle, train_sequences=4, validation_sequences=1)
    cfg = TrainConfig(bundle=str(bundle), out='unused', profile='d1', mask_mode='blockwise',
                      d1_supervision='all-blocks', device='cpu', batch_size=1, grad_accum=2,
                      steps=1, warmup=0)
    loader = ShardLoader(bundle, 'train', 1, 17, False, vocab=32000)
    generator = torch.Generator().manual_seed(1001)
    inline, boundaries = [], []
    for _ in range(3):
        boundaries.append(loader.state_dict())
        inline.append(stage_update(cfg, loader, generator, staging='guarded', device='cpu'))
    loader = ShardLoader(bundle, 'train', 1, 17, False, vocab=32000)
    generator = torch.Generator().manual_seed(1001)
    pipeline = Prefetch(cfg, loader, generator, staging='guarded', device='cpu')
    ahead = [pipeline.next() for _ in range(3)]
    for left, right in zip(inline, ahead):
        assert (left.consumed, left.processed, left.scored) == \
               (right.consumed, right.processed, right.scored)
        for a, b in zip(left.micro, right.micro):
            assert a[3] == b[3] and all(torch.equal(a[i], b[i]) for i in range(3))
    # The cursor each update carries is its own boundary, not a live one: it equals
    # the inline loader's state as that update started, and the last one is not the
    # cursor the worker has already walked past.
    assert [row.cursor for row in ahead] == boundaries
    assert [(row['sequence'], row['position']) for row in boundaries] == [(0, 0), (2, 0), (0, 1)]
    assert inline[0].cursor is None and ahead[0].cursor is not None


def test_prebuilt_repeated_is_a_control_and_never_a_gate_verdict():
    """The reused-token control reports a rate and must never carry a gate verdict."""
    windows = [{'window': index, 'seconds': 22.0, 'consumed': 131072, 'processed': 262144,
                'scored': 65557, 'skipped': 0, 'peak_allocated_per_rank': 1,
                'peak_reserved_per_rank': 2}
               for index in range(3)]
    benchmark = {'windows': windows, 'wall_seconds': 90.0, 'warmup_seconds': 12.0}
    control = summarize_candidate({'name': 'prebuilt-repeated', 'staging': 'prebuilt',
                                   'compile': False, 'allocator': None, 'candidate': False},
                                  benchmark, total_memory=15_637_086_208)
    assert control['candidate'] is False and control['clears_stop'] is None
    assert control['gate_verdict'].startswith('not a candidate: reused tokens')
    assert control['processed_input_tokens_per_second'] > 0.0
    compiled = summarize_candidate({'name': 'compiled', 'staging': 'guarded', 'compile': True,
                                     'allocator': None}, benchmark, total_memory=15_637_086_208)
    assert compiled['candidate'] is True and compiled['clears_stop'] is True
    assert compiled['numerics'].startswith('changed configuration: Inductor')


def test_verdict_reads_the_peak_margin_from_the_candidate_row():
    """The gate reads the margin flag off the measured row, never inside its timing summary."""
    windows = [{'window': index, 'seconds': seconds, 'consumed': 131072, 'processed': 262144,
                'scored': 65557, 'skipped': 0, 'peak_allocated_per_rank': 10,
                'peak_reserved_per_rank': 20, 'updates': []}
               for index, seconds in enumerate((43.28, 42.74, 42.78))]
    benchmark = {'windows': windows, 'wall_seconds': 152.06, 'warmup_seconds': 23.26}
    spec = {'name': 'compiled', 'staging': 'guarded', 'compile': True, 'allocator': None}
    row = summarize_candidate(spec, benchmark, total_memory=15_637_086_208)
    assert row['peak_margin_ok'] is True and 'peak_margin_ok' not in row['throughput']
    status, throughput, verdict = verdict_from(row, {'status': 'PASS'}, T4_DEVICE)
    assert status == 'REJECT_BELOW_STOP_THRESHOLD' and verdict['status'] == status
    assert verdict['resume_exact'] is True and verdict['band'] == row['band']
    assert throughput is row['throughput']
    fast = summarize_candidate(spec, {'windows': windows, 'wall_seconds': 120.0,
                                      'warmup_seconds': 23.26},
                               total_memory=15_637_086_208)
    passed, _, verdict_pass = verdict_from(fast, {'status': 'PASS'}, T4_DEVICE)
    assert passed == 'PASS' and verdict_pass['status'] == 'PASS'
    tight = summarize_candidate(spec, benchmark, total_memory=11)
    assert tight['peak_margin_ok'] is False
    with pytest.raises(RuntimeError, match='85% device-memory margin'):
        verdict_from(tight, {'status': 'PASS'}, T4_DEVICE)


def test_a_backward_goes_through_the_scaler_and_the_compile_phase_uses_it():
    """`optimizer_step` unscales what `scaled_backward` scaled; a harness path cannot skip it."""
    scaler = torch.amp.GradScaler('cpu', enabled=False)
    weight = torch.tensor(2.0, requires_grad=True)
    scaled_backward(scaler, weight * 3.0)
    assert weight.grad is not None and float(weight.grad) == 3.0
    source = Path(__file__).resolve().parents[1] / 'scripts' / 'benchmark_d1_parallel.py'
    text = source.read_text()
    compile_phase = text.split('def compile_only', 1)[1]
    assert ('scaled_backward(scaler, loss.float() * count / staged.scored)'
            in compile_phase)


def test_a_non_t4_host_is_a_separate_configuration_and_cannot_clear_the_t4_stop():
    """The frozen stop is a T4 number: name the card and refuse the claim, don't refuse the run."""
    windows = [{'window': index, 'seconds': seconds, 'consumed': 131072, 'processed': 262144,
                'scored': 65557, 'skipped': 0, 'peak_allocated_per_rank': 10,
                'peak_reserved_per_rank': 20, 'updates': []}
               for index, seconds in enumerate((18.0, 17.9, 17.8))]
    benchmark = {'windows': windows, 'wall_seconds': 60.0, 'warmup_seconds': 23.26}
    row = summarize_candidate({'name': 'guard', 'staging': 'guarded', 'compile': False,
                               'allocator': None}, benchmark, total_memory=15_637_086_208)
    assert row['band'] != 'BELOW_STOP_THRESHOLD'
    with pytest.raises(RuntimeError, match='not a Tesla T4'):
        device_report({'devices': [{'name': 'Tesla P100-PCIE-16GB', 'capability': [6, 0],
                                    'total_memory': 17_000_000_000}]})
    assert device_report({'devices': [{'name': 'Tesla P100-PCIE-16GB', 'capability': [6, 0],
                                       'total_memory': 17_000_000_000}]}, reference=True) \
        == P100_DEVICE
    status, _, verdict = verdict_from(row, {'status': 'PASS'}, P100_DEVICE)
    assert status == 'REFERENCE_ONLY_DEVICE' and verdict['clears_t4_stop'] is False
    assert verdict['device'] == 'Tesla P100-PCIE-16GB'
    t4_status, _, t4_verdict = verdict_from(row, {'status': 'PASS'}, T4_DEVICE)
    assert t4_status == 'PASS' and t4_verdict['clears_t4_stop'] is True


def test_kaggle_package_embeds_the_kit_names_the_device_and_keeps_the_bound(tmp_path):
    """A Kaggle kernel gets the same batch and caps, one pinned T4, and the card named."""
    from experiments.d1_two_t4.kaggle import (KERNEL, METADATA, NOTEBOOK,
                                              package as package_kaggle)
    from experiments.d1_two_t4.synthetic_bundle import build

    bundle = tmp_path / 'fixture'
    build(bundle, train_sequences=4, validation_sequences=1)

    script_dir = package_kaggle(bundle, tmp_path / 'kernel')
    metadata = json.loads((script_dir / METADATA).read_text())
    assert metadata['kernel_type'] == 'script' and metadata['enable_gpu'] is True
    assert metadata['enable_internet'] is False and metadata['is_private'] is True
    assert metadata['code_file'] == KERNEL and metadata['dataset_sources'] == []
    source = (script_dir / KERNEL).read_text()
    assert 'CUDA_VISIBLE_DEVICES"] = "0"' in source
    assert 'gpus present' in source and '"unused"' in source
    assert 'nvidia-smi' in source and 'torch.__version__' in source
    assert 'cannot clear the T4 bar' in source
    assert '"--job-cap", str(JOB_CAP)' in source and 'JOB_CAP = 1100' in source
    assert 'ATTEMPT_CAP = 1200' in source and 'STATUS:' in source
    record = json.loads((script_dir / 'package.json').read_text())
    assert record['mode'] == 'script' and record['gpus_pinned'] == 1
    from experiments.d1_two_t4 import kaggle
    assert record['phase_caps'] == {'compile': kaggle.COMPILE_CAP,
                                    'throughput': kaggle.THROUGHPUT_CAP, 'job': kaggle.GATE_JOB_CAP}
    assert record['stop_processed_tokens_per_second'] == kaggle.STOP_PROCESSED_TOKENS_PER_SECOND
    assert record['bundle'] == 'embedded' and record['reference_device'] is False
    assert len(record['source_commit']) == 40

    notebook_dir = package_kaggle(bundle, tmp_path / 'notebook', mode='notebook')
    notebook = json.loads((notebook_dir / NOTEBOOK).read_text())
    for index, cell in enumerate(c for c in notebook['cells'] if c['cell_type'] == 'code'):
        compile(''.join(cell['source']), f'<kaggle cell {index}>', 'exec')
    markdown = ''.join(''.join(cell['source']) for cell in notebook['cells']
                       if cell['cell_type'] == 'markdown')
    assert 'Tesla T4' in markdown and 'REFERENCE_ONLY_DEVICE' in markdown
    assert 'no dataset and no internet' in ' '.join(markdown.split())


def test_the_evidence_zip_carries_the_host_record_and_the_source_hash():
    """A rate without its card, torch build and embedded-tree hash is not evidence."""
    import tempfile
    run = Path(tempfile.mkdtemp()) / 'run'
    run.mkdir()
    (run / 'qualification.json').write_text('{"status": "PASS"}\n')
    (run / 'phases.json').write_text('[]\n')
    (run / 'ignored.bin').write_bytes(b'not carried')
    evidence = write_evidence(run)                       # no host record yet
    with zipfile.ZipFile(evidence) as archive:
        assert sorted(archive.namelist()) == ['phases.json', 'qualification.json']
    (run.parent / 'host.json').write_text('{"gpu": {"visible": 1}}\n')
    evidence = write_evidence(run)
    with zipfile.ZipFile(evidence) as archive:
        assert 'host.json' in archive.namelist()

    files = {'a.py': b'one', 'b.py': b'two'}
    first = sources_sha256(files)
    assert first == sources_sha256(dict(reversed(list(files.items()))))
    assert first != sources_sha256({'a.py': b'one', 'b.py': b'two '})
    record = provenance_record(files)
    assert record['sources_sha256'] == first and record['files'] == 2
    assert record['git_dirty'] in (True, False, None)


def test_inductor_cache_counts_say_whether_a_warmup_recompiled(tmp_path, monkeypatch):
    """The warmup's cache delta is the fact that separates a warm start from a recompile."""
    from scripts.benchmark_d1_parallel import fx_cache_stats

    monkeypatch.delenv('TORCHINDUCTOR_CACHE_DIR', raising=False)
    assert fx_cache_stats() == {'dir': None, 'entries': None}
    cache = tmp_path / 'cache'
    (cache / 'sub').mkdir(parents=True)
    (cache / 'one').write_text('x')
    monkeypatch.setenv('TORCHINDUCTOR_CACHE_DIR', str(cache))
    assert fx_cache_stats()['entries'] == 1
    (cache / 'sub' / 'two').write_text('y')
    assert fx_cache_stats()['entries'] == 2


def test_the_amortised_configuration_reports_a_rate_and_no_threshold(tmp_path):
    """18 timed updates, both poolings, and clears_stop None: a named configuration, no bar."""
    from experiments.d1_two_t4.amortised import (CONFIGURATION, TIMED_UPDATES,
                                                 condition_row)
    windows = [{'window': index, 'seconds': 42.0, 'gpu_seconds': 42.0, 'consumed': 131072,
                'processed': 262144, 'scored': 65557, 'skipped': 0,
                'peak_allocated_per_rank': 10, 'peak_reserved_per_rank': 20,
                'updates': [{'seconds': 7.0, 'stage_seconds': 0.02,
                             'compute_seconds': 6.9, 'step_seconds': 0.04}
                            for _ in range(6)]}
               for index in range(3)]
    benchmark = {'windows': windows, 'timed_seconds': 126.0, 'warmup_seconds': 6.0,
                 'fx_cache': {'added_by_warmup': 0}}
    row = condition_row('compiled', benchmark, seconds_including_untimed=180.0)
    assert row['timed_updates'] == TIMED_UPDATES == 18
    assert row['processed_tokens'] == 786432
    assert abs(row['processed_input_tokens_per_second_wall'] - 786432 / 126.0) < 1e-9
    assert abs(row['processed_input_tokens_per_second_steady_windows'] - 262144 / 42.0) < 1e-9
    assert row['clears_stop'] is None and row['gate_verdict'].startswith('named configuration')
    assert row['timed_seconds_per_update'] == 7.0 and len(row['updates']) == TIMED_UPDATES
    # The row's own seconds, not its window's: 154.69 repeated six times is what a
    # reader of the first amortised run's rows actually saw.
    assert row['updates'][0]['seconds'] == 7.0
    assert row['updates'][0]['window_seconds'] == 42.0
    assert row['fx_cache'] == {'added_by_warmup': 0}
    assert CONFIGURATION.startswith('compiled-amortised')


def test_the_amortised_note_is_built_from_its_own_update_count():
    """Prose that disagrees with the field beside it is the record contradicting itself."""
    import re

    from experiments.d1_two_t4.amortised import NOTE, TIMED_UPDATES

    assert re.findall(r'\d+', NOTE) == [str(TIMED_UPDATES)]


def test_the_kernel_can_run_the_amortised_task_instead_of_the_gate(tmp_path):
    """A task switch, not a second gate: the amortised kernel asserts no stop and keeps caps."""
    from experiments.d1_two_t4.kaggle import KERNEL, package as package_kaggle
    from experiments.d1_two_t4.synthetic_bundle import build

    bundle = tmp_path / 'fixture'
    build(bundle, train_sequences=4, validation_sequences=1)
    out = package_kaggle(bundle, tmp_path / 'kit', task='amortised')
    source = (out / KERNEL).read_text()
    compile(source, KERNEL, 'exec')
    assert "TASK = 'amortised'" in source
    assert 'experiments.d1_two_t4.amortised' in source
    assert 'experiments.d1_two_t4.qualify' in source   # the hardware probe still comes from it
    assert 'amortised.json' in source
    record = json.loads((out / 'package.json').read_text())
    assert record['task'] == 'amortised'
    from experiments.d1_two_t4 import kaggle
    from experiments.d1_two_t4.amortised import JOB_CAP, PHASE_CAPS
    assert record['phase_caps'] == {'compile': PHASE_CAPS['compile'], 'guard': PHASE_CAPS['guard'],
                                    'compiled': PHASE_CAPS['compiled'], 'job': JOB_CAP}
    assert record['stop_processed_tokens_per_second'] == kaggle.STOP_PROCESSED_TOKENS_PER_SECOND


def test_the_amortised_arguments_pass_the_probes_own_validation(tmp_path):
    """The missing unit: the argv this configuration builds must satisfy the instrument.

    An 870 s wall cap was passed into a 600 s ceiling and the phase died before loading
    a model. This test asks the probe's validator about the exact arguments instead of
    asking a bigger number.
    """
    import argparse
    from experiments.d1_two_t4.amortised import (PHASE_CAPS, condition_arguments,
                                                 wall_cap_for)
    from scripts.benchmark_d1_parallel import WALL_CAP_CEILING, validate_settings

    assert WALL_CAP_CEILING == 600
    for name in ('guard', 'compiled'):
        argv = condition_arguments(tmp_path/'bundle', tmp_path/f'{name}.json', 2, 'chunk-tc',
                                   PHASE_CAPS[name], ['--staging', 'guarded'])
        parser = argparse.ArgumentParser()
        parser.add_argument('--wall-cap', type=float)
        parser.add_argument('--warmup', type=int)
        parser.add_argument('--windows', type=int)
        parser.add_argument('--window-updates', type=int)
        parser.add_argument('--micro', type=int)
        parser.add_argument('--world-size', type=int)
        parsed, _ = parser.parse_known_args(argv[1:])
        assert parsed.wall_cap == 600 and parsed.wall_cap <= WALL_CAP_CEILING
        validate_settings(world_size=parsed.world_size, micro=parsed.micro,
                          warmup=parsed.warmup, window_updates=parsed.window_updates,
                          windows=parsed.windows, wall_cap=parsed.wall_cap, mode='uniform',
                          supervision='all-blocks', staging='guarded',
                          compile_mode='default')
    assert wall_cap_for(630) == 600 and wall_cap_for(400) == 370
    with pytest.raises(ValueError, match='invalid bounded probe settings'):
        validate_settings(world_size=1, micro=2, warmup=1, window_updates=8, windows=3,
                          wall_cap=870, mode='uniform', supervision='all-blocks',
                          staging='guarded', compile_mode='default')


def test_the_warmup_trace_buckets_events_and_reports_only_moved_counters():
    """A graph break has to be visible: counters that did not move are the zero-recompile witness."""
    from scripts.benchmark_d1_parallel import counter_delta, warmup_categories

    assert counter_delta({'stats.frames': 1, 'stats.unique_graphs': 1},
                         {'stats.frames': 1, 'stats.unique_graphs': 4}) == {'stats.unique_graphs': 3}
    assert counter_delta(None, {'stats.frames': 1}) is None
    events = [{'name': 'TorchDynamo cache lookup', 'cpu_self_s': 3.0, 'cuda_self_s': 0.0},
              {'name': 'triton_poi_fused_add_0', 'cpu_self_s': 0.1, 'cuda_self_s': 2.0},
              {'name': 'aten::mm', 'cpu_self_s': 0.5, 'cuda_self_s': 0.2}]
    totals = warmup_categories(events)
    assert totals['dynamo'] == 3.0 and totals['triton'] == 2.0 and totals['other'] == 0.5


def test_the_warmup_diagnostics_carry_the_trace_and_the_second_process(tmp_path):
    """Where the warmup's seconds went, and whether a repeat against the same cache pays them again."""
    import json

    from experiments.d1_two_t4.amortised import diagnostics_row

    (tmp_path / 'compiled.json').write_text(json.dumps({
        'warmup_seconds': 198.65, 'fx_cache': {'added_by_warmup': 2},
        'windows': [{'window': 0, 'seconds': 42.7, 'fx_cache_added_in_window': 0,
                     'dynamo_in_window': {}},
                    {'window': 1, 'seconds': 41.05, 'fx_cache_added_in_window': 1,
                     'dynamo_in_window': {'stats.unique_graphs': 1}}]}))
    (tmp_path / 'warmup-trace.json').write_text(json.dumps({
        'warmup_trace': {'seconds_under_profiler': 231.0, 'categories': {'dynamo': 4.0}}}))
    (tmp_path / 'compiled-again.json').write_text(json.dumps({
        'warmup_seconds': 197.9, 'fx_cache': {'added_by_warmup': 0},
        'windows': [{'window': 0, 'seconds': 42.0}]}))
    row = diagnostics_row(tmp_path / 'compiled.json', tmp_path / 'warmup-trace.json', 0,
                          tmp_path / 'compiled-again.json', 0)
    assert row['first_process']['warmup_seconds'] == 198.65
    assert row['timed_windows_added_cache_entries'] == 1
    assert row['timed_windows_dynamo_changes'] == 1
    assert row['second_process']['warmup_seconds'] == 197.9
    assert row['second_process']['fx_cache_added_by_warmup'] == 0
    assert row['trace']['categories'] == {'dynamo': 4.0}


def test_a_failed_diagnostic_reports_nothing_rather_than_a_zero(tmp_path):
    """A diagnostic that did not run is null, not 0: a zero here would read as 'no recompiles'."""
    from experiments.d1_two_t4.amortised import diagnostics_row

    row = diagnostics_row(tmp_path / 'missing.json', tmp_path / 'missing-trace.json', 1,
                          tmp_path / 'missing-again.json', 124)
    assert row['first_process'] is None and row['second_process'] is None and row['trace'] is None
    assert row['timed_windows_added_cache_entries'] is None


def test_the_frozen_stop_is_typed_once_and_here():
    """6,000 processed tokens/s is the person's frozen stop: this is the only literal.

    Everything else — the package's published record, the gate's verdict, the tests —
    reads this constant, so moving the stop is one edit and not a hunt for copies.
    """
    from experiments.d1_two_t4.qualify import STOP_PROCESSED_TOKENS_PER_SECOND

    assert STOP_PROCESSED_TOKENS_PER_SECOND == 6000.0
