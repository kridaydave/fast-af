import json
import sys
from pathlib import Path

import pytest

from scripts.run_controls import (CHECKPOINT_GLOB, EXPORT_SCHEMA, PROVIDER_SESSION_CAP_MINUTES,
                                  RETENTION_SCHEMA, CheckpointStore, ControlError, ExportError,
                                  ExportSink, QuotaExceeded, QuotaSnapshot, RetentionPolicy,
                                  WallTimeController, WeeklyLedger, read_quota_snapshot,
                                  select_retained, sha256_file, write_run_progress)

VERIFY = Path(__file__).resolve().parent.parent / '.verify'


class FakeClock:
    """A clock the test moves by hand."""

    def __init__(self, now=1000.0):
        self.now = float(now)

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += float(seconds)


def checkpoint(root, step, val=None, payload=b'weights'):
    """One checkpoint file and its SHA-256 sidecar, as save_checkpoint writes them."""
    path = Path(root) / f'checkpoint-{step:06d}.pt'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload + str(step).encode())
    path.with_name(path.name + '.sha256').write_text(f'{sha256_file(path)}  {path.name}\n')
    return path


def entries(*rows):
    return [{'name': f'checkpoint-{step:06d}.pt', 'step': step, 'tokens_seen': step * 4096,
             'val_masked_ce': value} for step, value in rows]


def snapshot(used_hours=0.0, allowed_hours=30.0, next_reset_utc='2026-12-11T00:00:00+00:00'):
    return QuotaSnapshot(allowed_hours=allowed_hours, used_hours=used_hours, reserved_hours=0.0,
                         next_reset_utc=next_reset_utc, checked_utc='2026-12-04T00:00:00+00:00')


def test_retention_policy_rejects_incoherent_knobs():
    with pytest.raises(ControlError, match='keep_last must be >= 1'):
        RetentionPolicy(keep_last=0)
    with pytest.raises(ControlError, match='keep_every must be a nonnegative integer'):
        RetentionPolicy(keep_every=-1)
    with pytest.raises(ControlError, match='keep_best must be a nonnegative integer'):
        RetentionPolicy(keep_best=True)


def test_selection_keeps_last_best_and_every_k_exactly():
    rows = entries((2, 8.0), (4, 6.0), (6, 7.0), (8, 5.5), (10, 9.0), (12, 4.0))
    assert select_retained(rows, RetentionPolicy(keep_last=1, keep_best=0)) == [
        'checkpoint-000012.pt']
    assert select_retained(rows, RetentionPolicy(keep_last=2, keep_best=1, keep_every=0)) == [
        'checkpoint-000010.pt', 'checkpoint-000012.pt']
    assert select_retained(rows, RetentionPolicy(keep_last=1, keep_best=0, keep_every=4)) == [
        'checkpoint-000004.pt', 'checkpoint-000008.pt', 'checkpoint-000012.pt']
    # An unscored checkpoint is never the best, and ties go to the earlier step.
    unscored = [{'name': 'checkpoint-000014.pt', 'step': 14, 'val_masked_ce': None},
                {'name': 'checkpoint-000012.pt', 'step': 12, 'val_masked_ce': 4.0},
                {'name': 'checkpoint-000006.pt', 'step': 6, 'val_masked_ce': 4.0}]
    assert select_retained(unscored, RetentionPolicy(keep_last=1, keep_best=1)) == [
        'checkpoint-000006.pt', 'checkpoint-000014.pt']
    assert select_retained([], RetentionPolicy()) == []


def test_store_prunes_exactly_the_dropped_files_and_records_them(tmp_path):
    out = tmp_path / 'run'
    for step in (2, 4, 6):
        checkpoint(out, step)
    (out / 'config.json').write_text('{}')
    store = CheckpointStore(out, RetentionPolicy(keep_last=2, keep_best=0))
    store.record('checkpoint-000002.pt', 2, 8192)
    store.record('checkpoint-000004.pt', 4, 16384)
    store.record('checkpoint-000006.pt', 6, 24576)
    verified = []
    result = store.apply(lambda path: verified.append(path.name))
    assert result == {'kept': ['checkpoint-000004.pt', 'checkpoint-000006.pt'],
                      'pruned': ['checkpoint-000002.pt']}
    assert verified == ['checkpoint-000006.pt']
    assert sorted(path.name for path in out.glob(CHECKPOINT_GLOB)) == [
        'checkpoint-000004.pt', 'checkpoint-000006.pt']
    assert not (out / 'checkpoint-000002.pt.sha256').exists()
    assert (out / 'config.json').exists()
    index = json.loads((out / 'retention.json').read_text())
    assert index['schema'] == RETENTION_SCHEMA
    assert [entry['name'] for entry in index['pruned']] == ['checkpoint-000002.pt']
    assert store.summary() == {'kept': ['checkpoint-000004.pt', 'checkpoint-000006.pt'],
                               'pruned': ['checkpoint-000002.pt']}
    assert not list(out.glob('*.tmp'))


def test_store_deletes_nothing_when_the_newest_does_not_verify(tmp_path):
    out = tmp_path / 'run'
    for step in (2, 4, 6):
        checkpoint(out, step)
    store = CheckpointStore(out, RetentionPolicy(keep_last=1, keep_best=0))

    def broken(path):
        raise ValueError(f'checkpoint checksum mismatch: {path}')

    with pytest.raises(ValueError, match='checksum mismatch'):
        store.apply(broken)
    assert len(list(out.glob(CHECKPOINT_GLOB))) == 3
    assert len(list(out.glob('*.sha256'))) == 3


def test_store_adopts_unknown_files_without_a_score(tmp_path):
    out = tmp_path / 'run'
    checkpoint(out, 2)
    checkpoint(out, 4)
    store = CheckpointStore(out, RetentionPolicy(keep_last=1, keep_best=0))
    kept, pruned = store.plan()
    assert kept == ['checkpoint-000004.pt'] and pruned == ['checkpoint-000002.pt']
    assert store.entries['checkpoint-000002.pt']['val_masked_ce'] is None


def test_quota_snapshot_reads_the_shapes_the_repo_records(tmp_path):
    weekly = read_quota_snapshot(VERIFY / 'd1-t4-parallel' / 'weekly-budget.json')
    assert weekly.allowed_hours == 30.0 and weekly.used_hours == pytest.approx(0.05258)
    assert weekly.remaining_hours == pytest.approx(29.94742)
    assert weekly.next_reset_utc == '2026-11-21T00:00:00'
    assert weekly.reset_utc_assumed is True
    # Flat shapes are read too, but these two recordings carry no reset time, so
    # neither can seed a ledger: usage would never renew.
    for name in ('d1-two-t4-dense/weekly-quota.json', 'd1-two-t4-dense/current-quota.json'):
        with pytest.raises(ControlError, match='no next reset time'):
            read_quota_snapshot(VERIFY / name)
    flat = tmp_path / 'flat.json'
    flat.write_text(json.dumps({'weekly_allowed_h': 30.0, 'weekly_used_h': 4.0,
                                'provider_reserved_h': 0.5,
                                'refresh_utc': '2026-12-10T00:00:00+00:00'}))
    parsed = read_quota_snapshot(flat)
    assert parsed.remaining_hours == pytest.approx(25.5) and parsed.reset_utc_assumed is False


def test_quota_snapshot_reads_a_naive_reset_as_utc_and_rejects_a_zero_allowance(tmp_path):
    path = tmp_path / 'q.json'
    path.write_text(json.dumps({'snapshot': {'allowed_weekly_hours': 30.0,
                                             'used_this_week_hours': 1.0,
                                             'next_reset_utc': '2026-12-11T00:00:00'}}))
    assert read_quota_snapshot(path).reset_utc_assumed is True
    path.write_text(json.dumps({'snapshot': {'allowed_weekly_hours': 0.0,
                                             'used_this_week_hours': 0.0,
                                             'next_reset_utc': '2026-12-11T00:00:00+00:00'}}))
    with pytest.raises(ControlError, match='allowed_hours must be > 0'):
        read_quota_snapshot(path)


def test_ledger_refuses_a_stage_the_allowance_cannot_cover(tmp_path):
    path = tmp_path / 'ledger.json'
    ledger = WeeklyLedger(path, snapshot(used_hours=29.9))
    assert ledger.remaining_hours == pytest.approx(0.1)
    with pytest.raises(QuotaExceeded, match='exceeds the 0.1000 h left'):
        ledger.admit('stage-a', 0.5, kind='training')
    assert ledger.remaining_hours == pytest.approx(0.1)  # a refusal consumes nothing
    refused = json.loads(path.read_text())
    assert [entry['state'] for entry in refused['entries']] == ['refused']
    assert refused['window'] == '2026-12-11T00:00:00+00:00'

    with pytest.raises(ControlError, match='charge kind must be one of'):
        ledger.admit('stage-a', 0.05, kind='validation')
    with pytest.raises(ControlError, match='positive number of hours'):
        ledger.admit('stage-a', 0.0)

    ledger.admit('stage-a', 0.05, kind='training')
    assert ledger.remaining_hours == pytest.approx(0.05)
    with pytest.raises(QuotaExceeded, match='exceeds the 0.0500 h left'):
        ledger.admit('stage-b', 0.06, kind='evaluation')


def test_ledger_settle_replaces_the_reservation_with_the_actual_charge(tmp_path):
    path = tmp_path / 'ledger.json'
    ledger = WeeklyLedger(path, snapshot(used_hours=1.0))
    ledger.admit('session', 0.5)
    entry = ledger.settle('session', 0.02, parts={'training': 0.015, 'evaluation': 0.004,
                                                  'transfer': 0.001})
    assert entry['state'] == 'charged' and entry['kind'] == 'training'
    state = json.loads(path.read_text())
    assert [item['state'] for item in state['entries']] == ['charged']
    assert state['remaining_hours'] == pytest.approx(30.0 - 1.0 - 0.02)
    assert state['entries'][0]['parts'] == {'training': 0.015, 'evaluation': 0.004,
                                            'transfer': 0.001}
    with pytest.raises(ControlError, match='must sum to the session hours'):
        ledger.settle('session', 0.02, parts={'training': 0.001})
    with pytest.raises(ControlError, match='unknown charge parts'):
        ledger.settle('session', 0.02, parts={'setup': 0.02})
    failed = WeeklyLedger(path, snapshot(used_hours=1.0))
    assert failed.settle('crash', 0.03, failed=True)['kind'] == 'failed'


def test_ledger_does_not_carry_a_previous_weeks_usage(tmp_path):
    path = tmp_path / 'ledger.json'
    first = WeeklyLedger(path, snapshot(used_hours=1.0, next_reset_utc='2026-12-11T00:00:00+00:00'))
    first.admit('session', 0.5)
    first.settle('session', 0.25)
    assert first.remaining_hours == pytest.approx(28.75)

    renewed = WeeklyLedger(path, snapshot(used_hours=0.0, next_reset_utc='2026-12-18T00:00:00+00:00'))
    assert renewed.charged_hours == 0.0 and renewed.remaining_hours == pytest.approx(30.0)
    assert renewed.state['window'] == '2026-12-18T00:00:00+00:00'
    assert renewed.state['previous_windows'] == [
        {'window': '2026-12-11T00:00:00+00:00', 'charged_hours': 0.25}]
    assert json.loads(path.read_text())['entries'] == []


def test_wall_time_controller_stops_ahead_of_the_provider_cap():
    clock = FakeClock()
    controller = WallTimeController(90.0, clock=clock)
    assert controller.budget_seconds == 90 * 60
    clock.advance(3000.0)
    assert controller.elapsed_seconds() == pytest.approx(3000.0)
    assert controller.should_stop(1000.0) is False   # 4000 s still fits under 5400 s
    assert controller.should_stop(2401.0) is True    # 5401 s would cross the budget
    assert controller.should_stop(2400.0) is False   # exactly the budget is still allowed
    controller.mark()
    clock.advance(2400.0)
    assert controller.interval_seconds() == pytest.approx(2400.0)
    assert controller.should_stop(3000.0) is True
    assert controller.should_stop(0.0) is False


def test_wall_time_controller_refuses_a_budget_at_or_past_the_cap():
    with pytest.raises(ControlError, match='provider session cap'):
        WallTimeController(PROVIDER_SESSION_CAP_MINUTES)
    with pytest.raises(ControlError, match='provider session cap'):
        WallTimeController(PROVIDER_SESSION_CAP_MINUTES + 60)
    with pytest.raises(ControlError, match='positive number of minutes'):
        WallTimeController(0.0)


def test_export_sink_copies_verifies_and_manifests(tmp_path):
    run = tmp_path / 'run'
    path = checkpoint(run, 4, val=1.5)
    sink = ExportSink(directory=str(tmp_path / 'drive'))
    entry = sink.export(path, step=4, tokens_seen=16384, sha256=sha256_file(path))
    assert entry['delivered'] is True and entry['step'] == 4
    assert (tmp_path / 'drive' / 'checkpoint-000004.pt').read_bytes() == path.read_bytes()
    manifest = json.loads((tmp_path / 'drive' / 'manifest.json').read_text())
    assert manifest['schema'] == EXPORT_SCHEMA
    assert [item['name'] for item in manifest['entries']] == ['checkpoint-000004.pt']
    assert manifest['entries'][0]['sha256'] == sha256_file(path)
    assert sink.verify() == {'ok': ['checkpoint-000004.pt'], 'missing': [], 'mismatched': [],
                             'unverifiable': []}
    assert not list((tmp_path / 'drive').glob('*.tmp'))

    (tmp_path / 'drive' / 'checkpoint-000004.pt').write_bytes(b'tampered')
    assert sink.verify()['mismatched'] == ['checkpoint-000004.pt']
    with pytest.raises(ExportError, match='checksum mismatch before export'):
        sink.export(path, step=4, tokens_seen=16384, sha256='0' * 64)


def test_export_sink_rejects_incoherent_configuration(tmp_path):
    with pytest.raises(ControlError, match='exactly one of directory or command'):
        ExportSink(directory=str(tmp_path), command='cp {path} .')
    with pytest.raises(ControlError, match='exactly one of directory or command'):
        ExportSink()
    with pytest.raises(ControlError, match='must name the checkpoint as'):
        ExportSink(command='cp file .', manifest=str(tmp_path / 'm.json'))
    with pytest.raises(ControlError, match='needs an explicit manifest path'):
        ExportSink(command='cp {path} .')
    assert ExportSink(directory=str(tmp_path)).manifest_path == tmp_path / 'manifest.json'


@pytest.mark.skipif(sys.platform == 'win32', reason='the command sink test uses cp')
def test_export_sink_command_hook_delivers_and_marks_failures(tmp_path):
    run = tmp_path / 'run'
    path = checkpoint(run, 6)
    remote = tmp_path / 'remote'
    remote.mkdir()
    sink = ExportSink(command=f'cp {{path}} {remote}', manifest=str(run / 'export.jsonl'))
    entry = sink.export(path, step=6, tokens_seen=24576)
    assert entry['delivered'] is True and entry['exit_code'] == 0
    assert (remote / 'checkpoint-000006.pt').exists()
    assert sink.verify()['unverifiable'] == ['checkpoint-000006.pt']

    bad = ExportSink(command='cp {path} ' + str(tmp_path / 'missing') + '/nope',
                     manifest=str(run / 'bad.jsonl'))
    with pytest.raises(ExportError, match='export command failed with'):
        bad.export(path, step=6, tokens_seen=24576)


def test_run_progress_record_is_written_atomically(tmp_path):
    path = write_run_progress(tmp_path, bundle='/b', label='session', step=3, tokens_seen=12288,
                              session_stopped=True)
    state = json.loads(Path(path).read_text())
    assert state['step'] == 3 and state['session_stopped'] is True and state['bundle'] == '/b'
    assert state['schema'] == 'run-progress/v1'
    assert list(tmp_path.glob('*.tmp')) == []


def test_provider_line_snapshot_names_its_provider_and_unit(tmp_path):
    path = tmp_path / 'quota-colab.json'
    path.write_text(json.dumps({'provider': 'colab', 'unit': 'Colab session wall-clock hours',
                                'allowed_hours': 4.0, 'used_hours': 0.5,
                                'next_reset_utc': '2026-12-05T00:00:00+00:00'}))
    parsed = read_quota_snapshot(path)
    assert parsed.provider == 'colab' and parsed.unit == 'Colab session wall-clock hours'
    assert parsed.format == 'provider-line' and parsed.remaining_hours == pytest.approx(3.5)
    assert read_quota_snapshot(path, format='provider-line').provider == 'colab'
    with pytest.raises(ControlError, match='unknown quota snapshot format'):
        read_quota_snapshot(path, format='nope')
    path.write_text(json.dumps({'allowed_hours': 4.0, 'used_hours': 0.5,
                                'next_reset_utc': '2026-12-05T00:00:00+00:00'}))
    with pytest.raises(ControlError, match='provider-line snapshot names its provider and unit'):
        read_quota_snapshot(path, format='provider-line')


def test_a_ledger_never_mixes_two_providers_units(tmp_path):
    path = tmp_path / 'ledger.json'
    kaggle = WeeklyLedger(path, snapshot(used_hours=1.0))
    kaggle.admit('session', 0.25)
    other = QuotaSnapshot(allowed_hours=4.0, used_hours=0.5,
                          next_reset_utc='2026-12-05T00:00:00+00:00',
                          provider='colab', unit='Colab session wall-clock hours',
                          format='provider-line')
    with pytest.raises(ControlError, match="holds 'kaggle' .* not 'colab'"):
        WeeklyLedger(path, other)


def test_controller_takes_the_provider_cap_and_refuses_a_budget_at_it():
    controller = WallTimeController(200.0, cap_minutes=240.0)
    assert controller.cap_minutes == 240.0 and controller.budget_seconds == 200 * 60
    assert controller.describe()['provider_session_cap_minutes'] == 240.0
    with pytest.raises(ControlError, match='below the 240-minute provider session cap'):
        WallTimeController(240.0, cap_minutes=240.0)
    with pytest.raises(ControlError, match='provider session cap must be a positive number'):
        WallTimeController(10.0, cap_minutes=0.0)
