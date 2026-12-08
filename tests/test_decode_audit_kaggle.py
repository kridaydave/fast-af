"""The decode audit as a Kaggle task: the wiring, the evidence and the missing bar."""
import json
from pathlib import Path

import pytest

from bench.degeneration import BARS
from experiments.d1_two_t4.kaggle import KERNEL, METADATA, package as package_kaggle

DOC = Path(__file__).resolve().parents[1]/'docs'/'DECODE_AUDIT_KERNEL.md'
TOOLS = Path(__file__).resolve().parents[1]/'experiments'/'d1_two_t4'


def arm_row(model='smoldlm-144m', policy='greedy-baseline-v0', rep4=0.75, soup=0.5,
            per_second=40.0):
    return {
        'model': model,
        'policy': {'policy_id': f'decode-policy-v1:{policy}', 'name': policy,
                   'policy_sha256': 'a'*64,
                   'settings': {'temperature': 0.0, 'dtype': 'float16'}},
        'aggregate': {
            'code': {'rep4': rep4, 'soup_char_frac': soup, 'distinct_1': 0.3,
                     'distinct_2': 0.6},
            'code_verdicts': {'degenerate': 6, 'coherent': 1, 'between': 1},
            'code_parse_ok': '2/8', 'code_delimiter_balanced': '1/8'},
        'timing': {'median_tokens_per_second': per_second},
    }


def prompt_set():
    return {'prompt_set_id': 'decode-audit-v1', 'sha256': 'b'*64,
            'prompts': [{'id': f'p{index}', 'kind': 'code' if index < 8 else 'prose'}
                        for index in range(12)]}


def test_the_kernel_runs_the_audit_task_and_keeps_its_own_caps(tmp_path):
    """A task switch inside the same kit: same provenance, its own caps, no stop."""
    out = package_kaggle(None, tmp_path / 'kernel', dataset='/kaggle/input/faaf-decode-weights',
                         slug='kridaydave/faaf-decode-audit', task='decode-audit')
    source = (out/KERNEL).read_text()
    compile(source, KERNEL, 'exec')
    assert "TASK = 'decode-audit'" in source
    assert 'experiments.d1_two_t4.decode_audit' in source
    assert "--weights" in source and '/kaggle/input/faaf-decode-weights' in source
    assert 'decode-audit.json' in source and 'decode-audit-evidence.zip' in source
    assert 'the audit is a T4 measurement' in source
    assert 'the frozen 6,000 stop is a T4 number' not in source
    audit_branch = source.split("elif TASK == 'decode-audit':")[1].split('else:')[0]
    assert '"--weights", str(WEIGHTS)' in audit_branch
    assert '"--bundle"' not in audit_branch, 'the audit takes no probe bundle'

    metadata = json.loads((out/METADATA).read_text())
    assert metadata['dataset_sources'] == ['/kaggle/input/faaf-decode-weights']
    assert metadata['enable_gpu'] is True and metadata['enable_internet'] is False
    assert metadata['is_private'] is True

    record = json.loads((out/'package.json').read_text())
    assert record['task'] == 'decode-audit'
    from experiments.d1_two_t4 import kaggle
    from experiments.d1_two_t4.qualify import PHASE_CAPS as GATE_PHASE_CAPS
    assert record['phase_caps'] == {'hardware': GATE_PHASE_CAPS['hardware'],
                                    'audit': kaggle.AUDIT_CAP}
    assert record['stop_processed_tokens_per_second'] is None
    assert record['bundle'] == 'weights-dataset'
    assert len(record['sources_sha256']) == 64


def test_the_gate_tasks_keep_their_caps_and_their_stop(tmp_path):
    """The audit's caps are its own: nothing here moves the frozen gate's numbers."""
    from experiments.d1_two_t4 import kaggle
    from experiments.d1_two_t4.amortised import JOB_CAP as AMORTISED_JOB_CAP
    from experiments.d1_two_t4.amortised import PHASE_CAPS as AMORTISED_PHASE_CAPS
    from experiments.d1_two_t4.synthetic_bundle import build
    bundle = tmp_path / 'fixture'
    build(bundle, train_sequences=4, validation_sequences=1)
    gate = json.loads((package_kaggle(bundle, tmp_path / 'gate')/'package.json').read_text())
    assert gate['phase_caps'] == {'compile': kaggle.COMPILE_CAP,
                                  'throughput': kaggle.THROUGHPUT_CAP, 'job': kaggle.GATE_JOB_CAP}
    assert gate['stop_processed_tokens_per_second'] == kaggle.STOP_PROCESSED_TOKENS_PER_SECOND
    amortised = json.loads((package_kaggle(bundle, tmp_path / 'amortised',
                                           task='amortised')/'package.json').read_text())
    # The amortised phases are 630 s because the bounded probe's own wall ceiling is
    # 600 s and it RAISES when reached, so the configuration's cap has to sit just
    # above that ceiling rather than at a round 900 that the instrument refuses.
    assert amortised['phase_caps'] == {'compile': AMORTISED_PHASE_CAPS['compile'],
                                       'guard': AMORTISED_PHASE_CAPS['guard'],
                                       'compiled': AMORTISED_PHASE_CAPS['compiled'],
                                       'job': AMORTISED_JOB_CAP}
    assert amortised['stop_processed_tokens_per_second'] == kaggle.STOP_PROCESSED_TOKENS_PER_SECOND


def test_the_audit_needs_a_weights_dataset_and_names_what_is_missing(tmp_path):
    """No embedded bundle and no mount is a refusal that says what to add."""
    from experiments.d1_two_t4.decode_audit import weights_paths
    with pytest.raises(ValueError, match='--dataset'):
        package_kaggle(None, tmp_path / 'kernel', task='decode-audit')
    with pytest.raises(ValueError, match='--dataset'):
        package_kaggle(tmp_path, tmp_path / 'other', task='decode-audit')
    mount = tmp_path / 'weights'
    (mount / 'smoldlm-144m').mkdir(parents=True)
    (mount / 'smoldlm-144m' / 'config.json').write_text('{}')
    with pytest.raises(ValueError, match='smollm2-135m'):
        weights_paths(mount, ('smoldlm-144m', 'smollm2-135m'))
    assert weights_paths(mount, ('smoldlm-144m',)) == {'smoldlm-144m': mount/'smoldlm-144m'}


def test_a_directory_that_is_not_a_smoldlm_snapshot_is_refused(tmp_path):
    """A mount mistake fails at the loader with the file it wanted, not at a Hub call."""
    from bench.backends import load_smoldlm
    empty = tmp_path / 'smoldlm-144m'
    empty.mkdir()
    with pytest.raises(ValueError, match='modeling_smoldlm.py'):
        load_smoldlm(str(empty), block_size=32, steps=8, confidence=0.7,
                     dtype='float16', temperature=0.7, commit='confidence', kv_cache=False)


def test_every_arm_is_declared_before_the_first_one_runs():
    """A budget stop leaves rows with a status, never a gap a reader fills in."""
    from experiments.d1_two_t4.decode_audit import (DEFAULT_MODELS, DEFAULT_POLICIES,
                                                    declared_arms)
    arms = declared_arms(DEFAULT_MODELS, DEFAULT_POLICIES)
    assert len(arms) == len(DEFAULT_MODELS)*len(DEFAULT_POLICIES) == 8
    assert all(arm['status'] == 'PENDING' and arm['seconds'] is None for arm in arms)
    assert {(arm['model'], arm['policy']) for arm in arms} == {
        (model, policy) for model in DEFAULT_MODELS for policy in DEFAULT_POLICIES}


def test_both_poolings_are_named_and_are_not_the_same_rate():
    from experiments.d1_two_t4.decode_audit import poolings
    cases = [{'tokens_emitted': 100, 'decode_seconds': 2.0, 'prefill_seconds': 0.5,
              'tokens_per_second': 50.0},
             {'tokens_emitted': 300, 'decode_seconds': 4.0, 'prefill_seconds': 1.5,
              'tokens_per_second': 75.0}]
    row = poolings(cases)
    assert row['tokens_emitted'] == 400
    assert row['tokens_emitted_per_second_aggregate_decode_only'] == pytest.approx(400/6.0,
                                                                                 abs=1e-6)
    assert row['tokens_emitted_per_second_aggregate_including_prefill'] == pytest.approx(
        400/8.0, abs=1e-6)
    assert row['tokens_emitted_per_second_median_case'] == 62.5
    assert 'sum(tokens)/sum(seconds)' in row['pooling'] and 'prefill' in row['pooling']
    assert 'results_t4.yaml' in row['note']


def test_the_verdict_names_the_device_and_carries_no_quality_bar():
    """The audit reports; it does not pass a policy, and it invents no bar to do it."""
    from experiments.d1_two_t4.decode_audit import (EVIDENCE_LEVEL, declared_arms,
                                                    verdict_from)
    arms = declared_arms(('smoldlm-144m',), ('greedy-baseline-v0', 'ar-greedy-v0'))
    arms[1].update(status='NOT_TRIED_BUDGET', remaining_seconds=11.0)
    arms[0].update(status='MEASURED', seconds=30.0)
    runs = [arm_row()]
    device = {'names': ['Tesla T4'], 'capabilities': [[7, 5]], 't4': True}
    verdict = verdict_from('PARTIAL', device, arms, runs, prompt_set())
    assert verdict['status'] == 'PARTIAL'
    assert verdict['device'] == 'Tesla T4' and verdict['t4'] is True
    assert verdict['clears_t4_claim'] is False, 'a partial run clears nothing'
    assert verdict['evidence_level'] == EVIDENCE_LEVEL
    assert verdict['quality_pass'] is None and 'does not decide' in verdict['quality_pass_reason']
    assert verdict['comparison_bar']['status'] == 'NOT_SET'
    assert verdict['metric_bars'] == BARS
    assert 'fixed before any audit run' in verdict['metric_bars_source']
    assert verdict['arms_not_measured'] == [{'arm': 'smoldlm-144m/ar-greedy-v0',
                                             'status': 'NOT_TRIED_BUDGET',
                                             'reason': None}]
    assert any('12 prompts' in bound for bound in verdict['bounded_by'])


def test_a_non_t4_host_is_a_reference_measurement_and_says_so():
    from experiments.d1_two_t4.decode_audit import declared_arms, verdict_from
    arms = declared_arms(('smoldlm-144m',), ('greedy-baseline-v0',))
    arms[0].update(status='MEASURED', seconds=10.0)
    device = {'names': ['Tesla P100-PCIE-16GB'], 'capabilities': [[6, 0]], 't4': False}
    verdict = verdict_from('MEASURED', device, arms, [arm_row()], prompt_set())
    assert verdict['status'] == 'REFERENCE_ONLY_DEVICE'
    assert verdict['measured_status'] == 'MEASURED'
    assert verdict['clears_t4_claim'] is False


def test_by_policy_puts_both_models_under_one_policy_row():
    from experiments.d1_two_t4.decode_audit import by_policy
    rows = by_policy([arm_row('smoldlm-144m', 'card-tau0.7-topk-v1', rep4=0.2, soup=0.05),
                      arm_row('smollm2-135m', 'card-tau0.7-topk-v1', rep4=0.9, soup=0.6,
                              per_second=25.0)])
    entry = rows['card-tau0.7-topk-v1']
    assert set(entry['models']) == {'smoldlm-144m', 'smollm2-135m'}
    assert entry['models']['smoldlm-144m']['rep4'] == 0.2
    assert entry['models']['smollm2-135m']['rep4'] == 0.9
    assert entry['models']['smollm2-135m']['tokens_per_second_median_case'] == 25.0
    assert entry['models']['smoldlm-144m']['code_verdicts']['degenerate'] == 6


def test_the_evidence_zip_carries_the_host_record_and_the_arm_files(tmp_path):
    from experiments.d1_two_t4.decode_audit import write_evidence
    run = tmp_path / 'run'
    run.mkdir()
    (run/'decode-audit.json').write_text('{"status": "MEASURED"}')
    (run/'decode-audit-smoldlm-144m-greedy-baseline-v0.json').write_text('{}')
    (run/'hardware.json').write_text('{}')
    (tmp_path/'host.json').write_text('{"gpu": {"t4": true}}')
    import zipfile
    with zipfile.ZipFile(write_evidence(run)) as archive:
        names = set(archive.namelist())
    assert names == {'decode-audit.json',
                     'decode-audit-smoldlm-144m-greedy-baseline-v0.json',
                     'hardware.json', 'host.json'}
    assert write_evidence(run).name == 'decode-audit-evidence.zip'


def test_the_doc_names_the_slug_the_caps_and_the_evidence():
    text = DOC.read_text()
    assert 'kridaydave/faaf-decode-audit' in text
    assert '2400' in text and 'hardware' in text and 'audit' in text
    assert 'decode-audit-evidence.zip' in text and 'decode-audit.json' in text
    assert 'UNMEASURED' in text
    assert 'comparison_bar' in text and 'NOT_SET' in text
    assert 'faaf-decode-weights' in text
    assert 'kaggle kernels push' in text
    assert TOOLS.joinpath('decode_audit.py').is_file()
