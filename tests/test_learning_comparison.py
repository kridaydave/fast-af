import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

from scripts.flop_accounting_v2 import V1_D1
from scripts.learning_comparison import (FROZEN, FLOP_MODEL, account_from_logs, arm_cost,
                                          bits_per_byte, build_ar, build_d1, byte_unigram_floor,
                                          check_protocol, check_v2_arms, check_v2_corpus,
                                          count_parameters,
                                          estimated_flops, evaluate, flop_fields, flop_ratio,
                                          held_out_units, main, match_ar_width,
                                          materialize_batches, resolve_frozen, scored_mask,
                                          token_byte_values, token_bytes_from_tokenizer,
                                          train_ar, train_d1, unit_nll_ar, unit_nll_d1)

FIXTURE = Path('fixtures/learning-comparison/v1')


def tiny_frozen():
    frozen, _ = resolve_frozen(FIXTURE)
    frozen['d1'] = {'d_model': 32, 'n_layers': 2, 'attention_every': 2, 'query_heads': 2,
                    'kv_heads': 1, 'head_dim': 16, 'ffn_hidden': 64, 'gdn_heads': 1,
                    'gdn_key_dim': 8, 'gdn_value_dim': 16, 'conv_width': 4, 'block_size': 16}
    frozen['ar'] = {'n_heads': 2}
    frozen['lr'] = 3e-4
    return frozen


def tokenizer_of():
    from tokenizers import Tokenizer
    return Tokenizer.from_file(str(FIXTURE / 'tokenizer.json'))


def batches_of(frozen, steps=2):
    batches, order = materialize_batches(FIXTURE, steps, frozen['batch_size'], 17,
                                         frozen['vocab_size'], frozen['seq_len'])
    return batches, order


def test_both_arms_are_deterministic_under_a_seed():
    torch.set_num_threads(1)
    frozen = tiny_frozen()
    batches, _ = batches_of(frozen, steps=2)
    hidden, _ = match_ar_width(count_parameters(build_d1(frozen)), frozen)

    torch.manual_seed(5)
    first = build_d1(frozen)
    run_a = train_d1(first, batches, frozen, torch.Generator().manual_seed(1005))
    torch.manual_seed(5)
    second = build_d1(frozen)
    run_b = train_d1(second, batches, frozen, torch.Generator().manual_seed(1005))
    assert run_a['losses'] == run_b['losses']
    for left, right in zip(first.state_dict().values(), second.state_dict().values()):
        assert torch.equal(left, right)

    torch.manual_seed(5)
    ar_first = build_ar(frozen, hidden)
    left = train_ar(ar_first, batches, frozen)
    torch.manual_seed(5)
    ar_second = build_ar(frozen, hidden)
    right = train_ar(ar_second, batches, frozen)
    assert left['losses'] == right['losses']
    for one, two in zip(ar_first.state_dict().values(), ar_second.state_dict().values()):
        assert torch.equal(one, two)


def test_common_measure_computes_identically_from_either_arm():
    torch.set_num_threads(1)
    frozen = tiny_frozen()
    units = held_out_units(FIXTURE, frozen['batch_size'], frozen['vocab_size'], frozen['seq_len'])
    byte_table = token_bytes_from_tokenizer(tokenizer_of(), frozen['vocab_size'])
    vocab = frozen['vocab_size']
    keep = scored_mask(units, frozen['block_size'])

    class Uniform(nn.Module):
        """Every position uniform over the vocabulary: a known NLL for both arms."""

        def __init__(self):
            super().__init__()
            self.anchor = nn.Parameter(torch.zeros(1))

        def forward(self, inputs, logits_mask=None, clean_inputs=None):
            shape = inputs.shape if logits_mask is None else (int(logits_mask.sum()),)
            return torch.zeros(*shape, vocab, dtype=torch.float32) + self.anchor * 0

    model = Uniform()
    expected = math.log(vocab) * keep.sum().item()
    torch.testing.assert_close(unit_nll_d1(model, units, frozen['block_size']).sum(),
                               torch.tensor(expected), rtol=1e-5, atol=1e-3)
    torch.testing.assert_close(unit_nll_ar(model, units, frozen['block_size']).sum(),
                               torch.tensor(expected), rtol=1e-5, atol=1e-3)

    d1 = evaluate('d1', model, units, frozen, byte_table)
    ar = evaluate('ar', model, units, frozen, byte_table)
    assert d1['scored_tokens'] == ar['scored_tokens'] == int(keep.sum())
    assert d1['scored_bytes'] == ar['scored_bytes']
    assert d1['bits_per_byte'] == pytest.approx(ar['bits_per_byte'], rel=1e-12)
    assert bits_per_byte(math.log(2) * 5, 5) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        bits_per_byte(1.0, 0)


def test_harness_refuses_mismatched_tokenizer_or_data_order(tmp_path):
    frozen = tiny_frozen()
    checks = check_protocol(FIXTURE, allow_unfrozen=True)
    assert checks['status'] == 'exploratory'

    original = FROZEN['tokenizer_sha256']
    try:
        FROZEN['tokenizer_sha256'] = '0' * 64
        with pytest.raises(ValueError, match='not the frozen fixture'):
            check_protocol(FIXTURE, allow_unfrozen=False)
    finally:
        FROZEN['tokenizer_sha256'] = original

    FROZEN['tokenizer_sha256'] = original
    assert check_protocol(FIXTURE, allow_unfrozen=False)['status'] == 'frozen'

    _, order = batches_of(frozen, steps=1)
    record = {'protocol': {'checks': {'tokenizer_sha256': original}},
              'data_order_sha256': order}
    same = tmp_path / 'same.json'
    same.write_text(json.dumps(record))
    different = tmp_path / 'different.json'
    different.write_text(json.dumps({**record, 'data_order_sha256': 'f' * 64}))

    assert main(['compare', '--a', str(same), '--b', str(same)]) == 0
    with pytest.raises(SystemExit, match='data_order differs'):
        main(['compare', '--a', str(same), '--b', str(different)])


def test_report_states_token_accounting():
    torch.set_num_threads(1)
    frozen = tiny_frozen()
    batches, _ = batches_of(frozen, steps=2)
    hidden, _ = match_ar_width(count_parameters(build_d1(frozen)), frozen)

    d1_record = train_d1(build_d1(frozen), batches, frozen, torch.Generator().manual_seed(7))
    ar_record = train_ar(build_ar(frozen, hidden), batches, frozen)
    rows = sum(int(batch.shape[0]) for batch in batches)
    consumed = sum(int(batch.numel()) for batch in batches)

    assert d1_record['consumed'] == ar_record['consumed'] == consumed
    assert d1_record['processed'] == 2 * consumed
    assert ar_record['processed'] == consumed - rows
    assert all(0 < record['scored'] <= record['consumed']
               for record in (d1_record, ar_record))

    units = held_out_units(FIXTURE, frozen['batch_size'], frozen['vocab_size'], frozen['seq_len'])
    byte_table = token_bytes_from_tokenizer(tokenizer_of(), frozen['vocab_size'])
    byte_values = token_byte_values(tokenizer_of(), frozen['vocab_size'])
    floor = byte_unigram_floor(batches, units, frozen, byte_values)
    evaluation = evaluate('ar', build_ar(frozen, hidden), units, frozen, byte_table)
    assert floor['scored_bytes'] == evaluation['scored_bytes']
    assert floor['scored_tokens'] == evaluation['scored_tokens']
    assert 0.0 < floor['bits_per_byte'] < 8.0

    logs = account_from_logs(Path('.verify'))
    dense = next(row for row in logs['rows'] if row['supervision'] == 'all-blocks')
    frontier = [row for row in logs['rows'] if row['supervision'] == 'frontier']
    assert dense['scored_per_consumed'] == pytest.approx(0.4959, abs=5e-4)
    assert dense['scored_per_processed'] == pytest.approx(0.2480, abs=5e-4)
    assert all(row['scored_per_consumed'] == pytest.approx(0.0157, abs=2e-4) for row in frontier)
    assert 'neither figure may stand in for the other' in logs['verdict']


def _fake_run(arm, seed, bpb, units=32):
    return {'arm': arm, 'seed': seed, 'match': 'consumed',
            'consumed': 100, 'processed': 100, 'scored': 50,
            'wall_seconds': 1.0, 'params': 890700, 'optimizer_steps': 30,
            'eval': {'bits_per_byte': bpb, 'unit_bits_per_byte': [bpb] * units,
                     'scored_tokens': 50, 'scored_bytes': 200}}


def test_floor_gate_returns_unmeasured_not_inconclusive():
    from scripts.learning_comparison import summarize

    floor = {'bits_per_byte': 4.50, 'scored_bytes': 200}
    inside = [_fake_run('d1', 17, 4.45), _fake_run('ar', 17, 4.60)]
    verdict = summarize(inside, (17,), floor)
    assert verdict['decision'] == 'unmeasured'
    assert verdict['learning_floor']['clears_floor'] == {'d1': False, 'ar': False}
    assert 'no learning at this budget' in verdict['learning_floor']['meaning']

    clears = [_fake_run('d1', 17, 1.90), _fake_run('ar', 17, 2.20)]
    verdict = summarize(clears, (17,), floor)
    # D1 at 1.90 against AR at 2.20 is a lower BPB for D1, so the rule must say
    # favours-D1. An inverted sign here is the bug these tests exist to catch.
    assert verdict['decision'] == 'screen-favours-D1'
    assert verdict['learning_floor']['clears_floor'] == {'d1': True, 'ar': True}
    assert verdict['certification'].startswith('none')

    against = [_fake_run('d1', 17, 2.20), _fake_run('ar', 17, 1.90)]
    assert summarize(against, (17,), floor)['decision'] == 'screen-rejects-D1'


def _equal_byte_run(arm, seed, unit_bpb, unit_bytes=100.0, units=64):
    nll = [unit_bpb * math.log(2) * unit_bytes] * units
    nbytes = [unit_bytes] * units
    aggregate = bits_per_byte(sum(nll), sum(nbytes))
    return {'arm': arm, 'seed': seed, 'match': 'consumed', 'consumed': 100,
            'processed': 100, 'scored': 50, 'wall_seconds': 1.0, 'params': 890700,
            'optimizer_steps': 30,
            'eval': {'bits_per_byte': aggregate, 'unit_bits_per_byte': [unit_bpb] * units,
                     'unit_nll_nats': nll, 'unit_bytes': nbytes,
                     'scored_tokens': 50, 'scored_bytes': float(sum(nbytes))}}


def test_delta_sign_uses_one_quantity_and_brackets_it():
    """A known direction must survive into the verdict: D1 lower BPB means D1 wins."""
    from scripts.learning_comparison import delta_on, summarize

    floor = {'bits_per_byte': 4.5, 'scored_bytes': 6400}
    d1_run = _equal_byte_run('d1', 17, 1.50)
    ar_run = _equal_byte_run('ar', 17, 1.80)

    unit_deltas = np.asarray(ar_run['eval']['unit_bits_per_byte']) - np.asarray(
        d1_run['eval']['unit_bits_per_byte'])
    aggregate = ar_run['eval']['bits_per_byte'] - d1_run['eval']['bits_per_byte']
    assert float(unit_deltas.mean()) == pytest.approx(aggregate, abs=1e-12)
    assert delta_on(ar_run['eval'], d1_run['eval']) == pytest.approx(aggregate, abs=1e-12)

    verdict = summarize([d1_run, ar_run], (17,), floor)
    row = verdict['per_seed']['17']
    assert row['paired_delta_bpb'] == pytest.approx(0.30, abs=1e-6)
    assert row['paired_delta_bpb'] > 0, 'D1 lower BPB must give a positive delta'
    low, high = row['delta_bootstrap']['ci95']
    assert low <= row['paired_delta_bpb'] <= high
    assert verdict['mean_paired_delta_bpb'] > 0
    assert verdict['decision'] == 'screen-favours-D1'
    assert '30 steps' in verdict['scope'] and '0.89M parameters' in verdict['scope']


def v2_frozen():
    """The arms `FROZEN['v2']` pins, as a frozen dict the model builders accept.

    Built here rather than resolved from a bundle: the training-v1 bundle is not on
    this device, and the pin is exactly what this test is checking.
    """
    v2 = FROZEN['v2']
    return {'vocab_size': v2['vocab_size'], 'seq_len': v2['context'],
            'block_size': v2['block_size'], 'batch_size': v2['batch_size'],
            'd1': dict(v2['d1']), 'ar': dict(v2['ar']), 'd1_backend': 'chunk',
            'steps': v2['updates']['d1'], 'seed_list': tuple(v2['seed_list']),
            'validation_contexts': v2['validation_contexts'],
            'wall_cap_seconds': v2['wall_cap_seconds'],
            'parameter_tolerance': FROZEN['parameter_tolerance'],
            'decision_margin_bpb': FROZEN['decision_margin_bpb'],
            'learning_floor_margin_bpb': FROZEN['learning_floor_margin_bpb'],
            'bootstrap_iterations': FROZEN['bootstrap_iterations'],
            'bootstrap_seed': FROZEN['bootstrap_seed']}


def test_estimated_flops_counts_the_attention_and_recurrence_terms():
    """The v1 function was `6 · N · processed`; that is the bug this replaces."""
    torch.set_num_threads(1)
    frozen = tiny_frozen()
    for arm in ('d1', 'ar'):
        hidden, ar_params = match_ar_width(count_parameters(build_d1(frozen)), frozen)
        params = count_parameters(build_d1(frozen)) if arm == 'd1' \
            else count_parameters(build_ar(frozen, hidden))
        processed = 1_024
        leading_only = 6 * params * processed
        cost = arm_cost(arm, params, frozen)
        total = estimated_flops(arm, params, processed, frozen)
        assert total == pytest.approx(cost['per_processed']['total'] * processed, rel=1e-12)
        assert total == pytest.approx(leading_only + cost['per_processed']['attention'] * processed
                                      + cost['per_processed']['recurrence'] * processed,
                                      rel=1e-12)
        assert total > leading_only, 'a leading-term-only count is what v2 replaced'
    # At the v1 screen's own configuration the two arms sit 1.94 apart per consumed
    # token, not the 2.02 the stream factor alone gives: the attention terms differ.
    v1 = {'vocab_size': V1_D1['vocab_size'],
          'seq_len': 128, 'block_size': 16, 'batch_size': 8, 'd1': dict(FROZEN['d1']),
          'ar': dict(FROZEN['ar']), 'd1_backend': 'chunk'}
    v1_params = count_parameters(build_d1(v1))
    v1_hidden, v1_ar = match_ar_width(v1_params, v1)
    assert v1_params == 890_700 and v1_ar == 889_984 and v1_hidden == 344
    assert flop_ratio(v1, v1_params, v1_ar) == pytest.approx(1.9428, abs=5e-4)
    assert round(30 * 2 * 128 / 127) == 60, 'the v1 formula sized this pair at 60 updates'
    assert round(30 * flop_ratio(v1, v1_params, v1_ar)) == 58


def test_flop_fields_carry_the_measurement_beside_the_estimate(tmp_path):
    """§3.3's ±10 % estimate-dependent check needs both numbers in the record."""
    torch.set_num_threads(1)
    frozen = tiny_frozen()
    record = {'processed': 2_048, 'wall_seconds': 2.0}
    fields = flop_fields('d1', count_parameters(build_d1(frozen)), record, frozen)
    assert fields['estimated_flops_model'] == FLOP_MODEL
    assert fields['estimated_train_flops'] == pytest.approx(
        fields['flops_per_processed_token']['total'] * record['processed'], rel=1e-12)
    assert fields['flops_per_consumed_token']['stream_factor'] == 2.0
    assert fields['effective_flops_per_second'] == pytest.approx(
        fields['estimated_train_flops'] / 2.0, rel=1e-12)
    assert flop_fields('ar', 1_000, {'processed': 10, 'wall_seconds': 0.0},
                       frozen)['effective_flops_per_second'] is None


def test_recorded_cpu_flops_are_the_three_term_model():
    """Every FLOP count in the v1 record is re-derived, not restated at the old value."""
    record = json.loads(Path('results_learning_comparison_cpu.json').read_text())
    frozen = dict(record['frozen'])
    assert any(entry.get('what') == 'estimated_train_flops'
               for entry in record['corrections']), 'the correction is not on the record'
    for run in record['runs']:
        assert run['estimated_train_flops'] == pytest.approx(
            estimated_flops(run['arm'], run['params'], run['processed'], frozen), rel=1e-12)
        assert run['estimated_train_flops'] > 6 * run['params'] * run['processed']
    values = {(run['arm'], run['estimated_train_flops']) for run in record['runs']}
    assert values == {('d1', 339_672_268_800.0), ('ar', 174_839_132_160.0)}


def test_v2_arms_are_pinned_and_size_the_ar_arm_by_the_three_term_ratio():
    torch.set_num_threads(1)
    frozen = v2_frozen()
    d1_params = count_parameters(build_d1(frozen))
    ar_hidden, ar_params = match_ar_width(d1_params, frozen)
    checks = check_v2_arms(frozen, d1_params, ar_hidden, ar_params)
    assert (d1_params, ar_params, ar_hidden) == (3_630_360, 3_629_760, 499)
    assert abs(ar_params - d1_params) / d1_params <= FROZEN['parameter_tolerance']
    assert checks['flop_ratio_d1_over_ar'] == pytest.approx(1.5738, abs=5e-4)
    ar_steps = round(FROZEN['v2']['updates']['d1'] * checks['flop_ratio_d1_over_ar'])
    assert ar_steps == 598 == FROZEN['v2']['updates']['ar']
    # The v1 formula's multiplier — the stream factor alone — would give 761 updates
    # and let the AR arm spend 27 % more training FLOPs than D1.
    stream_only = round(FROZEN['v2']['updates']['d1'] * 2 * 1024 / 1023)
    assert stream_only == 761
    assert ar_steps * 31.194 / (380 * 49.094) == pytest.approx(1.0, abs=1e-3)
    assert stream_only * 31.194 / (380 * 49.094) == pytest.approx(1.272, abs=1e-3)


def test_v2_refuses_a_config_the_pins_do_not_hold():
    torch.set_num_threads(1)
    frozen = v2_frozen()
    d1_params = count_parameters(build_d1(frozen))
    ar_hidden, ar_params = match_ar_width(d1_params, frozen)
    with pytest.raises(ValueError, match='ar ffn width'):
        check_v2_arms(frozen, d1_params, ar_hidden + 1, ar_params)
    with pytest.raises(ValueError, match='updates are'):
        check_v2_arms({**frozen, 'steps': 200}, d1_params, ar_hidden, ar_params)
    with pytest.raises(ValueError, match='context'):
        resolve_frozen(FIXTURE, 'v2')

    # §9's budget clause: the pre-registered halved budget is revision v2.1, and it
    # keeps the ratio, so 190 D1 updates must still size the AR arm at 299.
    halved = check_v2_arms({**frozen, 'steps': 190}, d1_params, ar_hidden, ar_params)
    assert (halved['d1_updates'], halved['ar_steps']) == (190, 299)
    assert halved['budget_revision'] == 'v2.1'
    assert check_v2_arms(frozen, d1_params, ar_hidden, ar_params)['budget_revision'] == 'v2'


def test_v2_corpus_pin_holds_the_requirement_and_the_builder_agrees():
    """The budgets are spent against 77,941,965 unique tokens, not a 100M bundle."""
    from scripts.build_training_mix import WEIGHTS
    v2 = FROZEN['v2']
    checks = check_v2_corpus(v2, v2['updates']['d1'], v2['updates']['ar'])
    assert dict(WEIGHTS) == v2['mixture']['weights'] == {'web': 7, 'math': 3}
    assert sum(WEIGHTS.values()) == 10
    assert checks['mixture_weights'] == {'web': 7, 'math': 3}
    # The AR arm's own budget binds: it consumes more unique tokens for the same FLOPs.
    assert checks['d1_processed_tokens'] == 6_225_920
    assert checks['required_unique_tokens'] == checks['ar_processed_tokens'] == 9_797_632
    # The 768-entry vocabulary the arms are built for, not the 32k the corpus was
    # first measured with: same bytes, twice the tokens.
    assert checks['unique_train_tokens'] == 147_538_922
    assert round(checks['bytes_per_token'], 4) == 2.1860
    assert checks['consumed_bytes_per_seed'] == pytest.approx(21_417_871, abs=1)
    assert round(checks['context_bytes'], 1) == 2238.5
    assert 0.066 < checks['required_fraction_of_unique_train'] < 0.067
    assert checks['train_cycles'] == 957
    assert checks['train_budget_tokens'] >= checks['required_unique_tokens']
    assert checks['validation_cycles'] == 24 and checks['epochs'] == 0
    assert checks['mixable_tokens'] > checks['train_budget_tokens']


def test_v2_corpus_refuses_a_step_budget_the_record_does_not_hold():
    v2 = FROZEN['v2']
    for d1_updates, ar_updates in ((381, 599), (380, 597), (190, 299)):
        with pytest.raises(ValueError, match='v2 corpus drift'):
            check_v2_corpus(v2, d1_updates, ar_updates)


def test_v2_corpus_refuses_a_corpus_that_cannot_hold_one_seed(monkeypatch):
    corpus = FROZEN['v2']['corpus']
    for bucket, tokens in (('web', 5_000_000), ('math', 3_000_000)):
        monkeypatch.setitem(corpus['unique_tokens']['train'], bucket, tokens)
    # Keep bytes per token consistent so the byte rule is not the one that fires:
    # 8,000,000 tokens at the frozen 2.1860 is 17,488,200 bytes.
    monkeypatch.setitem(corpus['utf8_bytes'], 'train', 17_488_200)
    monkeypatch.setitem(corpus, 'required_fraction_of_unique_train', 9_797_632 / 8_000_000)
    monkeypatch.setitem(corpus, 'mixable_cycles', 697)
    with pytest.raises(ValueError, match='would repeat tokens'):
        check_v2_corpus(FROZEN['v2'], 380, 598)


def test_v2_corpus_refuses_a_mixture_the_builder_does_not_mix(monkeypatch):
    from scripts import build_training_mix
    monkeypatch.setattr(build_training_mix, 'WEIGHTS',
                        {'code': 10, 'web': 7, 'math': 3})
    with pytest.raises(ValueError, match='mixture drifted'):
        check_v2_corpus(FROZEN['v2'], 380, 598)


def test_v2_refuses_a_step_matched_arm_before_it_trains(tmp_path):
    """§8 rejects the 380-update AR cell; the harness must refuse it, not train 18 cells."""
    with pytest.raises(ValueError, match='one cell'):
        main(['run', '--bundle', str(FIXTURE), '--out', str(tmp_path / 'a.json'),
              '--protocol', 'v2', '--match', 'both'])
    with pytest.raises(ValueError, match='context'):
        main(['run', '--bundle', str(FIXTURE), '--out', str(tmp_path / 'b.json'),
              '--protocol', 'v2', '--match', 'flops'])
    assert main(['accounting', '--bundle', str(FIXTURE)]) == 0


def test_summarize_reads_the_v2_rule_not_the_v1_one():
    """v2 §7 is 5 of 6 seeds and a t interval on the mean; v1 asks every seed positive."""
    from scripts.learning_comparison import summarize

    floor = {'bits_per_byte': 4.5, 'scored_bytes': 6400}
    seeds = (17, 23, 29, 41, 43, 47)
    deltas = [0.03, 0.03, 0.03, 0.03, 0.03, -0.005]
    runs = []
    for seed, delta in zip(seeds, deltas):
        runs.append(_equal_byte_run('d1', seed, 1.70))
        runs.append(_equal_byte_run('ar', seed, 1.70 + delta))

    v2 = summarize(runs, seeds, floor, protocol='v2')
    assert v2['seed_signs'] == {'positive': 5, 'negative': 1, 'required': 5, 'seeds': 6}
    assert v2['mean_paired_delta_bpb'] == pytest.approx(0.0242, abs=1e-3)
    assert v2['t_interval']['ci95'][0] > 0
    assert v2['t_interval']['half_width_bpb'] == pytest.approx(0.015, abs=1e-3)
    assert v2['decision'] == 'screen-favours-D1'

    v1 = summarize(runs, seeds, floor, protocol='v1')
    assert v1['seed_signs']['required'] == 6
    assert v1['decision'] == 'inconclusive'
    assert len(v1['stops']) == 1, 'the v2 stops are not attributed to a v1 record'


def test_v2_summary_reads_the_flop_matched_ar_cell():
    """The compared AR row is the 598-update cell, not the 380-update one."""
    from scripts.learning_comparison import summarize

    floor = {'bits_per_byte': 4.5, 'scored_bytes': 6400}
    flop_cell = _equal_byte_run('ar', 17, 1.75)
    flop_cell['match'] = 'estimated-flops'
    step_cell = _equal_byte_run('ar', 17, 1.90)
    runs = [_equal_byte_run('d1', 17, 1.70), step_cell, flop_cell]

    summary = summarize(runs, (17,), floor, protocol='v2', ar_match='estimated-flops')
    assert summary['ar_match'] == 'estimated-flops'
    assert summary['per_seed']['17']['ar_bits_per_byte'] == pytest.approx(1.75, abs=1e-9)
    assert summary['per_seed']['17']['paired_delta_bpb'] == pytest.approx(0.05, abs=1e-9)
