import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

from scripts.learning_comparison import (FROZEN, account_from_logs, bits_per_byte,
                                          build_ar, build_d1, byte_unigram_floor,
                                          check_protocol, count_parameters, evaluate,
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
