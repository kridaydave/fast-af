"""The frozen cost model must fail loudly when it drifts from what it asserts.

Every number here is one `docs/LEARNING_COMPARISON_V2.md` quotes. The doc says the
script is the authority; these tests make the script refuse a formula, a config or a
recorded cell that has moved, so a later edit cannot quietly restate one.
"""
import json

import pytest

from scripts.flop_accounting_v2 import (DEFAULT_D1, RECORDED_FULL, RECORDED_V1, V1_D1, V2_D1,
                                        d1_parameter_count, document, flops_per_consumed_token,
                                        flops_per_processed_token, inference_matched_arm,
                                        match_ar_width, verify_recorded_counts, verify_v2_cell)

V2_CONTEXT, V2_BLOCK = 1024, 32


def v2_arm_configs():
    v2 = dict(V2_D1)
    v2['N'] = d1_parameter_count(v2)
    hidden, ar_params, _ = match_ar_width(v2['vocab_size'], v2['d_model'],
                                          v2['n_layers'], v2['N'])
    return v2, hidden, ar_params


def test_parameter_formula_reproduces_both_recorded_counts():
    """The formula is pinned to measurements, not to this module's own constants."""
    verified = verify_recorded_counts()
    assert verified['d1_default_params'] == RECORDED_FULL == 109_137_632
    assert verified['d1_v1_params'] == RECORDED_V1 == 890_700
    assert d1_parameter_count(DEFAULT_D1) == RECORDED_FULL
    assert d1_parameter_count(V1_D1) == RECORDED_V1


def test_a_drifted_count_or_config_is_refused_loudly():
    with pytest.raises(ValueError, match='drifted'):
        verify_recorded_counts(asserted_full=RECORDED_FULL + 1)
    with pytest.raises(ValueError, match='drifted'):
        verify_recorded_counts(asserted_v1=RECORDED_V1 + 1)
    drifted = {**DEFAULT_D1, 'ffn_hidden': DEFAULT_D1['ffn_hidden'] + 1}
    assert d1_parameter_count(drifted) != RECORDED_FULL


def test_v2_cell_matches_the_frozen_document():
    record = document()
    v2, plan = record['v2'], record['plan']
    assert v2['d1_params'] == 3_630_360
    assert v2['ar_config']['params'] == 3_629_760
    assert v2['ar_config']['hidden'] == 499
    assert v2['d1_per_consumed'] / 1e6 == pytest.approx(49.094, abs=1e-3)
    assert v2['ar_per_consumed'] / 1e6 == pytest.approx(31.194, abs=1e-3)
    assert v2['d1_per_consumed'] / v2['ar_per_consumed'] == pytest.approx(1.5738, abs=5e-4)
    assert (plan['d1']['steps'], plan['ar']['steps']) == (380, 598)
    assert (plan['d1']['tokens'], plan['ar']['tokens']) == (6_225_920, 9_797_632)
    assert plan['d1']['tokens_per_parameter'] == pytest.approx(1.71, abs=5e-3)
    assert plan['ar']['tokens_per_parameter'] == pytest.approx(2.70, abs=5e-3)
    assert plan['train_seconds'] == pytest.approx(900.0, abs=1.0)
    assert plan['realised_mismatch'] == pytest.approx(7.5e-5, abs=1e-6)
    assert plan['realised_mismatch'] <= 1e-4
    assert verify_v2_cell(record)['count'] >= 15


def test_the_attention_terms_are_what_make_the_match_necessary():
    """A leading-term-only model is the v1 bug, and it understates AR most."""
    v2, _, ar_params = v2_arm_configs()
    d1 = flops_per_processed_token(v2, 'd1', V2_CONTEXT, V2_BLOCK)
    ar = flops_per_processed_token({**v2, 'N': ar_params}, 'ar', V2_CONTEXT, V2_BLOCK)
    assert d1['attention'] / 1e6 == pytest.approx(2.433, abs=1e-3)
    assert ar['attention'] / 1e6 == pytest.approx(9.446, abs=1e-3)
    assert d1['recurrence'] / 1e6 == pytest.approx(0.332, abs=1e-3)
    assert ar['recurrence'] == 0.0
    assert d1['total'] / 1e6 == pytest.approx(24.547, abs=1e-3)
    assert ar['total'] / 1e6 == pytest.approx(31.225, abs=1e-3)
    assert d1['attention_share'] == pytest.approx(0.0991, abs=5e-5)
    assert ar['attention_share'] == pytest.approx(0.3025, abs=5e-5)
    # `6 * N` alone is 88.7 % of D1's per-processed cost and 69.7 % of AR's, which is
    # the understatement §3.2 records for the v1 formula.
    assert d1['leading'] / d1['total'] == pytest.approx(0.8874, abs=5e-4)
    assert ar['leading'] / ar['total'] == pytest.approx(0.6975, abs=5e-4)
    assert (flops_per_consumed_token(v2, 'd1', V2_CONTEXT, V2_BLOCK)['total'] /
            flops_per_consumed_token({**v2, 'N': ar_params}, 'ar', V2_CONTEXT,
                                     V2_BLOCK)['total']) == pytest.approx(1.5738, abs=5e-4)


def test_inference_match_is_refused():
    """No matched-parameter arm matches inference FLOPs; the matched one cannot learn."""
    record = document()
    share = record['v2']['inference_per_generated']
    assert share['d1_s8'] / share['ar'] == pytest.approx(6.31, abs=0.005)
    assert share['d1_s16'] / share['ar'] == pytest.approx(12.60, abs=0.01)

    v2, _, _ = v2_arm_configs()
    matched = inference_matched_arm(v2, V2_CONTEXT, V2_BLOCK, 8)
    assert matched['d_model'] == 880 and matched['params'] == 25_640_560
    assert matched['width_over_d1'] == pytest.approx(4.5833, abs=5e-4)
    assert matched['params_over_d1'] == pytest.approx(7.0628, abs=5e-4)
    # The arm's own inference cost is what has to match, not a linear extrapolation
    # of the narrow arm's cost; this is the bug the first construction had.
    assert matched['inference_ratio_at_s8'] == pytest.approx(1.0, abs=1e-3)
    assert matched['tokens_per_seed'] == pytest.approx(1_539_678, rel=1e-3)
    assert matched['tokens_per_parameter'] == pytest.approx(0.0600, abs=1e-3)
    assert matched['tokens_per_parameter'] * 20 < matched['d1_tokens_per_parameter']
    assert matched['refused']


def test_the_v2_cell_refuses_a_drifted_pin():
    record = document()
    spoiled = json.loads(json.dumps(record))
    spoiled['v2']['ar_config']['params'] = 3_700_000
    with pytest.raises(ValueError, match='ar parameters'):
        verify_v2_cell(spoiled)

    spoiled = json.loads(json.dumps(record))
    spoiled['plan']['realised_mismatch'] = 0.02
    with pytest.raises(ValueError, match='equality'):
        verify_v2_cell(spoiled)

    spoiled = json.loads(json.dumps(record))
    spoiled['v2']['d1_per_consumed'] *= 1.05
    with pytest.raises(ValueError):
        verify_v2_cell(spoiled)
