#!/usr/bin/env python3
"""Closed-form FLOP accounting for the matched-compute learning comparison v2.

Every number [docs/LEARNING_COMPARISON_V2.md](../docs/LEARNING_COMPARISON_V2.md)
quotes is printed by this file. It is arithmetic only: no torch, no GPU, no
training, no data. It exists so a reviewer can recompute the document's claims
instead of trusting them.

It asserts the two parameter counts the repository already recorded, so the
parameter formula is pinned to measurement rather than to this file's opinion:

  109,137,632  configs/d1.json default           (.verify/d1-implementation/full-model-cpu.json)
     890,700  learning-comparison FROZEN v1 d1   (results_learning_comparison_cpu.json)

Terminology is the repository's, from docs/D1_ARCHITECTURE.md: a *consumed* token
was drawn from the loader, a *processed* token passed through the model, a
*scored* token contributed to the loss. All-block supervision passes two streams
(clean and noisy) per consumed token, so processed = 2 x consumed for the D1 arm
and processed = consumed - one per row for the shift of the AR arm.

Every FLOP number this file emits is an ESTIMATE: the leading term is exact for
the linear layers and the attention and recurrence terms are leading-order
counts, not a profiler.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

# Two parameter counts already recorded elsewhere in this repository.
RECORDED_FULL = 109_137_632
RECORDED_V1 = 890_700

DEFAULT_D1 = {
    'd_model': 640, 'n_layers': 16, 'attention_every': 4, 'query_heads': 10,
    'kv_heads': 2, 'ffn_hidden': 1728, 'gdn_heads': 4, 'gdn_key_dim': 128,
    'gdn_value_dim': 256, 'conv_width': 4, 'block_size': 32, 'vocab_size': 32000,
}
V1_D1 = {
    'd_model': 128, 'n_layers': 4, 'attention_every': 4, 'query_heads': 4,
    'kv_heads': 2, 'ffn_hidden': 352, 'gdn_heads': 2, 'gdn_key_dim': 32,
    'gdn_value_dim': 64, 'conv_width': 4, 'block_size': 16, 'vocab_size': 768,
}
# The v2 arm pair. Depth, width, vocabulary, tied embeddings and the mixer cadence
# are the default model's ratios at 1/3.33 the width and half the depth.
V2_D1 = {
    'd_model': 192, 'n_layers': 8, 'attention_every': 4, 'query_heads': 4,
    'kv_heads': 2, 'ffn_hidden': 512, 'gdn_heads': 2, 'gdn_key_dim': 48,
    'gdn_value_dim': 96, 'conv_width': 4, 'block_size': 32, 'vocab_size': 768,
}

# MEASURED, .verify/d1-dense/budget-scenarios.json: dense all-block on one T4,
# micro 2, global batch 64, context 1024, block 32, 109,137,632 parameters.
MEASURED_T4_CONSUMED_TPS = 2970.778408309094
MEASURED_T4_PROCESSED_TPS = 5941.556816618188
MEASURED_T4_CONTEXT = 1024

# MEASURED, results_learning_comparison_cpu.json: seed sd of the paired delta at
# 0.89M parameters, 30 steps, 3 seeds. Used only for resolving power.
MEASURED_V1_SEED_SD_BPB = 0.016738346008991885

T_CRIT_975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447,
              7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228, 11: 2.201, 12: 2.179,
              13: 2.160, 14: 2.145, 15: 2.131, 16: 2.120, 17: 2.110, 18: 2.101,
              19: 2.093, 20: 2.086, 21: 2.080, 22: 2.074, 23: 2.069, 24: 2.064}


def d1_parameter_count(cfg: dict) -> int:
    """Registered parameters of D1LM at `cfg`, from the modules in d1_model.py."""
    d, layers, every = cfg['d_model'], cfg['n_layers'], cfg['attention_every']
    vocab, hidden = cfg['vocab_size'], cfg['ffn_hidden']
    head_dim = d // cfg['query_heads']
    key = cfg['gdn_heads'] * cfg['gdn_key_dim']
    value = cfg['gdn_heads'] * cfg['gdn_value_dim']
    ffn = 3 * d * hidden
    attention = (2 * d * d + 2 * d * (cfg['kv_heads'] * head_dim) + 2 * d + ffn)
    delta = (2 * d * key + 3 * d * value + 2 * d * cfg['gdn_heads']
             + (2 * key + value) * cfg['conv_width'] + cfg['gdn_value_dim']
             + 2 * cfg['gdn_heads'] + 2 * d + ffn)
    n_attention = layers // every
    return vocab * d + d + n_attention * attention + (layers - n_attention) * delta


def ar_parameter_count(vocab: int, d: int, layers: int, hidden: int) -> int:
    """CausalARLM at matched depth, width, vocabulary and tied embeddings."""
    return vocab * d + layers * (4 * d * d + 3 * d * hidden + 2 * d) + d


def match_ar_width(vocab: int, d: int, layers: int, target: int) -> tuple[int, int, int]:
    """FFN hidden width landing the AR arm nearest `target`, with the residual."""
    best = None
    for hidden in range(8, 8 * d):
        total = ar_parameter_count(vocab, d, layers, hidden)
        gap = abs(total - target)
        if best is None or gap < best[0]:
            best = (gap, hidden, total)
    assert best is not None
    return best[1], best[2], best[2] - target


def mean_attended_length(context: int, block: int, block_causal: bool) -> float:
    """Mean number of keys a query mixes over, at block granularity.

    Strictly causal attention at position t mixes t + 1 keys, mean (context+1)/2.
    D1's attention layers admit every key block at or before the query's block, so
    a query in block b mixes (b+1) * block keys, mean (context + block) / 2.
    """
    return (context + block) / 2 if block_causal else (context + 1) / 2


def training_flops_per_processed_token(params: int, d_model: int, n_attention: int,
                                       mean_keys: float, n_recurrence: int = 0,
                                       gdn_heads: int = 0, gdn_key_dim: int = 0,
                                       gdn_value_dim: int = 0) -> dict:
    """The three-term training FLOP model, in one place.

    leading    6 * N                     fwd 2N + bwd 4N through every linear layer
    attention  12 * d_model * L_a * Lbar (QK + AV) x 3 phases, per attention layer
    recurrence 6 * H * d_k * d_v         GDN delta-rule state update, all layers summed

    `learning_comparison.py` calls this function rather than restating the terms, so
    the harness and this accounting cannot disagree about what a processed token
    costs. Every term is an ESTIMATE, not a profiler.
    """
    leading = 6 * params
    attention = 12 * d_model * n_attention * mean_keys
    recurrence = 6 * n_recurrence * gdn_heads * gdn_key_dim * gdn_value_dim
    total = leading + attention + recurrence
    return {'leading': float(leading), 'attention': float(attention),
            'recurrence': float(recurrence), 'total': float(total),
            'attention_share': attention / total}


def flops_per_processed_token(cfg: dict, kind: str, context: int, block: int) -> dict:
    """Training FLOPs (forward, backward and optimizer step) per processed token.

    A thin wrapper over `training_flops_per_processed_token`: the terms live there.

    Not counted anywhere: layer-norm elementwise work, the chunked triangular solve
    constant, SDPA's softmax, and the depthwise convolutions. Each is recorded as a
    residual below rather than folded into a term it does not belong to.
    """
    d = cfg['d_model']
    n_attention = cfg['n_layers'] // cfg['attention_every'] if kind == 'd1' else cfg['n_layers']
    lbar = mean_attended_length(context, block, block_causal=(kind == 'd1'))
    n_recurrence = 0
    if kind == 'd1':
        n_recurrence = cfg['n_layers'] - cfg['n_layers'] // cfg['attention_every']
    return training_flops_per_processed_token(
        cfg['N'], d, n_attention, lbar, n_recurrence,
        cfg.get('gdn_heads', 0), cfg.get('gdn_key_dim', 0), cfg.get('gdn_value_dim', 0))


def flops_per_consumed_token(cfg: dict, kind: str, context: int, block: int) -> dict:
    """Scale per-processed-token cost by the stream factor of the objective."""
    rows = cfg.get('rows_per_update', 0)
    per_processed = flops_per_processed_token(cfg, kind, context, block)
    if kind == 'd1':
        factor = 2.0                                   # clean prefix + noisy block
    else:
        factor = (context - 1) / context if not rows else (context * rows - rows) / (context * rows)
    return {**per_processed, 'stream_factor': factor, 'total': per_processed['total'] * factor}


def inference_flops_per_generated_token(cfg: dict, kind: str, context: int, block: int,
                                        decode_steps: int) -> float:
    """Forward FLOPs per generated token at the frozen decode policy.

    AR emits one token per forward pass. D1's block-parallel decoder passes a whole
    block of `block` tokens through the model on every one of `decode_steps` rounds
    and commits the finalized block once, so it pays `decode_steps` forward passes
    per generated token plus one commit amortised over the block.
    """
    forward = flops_per_processed_token(cfg, kind, context, block)['total'] / 3.0
    if kind == 'd1':
        return decode_steps * forward + forward / block
    return forward


def resolving_power(n_seeds: int, sd: float = MEASURED_V1_SEED_SD_BPB) -> dict:
    """Two-sided 95% t half-width on the mean paired delta from n seeds."""
    half_width = T_CRIT_975[n_seeds - 1] * sd / math.sqrt(n_seeds)
    return {'seeds': n_seeds, 'half_width_bpb': half_width}


def session_plan(cfg: dict, ar_hidden: int, rate_flops_s: float, wall_seconds: float,
                 overhead_seconds: float, eval_seconds: float, seeds: list[int],
                 context: int, block: int, micro: int, accum: int) -> dict:
    """Turn a wall budget into frozen per-arm step and token budgets at matched FLOPs."""
    train_seconds = wall_seconds - overhead_seconds - eval_seconds
    train_flops = train_seconds * rate_flops_s
    per_arm = train_flops / (2 * len(seeds))
    d1 = flops_per_consumed_token(cfg, 'd1', context, block)['total']
    ar_cfg = {**cfg}
    ar_cfg['N'] = ar_parameter_count(cfg['vocab_size'], cfg['d_model'], cfg['n_layers'], ar_hidden)
    ar_cost = flops_per_consumed_token(ar_cfg, 'ar', context, block)['total']
    tokens_per_update = micro * accum * context
    steps_d1 = int(round(per_arm / (tokens_per_update * d1) / 10) * 10)
    alpha = d1 / ar_cost
    steps_ar = int(round(steps_d1 * alpha))
    d1_flops = steps_d1 * tokens_per_update * d1
    ar_flops = steps_ar * tokens_per_update * ar_cost
    return {
        'train_seconds': train_seconds,
        'train_flops': train_flops,
        'per_arm_flops': per_arm,
        'tokens_per_update': tokens_per_update,
        'd1': {'steps': steps_d1, 'tokens': steps_d1 * tokens_per_update,
               'flops': d1_flops, 'tokens_per_parameter': steps_d1 * tokens_per_update / cfg['N']},
        'ar': {'steps': steps_ar, 'tokens': steps_ar * tokens_per_update,
               'flops': ar_flops, 'tokens_per_parameter': steps_ar * tokens_per_update / ar_cfg['N']},
        'flop_ratio_d1_over_ar': alpha,
        'realised_mismatch': abs(d1_flops - ar_flops) / d1_flops,
        'screen_consumed_tokens': len(seeds) * (steps_d1 + steps_ar) * tokens_per_update,
        'screen_flops': len(seeds) * (d1_flops + ar_flops),
    }


def anchor_rate(context: int = MEASURED_T4_CONTEXT, block: int = 32) -> float:
    """Achieved FLOPs/s implied by the measured dense all-block T4 rate. DERIVED."""
    cfg = dict(DEFAULT_D1)
    cfg['N'] = d1_parameter_count(cfg)
    cost = flops_per_consumed_token(cfg, 'd1', context, block)['total']
    return MEASURED_T4_CONSUMED_TPS * cost


def anchor_scale_cell(rate_flops_s: float, train_seconds: float) -> dict:
    """What the same session buys at the ~109.1M anchor scale. DERIVED."""
    cfg = dict(DEFAULT_D1)
    cfg['N'] = d1_parameter_count(cfg)
    cost = flops_per_consumed_token(cfg, 'd1', 1024, 32)['total']
    tokens_per_update = 8 * 2 * 1024
    cell = {}
    session_flops = train_seconds * rate_flops_s
    for seeds in (1, 3, 6):
        per_arm = session_flops / (2 * seeds)
        tokens = per_arm / cost
        # Both arms cost `cost` per consumed token under a matched-FLOP budget, so
        # one seed's 380-update pair costs 2 * 380 * tokens_per_update * cost.
        sessions = seeds * 2 * 380 * tokens_per_update * cost / session_flops
        cell[str(seeds)] = {'per_arm_flops': per_arm, 'd1_tokens_per_seed': tokens,
                            'updates_per_seed': tokens / tokens_per_update,
                            'sessions_for_380_updates': sessions}
    return cell


def inference_matched_arm(cfg: dict, context: int, block: int, decode_steps: int,
                          wall_seconds: float = 900.0, seeds: int = 6) -> dict:
    """The AR arm wide enough to match D1's inference FLOPs per generated token.

    Width is scanned and the FFN width solved at each candidate, and an arm is
    accepted only when its *own* inference cost lands on D1's: sizing parameters from
    a per-token cost evaluated at the narrow width returns an arm that is cheaper than
    the match it claims, which is the error this construction exists to avoid. The
    result exists to be refused — under a matched training-FLOP budget the arm gets so
    few tokens per parameter that it cannot learn. DERIVED, on the ESTIMATE model.
    """
    d1 = dict(cfg)
    d1['N'] = d1_parameter_count(d1)
    d1_inference = inference_flops_per_generated_token(d1, 'd1', context, block, decode_steps)
    attended = mean_attended_length(context, block, block_causal=False)
    best = None
    for width in range(d1['d_model'] + 16, 8 * d1['d_model'], 16):
        attention = 12 * width * d1['n_layers'] * attended
        required = round((3 * d1_inference - attention) / 6)
        if required <= d1['N']:
            continue
        hidden, params, _ = match_ar_width(d1['vocab_size'], width, d1['n_layers'], required)
        arm = {**d1, 'd_model': width, 'N': params}
        ratio = inference_flops_per_generated_token(arm, 'ar', context, block, 1) / d1_inference
        gap = abs(1.0 - ratio)
        if best is None or gap < best[0]:
            best = (gap, width, hidden, params, ratio)
    assert best is not None
    gap, width, hidden, params, ratio = best
    arm = {**d1, 'd_model': width, 'N': params}
    cost = flops_per_consumed_token(arm, 'ar', context, block)['total']
    per_arm = wall_seconds * anchor_rate(context, block) / (2 * seeds)
    tokens = per_arm / cost
    return {'d_model': width, 'params': params, 'ffn_hidden': hidden,
            'width_over_d1': width / d1['d_model'], 'params_over_d1': params / d1['N'],
            'inference_ratio_at_s8': ratio, 'inference_match_gap': gap,
            'seeds': seeds, 'flops_per_consumed_token': cost, 'per_arm_flops': per_arm,
            'tokens_per_seed': tokens, 'tokens_per_parameter': tokens / params,
            'wall_seconds': wall_seconds,
            'd1_tokens_per_parameter': per_arm /
            flops_per_consumed_token(d1, 'd1', context, block)['total'] / d1['N'],
            'refused': tokens / params < 1.0}


def verify_recorded_counts(asserted_full: int | None = None, asserted_v1: int | None = None,
                           verify_dir: Path = Path('.verify'),
                           record_path: Path = Path('results_learning_comparison_cpu.json')) -> dict:
    """Refuse a parameter formula or arm config that no longer reproduces measurement.

    The two counts are read from the artifacts that measured them, not trusted from
    this file's own constants, so editing a constant to agree with a drifted formula
    fails here instead of certifying itself. Raises ValueError; it never warns.
    """
    asserted_full = RECORDED_FULL if asserted_full is None else asserted_full
    asserted_v1 = RECORDED_V1 if asserted_v1 is None else asserted_v1
    measured_full = int(json.loads(
        (verify_dir / 'd1-implementation' / 'full-model-cpu.json').read_text())['params'])
    measured_v1 = int(json.loads(record_path.read_text())['runs'][0]['params'])
    for name, measured, asserted, recomputed in (
            ('d1 default', measured_full, asserted_full, d1_parameter_count(DEFAULT_D1)),
            ('d1 v1 screen', measured_v1, asserted_v1, d1_parameter_count(V1_D1))):
        if not measured == asserted == recomputed:
            raise ValueError(f'{name} parameter count drifted: measured {measured:,}, '
                             f'asserted {asserted:,}, formula recomputes {recomputed:,}')
    return {'d1_default_params': measured_full, 'd1_v1_params': measured_v1,
            'sources': {str(verify_dir / 'd1-implementation' / 'full-model-cpu.json'): measured_full,
                        str(record_path) + ' runs[0].params': measured_v1}}


def verify_v2_cell(cell: dict) -> dict:
    """Refuse a v2 cell that has drifted from the frozen contract. Raises, never warns."""
    checks = []

    def require(name, ok, detail):
        if not ok:
            raise ValueError(f'v2 cell drifted: {name} ({detail})')
        checks.append(name)

    d1, ar, plan = cell['v2'], cell['v2']['ar_config'], cell['plan']
    require('d1 parameters', d1['d1_params'] == 3_630_360, d1['d1_params'])
    require('ar parameters', ar['params'] == 3_629_760, ar['params'])
    require('parameter gap inside 1%', ar['gap_fraction'] <= 0.01, ar['gap_fraction'])
    require('flop ratio 1.574', abs(d1['d1_per_consumed'] / d1['ar_per_consumed'] - 1.5738) <= 5e-4,
            d1['d1_per_consumed'] / d1['ar_per_consumed'])
    require('d1 per consumed 49.094 MFLOP',
            abs(d1['d1_per_consumed'] / 1e6 - 49.094) <= 1e-3, d1['d1_per_consumed'] / 1e6)
    require('ar per consumed 31.194 MFLOP',
            abs(d1['ar_per_consumed'] / 1e6 - 31.194) <= 1e-3, d1['ar_per_consumed'] / 1e6)
    require('380 / 598 updates', (plan['d1']['steps'], plan['ar']['steps']) == (380, 598),
            (plan['d1']['steps'], plan['ar']['steps']))
    require('6,225,920 / 9,797,632 consumed tokens',
            (plan['d1']['tokens'], plan['ar']['tokens']) == (6_225_920, 9_797_632),
            (plan['d1']['tokens'], plan['ar']['tokens']))
    require('equality to 0.01%', plan['realised_mismatch'] <= 1e-4, plan['realised_mismatch'])
    require('recorded mismatch 0.0075%', abs(plan['realised_mismatch'] - 7.5e-5) <= 1e-6,
            plan['realised_mismatch'])
    require('tokens per parameter 1.71 / 2.70',
            abs(plan['d1']['tokens_per_parameter'] - 1.71) <= 5e-3
            and abs(plan['ar']['tokens_per_parameter'] - 2.70) <= 5e-3,
            (plan['d1']['tokens_per_parameter'], plan['ar']['tokens_per_parameter']))
    require('900 s training in a 1,200 s cap',
            abs(plan['train_seconds'] - 900.0) <= 1.0 and plan['train_seconds'] < 1200.0,
            plan['train_seconds'])
    share = d1['inference_per_generated']
    require('inference 6.31x at S=8', abs(share['d1_s8'] / share['ar'] - 6.31) <= 0.005,
            share['d1_s8'] / share['ar'])
    require('inference 12.60x at S=16', abs(share['d1_s16'] / share['ar'] - 12.60) <= 0.01,
            share['d1_s16'] / share['ar'])
    match = cell['v2']['inference_match']
    require('inference match refused', match['refused'] and match['tokens_per_parameter'] < 0.5,
            match['tokens_per_parameter'])
    return {'checks': checks, 'count': len(checks)}


def document() -> dict:
    verify_recorded_counts()

    v2 = dict(V2_D1)
    v2['N'] = d1_parameter_count(v2)
    hidden, ar_params, ar_residual = match_ar_width(
        v2['vocab_size'], v2['d_model'], v2['n_layers'], v2['N'])
    context, block = 1024, 32
    rate = anchor_rate()
    plan = session_plan(v2, hidden, rate, wall_seconds=1200.0, overhead_seconds=120.0,
                        eval_seconds=180.0, seeds=[17, 23, 29, 41, 43, 47], context=context,
                        block=block, micro=8, accum=2)
    record = {
        'schema': 'learning-comparison-v2-arithmetic',
        'label': 'ESTIMATE and DERIVED only; no FLOP count here is measured',
        'anchors': {
            'd1_default_params': d1_parameter_count(DEFAULT_D1),
            'd1_v1_params': d1_parameter_count(V1_D1),
            'measured_t4_consumed_tokens_per_second': MEASURED_T4_CONSUMED_TPS,
            'measured_t4_processed_tokens_per_second': MEASURED_T4_PROCESSED_TPS,
            'derived_t4_flops_per_second': rate,
        },
        'v2': {
            'd1_config': v2,
            'd1_params': v2['N'],
            'ar_config': {'hidden': hidden, 'params': ar_params, 'residual': ar_residual,
                          'gap_fraction': abs(ar_residual) / v2['N']},
            'context': context, 'block': block,
            'd1_per_processed': flops_per_processed_token(v2, 'd1', context, block),
            'ar_per_processed': flops_per_processed_token({**v2, 'N': ar_params}, 'ar', context, block),
            'd1_per_consumed': flops_per_consumed_token(v2, 'd1', context, block)['total'],
            'ar_per_consumed': flops_per_consumed_token({**v2, 'N': ar_params}, 'ar', context, block)['total'],
            'inference_per_generated': {
                'd1_s8': inference_flops_per_generated_token(v2, 'd1', context, block, 8),
                'd1_s16': inference_flops_per_generated_token(v2, 'd1', context, block, 16),
                'ar': inference_flops_per_generated_token({**v2, 'N': ar_params}, 'ar', context, block, 1),
            },
            'inference_match': inference_matched_arm(v2, context, block, 8),
        },
        'plan': plan,
        'anchor_scale_cell': anchor_scale_cell(rate, plan['train_seconds']),
        'resolving_power': {n: resolving_power(n) for n in (3, 6, 12)},
    }
    verify_v2_cell(record)
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--json', action='store_true', help='emit the record as JSON')
    parser.add_argument('--verify', action='store_true',
                        help='print the frozen-cell checks and their sources')
    args = parser.parse_args()
    record = document()
    if args.verify:
        checks = verify_v2_cell(record)
        print(json.dumps({'checks': checks,
                          'recorded_counts': verify_recorded_counts()}, indent=2))
        return
    if args.json:
        print(json.dumps(record, indent=2))
        return
    v2, plan, anchors = record['v2'], record['plan'], record['anchors']
    print(f"anchor: {anchors['d1_default_params']:,} params x "
          f"{anchors['measured_t4_consumed_tokens_per_second']:,.2f} consumed tok/s "
          f"-> {anchors['derived_t4_flops_per_second'] / 1e12:.3f} TFLOP/s (DERIVED)")
    print(f"D1  {v2['d1_params']:,} params")
    print(f"AR  {v2['ar_config']['params']:,} params, ffw {v2['ar_config']['hidden']}, "
          f"gap {v2['ar_config']['residual']:+d} ({v2['ar_config']['gap_fraction']:.4%})")
    print(f"D1  {v2['d1_per_consumed'] / 1e6:.3f} MFLOP/consumed token, "
          f"attention {100 * v2['d1_per_processed']['attention_share']:.2f}% of processed")
    print(f"AR  {v2['ar_per_consumed'] / 1e6:.3f} MFLOP/consumed token, "
          f"attention {100 * v2['ar_per_processed']['attention_share']:.2f}% of processed")
    print(f"ratio {v2['d1_per_consumed'] / v2['ar_per_consumed']:.4f}")
    share = v2['inference_per_generated']
    print(f"inference per generated token: D1 S=8 {share['d1_s8'] / 1e6:.2f} MFLOP vs AR "
          f"{share['ar'] / 1e6:.2f} MFLOP -> {share['d1_s8'] / share['ar']:.2f}x; "
          f"S=16 {share['d1_s16'] / share['ar']:.2f}x")
    print(f"plan: {plan['train_seconds']:.0f}s train -> D1 {plan['d1']['steps']} steps "
          f"({plan['d1']['tokens']:,} tokens, {plan['d1']['tokens_per_parameter']:.2f}/param), "
          f"AR {plan['ar']['steps']} steps ({plan['ar']['tokens']:,} tokens, "
          f"{plan['ar']['tokens_per_parameter']:.2f}/param)")
    print(f"      realised FLOP mismatch {plan['realised_mismatch']:.5%}; screen consumes "
          f"{plan['screen_consumed_tokens'] / 1e6:.1f}M tokens, {plan['screen_flops'] / 1e12:.1f} TFLOP")
    for n, rp in record['resolving_power'].items():
        print(f"      n={n} seeds: 95% half-width {rp['half_width_bpb']:.4f} bits/byte")
    print("at the 109.1M anchor scale, the same session buys:")
    for seeds, cell in record['anchor_scale_cell'].items():
        print(f"      {seeds} seeds: D1 {cell['d1_tokens_per_seed'] / 1e3:.0f}k tokens/seed, "
              f"{cell['updates_per_seed']:.1f} updates; "
              f"{cell['sessions_for_380_updates']:.0f} sessions for a 380-update budget")


if __name__ == '__main__':
    main()
