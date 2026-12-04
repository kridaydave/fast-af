#!/usr/bin/env python3
"""Track A #1: cached-mask skip in the D1 block decoder (bit-identical variant).

Frozen FAIL bar, fixed before any run and never moved afterwards: any token
mismatch across 8,192 generated tokens, or fewer than 15% fewer forward passes.

Design: research/wave3-designs.md, "Cached masks". The exact variant skips the
remaining denoise rounds of a block when the model's predicted tokens at every
still-pending position are bit-identical to the previous round's predictions, and
commits those cached predictions instead. The reference decoder is
`D1LM.generate`'s fixed-length greedy confidence decode, reproduced here so a
test can pin it against the model and a stub can drive the skip rule.

This probe runs on random weights on CPU. It measures decode equivalence and
forward counts; it says nothing about CUDA, T4 throughput or model quality, and
random weights are not a trained model's convergence behaviour.
"""
import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
import statistics
import sys
import time

import torch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.d1_model import D1Config, D1LM
from scripts.track_a_probes import (FIRST_TOKEN, VOCAB_SIZE, config_dict, provenance,
                                    source_sha256, write_report)

STEPS = 8
PROMPTS = 8
PROMPT_TOKENS = 128
GENERATED_TOKENS = 1024
TOKENS_COMPARED = PROMPTS * GENERATED_TOKENS
MAX_TOKEN_MISMATCHES = 0
MIN_FORWARD_REDUCTION = 0.15
CONTEXT = PROMPT_TOKENS + GENERATED_TOKENS
SEED = 0
# This probe's own model: 8 layers, 4 attention layers, d_model 160. The bar counts
# tokens and forwards, not parameters, so width does not touch it; the narrower
# model is what lets 8,192 generated tokens fit a single-thread 15-minute budget.
DECODE_CONFIG = D1Config(d_model=160, n_layers=8, attention_every=4, query_heads=5,
                         kv_heads=1, head_dim=32, ffn_hidden=432, gdn_heads=2,
                         gdn_key_dim=64, gdn_value_dim=128, conv_width=4, block_size=32)
DISALLOWED = (0, 2, 3, 4)


def decode(forward, prompt: torch.Tensor, block_size: int, max_new_tokens: int,
           steps: int = STEPS, skip: bool = False) -> dict:
    """Fixed-length greedy confidence decode over a whole-block prompt.

    `forward(tokens, cache)` returns one block of logits and a candidate cache.
    `skip=False` reproduces `D1LM.generate` for a whole-block prompt; `skip=True`
    adds the exact round-skip. The schedule and the commit pass are otherwise
    identical, so every difference in the token stream or the pass count is the
    skip's.
    """
    if max_new_tokens < 1 or prompt.shape[1] % block_size:
        raise ValueError('decode needs a whole-block prompt and a positive length')
    passes = 0
    cache = None
    for start in range(0, prompt.shape[1], block_size):
        _, cache = forward(prompt[:, start:start + block_size], cache)
        passes += 1
    result = prompt
    remaining, rounds, commits, rounds_skipped, skips = max_new_tokens, 0, 0, 0, 0
    while remaining:
        take = min(block_size, remaining)
        active = prompt.new_zeros(prompt.shape[0], take)
        pending = torch.ones_like(active, dtype=torch.bool)
        scheduled = min(steps, take)
        previous = None
        for round_index in range(scheduled):
            logits, _ = forward(active, cache)
            passes += 1
            rounds += 1
            logits = logits.float()
            logits[..., list(DISALLOWED)] = -torch.inf
            confidence, predictions = logits.softmax(-1).max(-1)
            stable = (skip and previous is not None and bool(pending.any())
                      and torch.equal(predictions[pending], previous[pending]))
            unfilled = int(pending[0].sum())
            count = unfilled if stable else math.ceil(unfilled / (scheduled - round_index))
            chosen = confidence.masked_fill(~pending, -torch.inf).topk(count, dim=1).indices
            active.scatter_(1, chosen, predictions.gather(1, chosen))
            pending.scatter_(1, chosen, False)
            previous = predictions
            if stable:
                rounds_skipped += scheduled - round_index - 1
                skips += 1
                break
        _, cache = forward(active, cache)
        passes += 1
        commits += 1
        result = torch.cat((result, active), dim=1)
        remaining -= take
    return {'tokens': result, 'passes': passes, 'prefill_passes': prompt.shape[1] // block_size,
            'denoise_rounds': rounds, 'commit_passes': commits,
            'rounds_skipped': rounds_skipped, 'skip_events': skips}


def build_probe_model(seed: int, context: int) -> D1LM:
    torch.manual_seed(seed)
    return D1LM(VOCAB_SIZE, context, DECODE_CONFIG, 'torch').eval()


def forward_reduction(reference_passes: int, variant_passes: int) -> float:
    return 1.0 - variant_passes / reference_passes


def verdict(mismatches: int, reduction: float) -> str:
    passes = mismatches <= MAX_TOKEN_MISMATCHES and reduction >= MIN_FORWARD_REDUCTION
    return 'PASS' if passes else 'FAIL'


def run_prompt(model, prompt: torch.Tensor, skip: bool) -> tuple[dict, float]:
    start = time.monotonic()
    result = decode(model.forward_block, prompt, model.cfg.block_size, GENERATED_TOKENS,
                    STEPS, skip)
    return result, (time.monotonic() - start) * 1e3


def probe() -> dict:
    frozen = source_sha256('probe_cached_mask_skip.py', 'track_a_probes.py')
    start = time.monotonic()
    # No probe needs grad. `with torch.no_grad()` restores the caller's state on
    # the way out; a bare set_grad_enabled(False) here left grad off for every
    # test that ran after a probe in the same process.
    with torch.no_grad():
        model = build_probe_model(SEED, CONTEXT)
        generator = torch.Generator().manual_seed(SEED + 1)
        prompts = torch.randint(FIRST_TOKEN, VOCAB_SIZE, (PROMPTS, PROMPT_TOKENS),
                                generator=generator)
        rows, mismatched_tokens = [], 0
        for index in range(PROMPTS):
            prompt = prompts[index:index + 1]
            reference, reference_ms = run_prompt(model, prompt, skip=False)
            variant, variant_ms = run_prompt(model, prompt, skip=True)
            mismatches = int((reference['tokens'] != variant['tokens']).sum())
            mismatched_tokens += mismatches
            rows.append({'prompt': index, 'token_mismatches': mismatches,
                         'reference_passes': reference['passes'],
                         'variant_passes': variant['passes'],
                         'forward_reduction': round(forward_reduction(
                             reference['passes'], variant['passes']), 4),
                         'skip_events': variant['skip_events'],
                         'rounds_skipped': variant['rounds_skipped'],
                         'reference_ms': round(reference_ms, 1),
                         'variant_ms': round(variant_ms, 1)})
        reference_passes = sum(row['reference_passes'] for row in rows)
        variant_passes = sum(row['variant_passes'] for row in rows)
        reduction = forward_reduction(reference_passes, variant_passes)
        reference_ms = statistics.median(row['reference_ms'] for row in rows)
        variant_ms = statistics.median(row['variant_ms'] for row in rows)
        return {
            'id': 'track-a-1-cached-mask-skip',
            'status': verdict(mismatched_tokens, reduction),
            'frozen_bar': {'max_token_mismatches': MAX_TOKEN_MISMATCHES,
                           'min_forward_reduction': MIN_FORWARD_REDUCTION,
                           'tokens_compared': TOKENS_COMPARED},
            'measured': {'tokens_compared': TOKENS_COMPARED, 'token_mismatches': mismatched_tokens,
                         'reference_passes': reference_passes, 'variant_passes': variant_passes,
                         'forward_reduction': reduction,
                         'skip_events': sum(row['skip_events'] for row in rows),
                         'rounds_skipped': sum(row['rounds_skipped'] for row in rows),
                         'latency_reduction': 1.0 - variant_ms / reference_ms,
                         'median_ms_reference_per_prompt': round(reference_ms, 1),
                         'median_ms_variant_per_prompt': round(variant_ms, 1)},
            'config': {**config_dict(CONTEXT), 'model': {**asdict(DECODE_CONFIG), 'vocab_size': VOCAB_SIZE,
                       'context': CONTEXT}, 'seed': SEED, 'batch': 1, 'steps': STEPS,
                       'prompts': PROMPTS, 'prompt_tokens': PROMPT_TOKENS,
                       'generated_tokens_per_prompt': GENERATED_TOKENS,
                       'weights': 'random initialization; no checkpoint',
                       'decoder': 'fixed-length greedy confidence decode (D1LM.generate)'},
            'per_prompt': rows,
            'scope': 'CPU FP32 decode equivalence only; no CUDA, T4 throughput or quality claim',
            'elapsed_seconds': round(time.monotonic() - start, 2),
            'provenance': provenance(torch.device('cpu')),
            'frozen_source_sha256': frozen,
        }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args(argv)
    report = probe()
    write_report(args.out, report)
    print(json.dumps(report))
    return 0 if report['status'] == 'PASS' else 1


if __name__ == '__main__':
    raise SystemExit(main())
