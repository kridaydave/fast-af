#!/usr/bin/env python3
"""Track A #3: attention KV eviction parity probe (128-token window + 4 sinks).

Frozen FAIL bar, fixed before any run and never moved afterwards: top-1 parity
below 90% on random weights. The window, the sink count and the bar are module
constants, not flags, so a run cannot quietly retune them.

Design: research/wave3-designs.md, "Attention KV eviction". Only the attention
layers are evicted; GDN's recurrent and convolution state is retained unchanged,
because the hypothesis is that GDN carries long-range state. This probe runs on
random weights on CPU, so it says nothing about CUDA, T4 throughput or the
quality of a trained model.
"""
import argparse
import json
from pathlib import Path
import sys
import time

import torch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.d1_model import AttentionState, D1Cache, D1Config, D1LM
from scripts.track_a_probes import (FIRST_TOKEN, VOCAB_SIZE, build_model, config_dict,
                                    provenance, source_sha256, write_report)

SINKS = 4
WINDOW = 128
FAIL_BELOW_TOP1_PARITY = 0.90
CONTEXT = 1024
GREEDY_TOKENS = 256  # self-feeding block-greedy comparison length
SEED = 0
DISALLOWED = (0, 2, 3, 4)


def evict_attention_cache(cache: D1Cache | None, window: int | None = None,
                          sinks: int | None = None) -> D1Cache | None:
    """Keep the first `sinks` and the last `window` attention positions per layer.

    `cache.tokens` still counts every position the model has consumed: eviction
    drops stored state, not the position accounting. Everything else, including
    every GDN recurrent/convolution state, is passed through untouched.
    """
    window = WINDOW if window is None else window
    sinks = SINKS if sinks is None else sinks
    if cache is None:
        return None
    layers = []
    for state in cache.layers:
        if isinstance(state, AttentionState):
            kept = []
            for tensor in (state.keys, state.values):
                if tensor.shape[2] > sinks + window:
                    tensor = torch.cat((tensor[:, :, :sinks], tensor[:, :, -window:]), dim=2)
                kept.append(tensor)
            layers.append(AttentionState(*kept))
        else:
            layers.append(state)
    return D1Cache(tuple(layers), cache.tokens)


def attention_cache_bytes(cache: D1Cache | None) -> int:
    if cache is None:
        return 0
    return sum(state.keys.numel() * state.keys.element_size()
               + state.values.numel() * state.values.element_size()
               for state in cache.layers if isinstance(state, AttentionState))


def teacher_forced(model: D1LM, tokens: torch.Tensor, evict: bool,
                   window: int | None = None,
                   sinks: int | None = None) -> tuple[torch.Tensor, D1Cache | None]:
    """Whole-block forward over a fixed token sequence, evicting between blocks."""
    block = model.cfg.block_size
    cache, pieces = None, []
    for start in range(0, tokens.shape[1], block):
        if evict:
            cache = evict_attention_cache(cache, window, sinks)
        logits, cache = model.forward_block(tokens[:, start:start + block], cache)
        pieces.append(logits.float())
    return torch.cat(pieces, dim=1), cache


def block_greedy(model: D1LM, prompt: torch.Tensor, new_tokens: int, evict: bool) -> torch.Tensor:
    """Self-feeding decode: one argmax fill per block, then the clean commit pass."""
    block = model.cfg.block_size
    cache = None
    for start in range(0, prompt.shape[1], block):
        _, cache = model.forward_block(prompt[:, start:start + block], cache)
    result = prompt
    for _ in range(new_tokens // block):
        if evict:
            cache = evict_attention_cache(cache)
        logits, _ = model.forward_block(prompt.new_zeros(prompt.shape[0], block), cache)
        logits = logits.float()
        logits[..., list(DISALLOWED)] = -torch.inf
        chosen = logits.argmax(-1)
        _, cache = model.forward_block(chosen, cache)
        result = torch.cat((result, chosen), dim=1)
    return result


def top1_parity(full: torch.Tensor, evicted: torch.Tensor) -> float:
    if full.shape != evicted.shape:
        raise ValueError('parity needs matching logit shapes')
    return float((full.argmax(-1) == evicted.argmax(-1)).float().mean())


def verdict(parity: float) -> str:
    return 'PASS' if parity >= FAIL_BELOW_TOP1_PARITY else 'FAIL'


def full_width_cache_bytes() -> dict[str, int]:
    """DERIVED arithmetic only: the design's fp16 numbers at the frozen D1 config.

    No run produces these bytes; the probe model is narrower and runs in FP32.
    """
    cfg = D1Config()
    layers = cfg.n_layers // cfg.attention_every
    per_position = 2 * cfg.kv_heads * cfg.head_dim * 2
    return {'full': per_position * CONTEXT * layers,
            'evicted': per_position * (SINKS + WINDOW) * layers}


def probe() -> dict:
    frozen = source_sha256('probe_kv_eviction.py', 'track_a_probes.py')
    start = time.monotonic()
    # No probe needs grad. `with torch.no_grad()` restores the caller's state on
    # the way out; a bare set_grad_enabled(False) here left grad off for every
    # test that ran after a probe in the same process.
    with torch.no_grad():
        model = build_model(SEED, CONTEXT + GREEDY_TOKENS)
        generator = torch.Generator().manual_seed(SEED + 1)
        tokens = torch.randint(FIRST_TOKEN, VOCAB_SIZE, (1, CONTEXT), generator=generator)
        full_logits, full_cache = teacher_forced(model, tokens, evict=False)
        evicted_logits, _ = teacher_forced(model, tokens, evict=True)
        noop_logits, _ = teacher_forced(model, tokens, evict=True, window=CONTEXT)
        parity = top1_parity(full_logits, evicted_logits)
        # Diagnostics only: the frozen bar above is top-1 parity and nothing else.
        log_full, log_evicted = full_logits.log_softmax(-1), evicted_logits.log_softmax(-1)
        kl_nats = float((log_full.exp() * (log_full - log_evicted)).sum(-1).mean())
        greedy_full = block_greedy(model, tokens, GREEDY_TOKENS, evict=False)
        greedy_evicted = block_greedy(model, tokens, GREEDY_TOKENS, evict=True)
        full_bytes, evicted_bytes = attention_cache_bytes(full_cache), attention_cache_bytes(
            evict_attention_cache(full_cache))
        return {
            'id': 'track-a-3-kv-eviction',
            'status': verdict(parity),
            'frozen_bar': {'metric': 'top-1 parity on random weights',
                           'fail_below': FAIL_BELOW_TOP1_PARITY, 'sinks': SINKS, 'window': WINDOW},
            'measured': {'top1_parity': parity, 'positions': int(full_logits.shape[1]),
                         'kl_nats_per_position': kl_nats,
                         'greedy_agreement_diagnostic': float(
                             (greedy_full == greedy_evicted).float().mean()),
                         'greedy_tokens': int(greedy_full.shape[1] - tokens.shape[1]),
                         'cache_bytes_full': full_bytes, 'cache_bytes_evicted': evicted_bytes,
                         'cache_reduction': 1.0 - evicted_bytes / full_bytes},
            'instrument_check': {'identical_without_eviction': bool(torch.equal(full_logits, noop_logits)),
                                 'parity_without_eviction': top1_parity(full_logits, noop_logits)},
            'full_width_derived_fp16_bytes': full_width_cache_bytes(),
            'config': {**config_dict(CONTEXT + GREEDY_TOKENS), 'seed': SEED, 'batch': 1,
                       'prompt_positions': CONTEXT, 'greedy_tokens': GREEDY_TOKENS,
                       'weights': 'random initialization; no checkpoint',
                       'attention_layers': model.cfg.n_layers // model.cfg.attention_every,
                       'evicted_layers': 'every attention layer; GDN state retained'},
            'scope': 'CPU FP32 parity only; no CUDA, T4 throughput or model-quality claim',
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
