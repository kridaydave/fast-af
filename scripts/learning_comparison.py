#!/usr/bin/env python3
"""Bounded matched-compute learning comparison: D1 hybrid vs a causal AR baseline.

The claim under test and every frozen choice live in
[docs/LEARNING_COMPARISON.md](../docs/LEARNING_COMPARISON.md). This harness
implements that protocol on a CPU-scale fixture, writes the common held-out
measure (bits per byte on identical held-out bytes) with uncertainty, and keeps
consumed, processed and scored tokens separate.

A result from this harness is a CPU screen: it can reject an arm, and it cannot
certify one. CPU measurements say nothing about CUDA, T4, throughput or model
quality at scale.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

if __package__:
    from .d1_model import D1Config, D1LM
    from .prepare_corpus import filehash
    from .train_diffusion import (ShardLoader, all_blocks_diffusion_mask, build_optimizer,
                                  bundle_provenance, bundle_vocab, load_manifest, lr_at,
                                  model_masked_loss)
else:
    from d1_model import D1Config, D1LM
    from prepare_corpus import filehash
    from train_diffusion import (ShardLoader, all_blocks_diffusion_mask, build_optimizer,
                                 bundle_provenance, bundle_vocab, load_manifest, lr_at,
                                 model_masked_loss)

SCHEMA = 'learning-comparison/v1'
EOS_ID = 1

# Frozen before any held-out comparison result. See docs/LEARNING_COMPARISON.md.
FROZEN = {
    'protocol_version': 'learning-comparison-v1',
    'fixture': 'fixtures/learning-comparison/v1',
    'fixture_manifest_sha256': '5572610d320abb678d6201ed947f746ab22eab76b91b5be73c699a62ceea67ff',
    'tokenizer_sha256': '0231b34886366c0583e980aab28c633f2262a24f12f6353fe62ca608077d691e',
    'seq_len': 128,
    'block_size': 16,
    'batch_size': 8,
    'steps': 30,
    'seed_list': (17, 23, 29),
    'warmup_ratio': 0.06,
    'lr': 3e-4,
    'weight_decay': 0.1,
    'betas': (0.9, 0.95),
    'eps': 1e-8,
    'grad_clip': 1.0,
    'mask_min': 0.1,
    'mask_max': 0.9,
    'd1': {'d_model': 128, 'n_layers': 4, 'attention_every': 4, 'query_heads': 4,
           'kv_heads': 2, 'head_dim': 32, 'ffn_hidden': 352, 'gdn_heads': 2,
           'gdn_key_dim': 32, 'gdn_value_dim': 64, 'conv_width': 4, 'block_size': 16},
    'ar': {'n_heads': 4},
    'parameter_tolerance': 0.01,
    'decision_margin_bpb': 0.02,
    'learning_floor_margin_bpb': 0.10,
    'bootstrap_iterations': 2000,
    'bootstrap_seed': 1234,
    'wall_cap_seconds': 360,
}

DECISION = {
    'favours_d1': 'mean paired delta >= +{margin:.3f} bits/byte with every seed positive '
                  'and every within-run 95% CI excluding 0',
    'rejects_d1': 'mean paired delta <= -{margin:.3f} bits/byte with every seed negative '
                  'and every within-run 95% CI excluding 0',
    'otherwise': 'inconclusive; only a GPU-scale matched run can separate the arms',
}


class Schedule:
    """Field holder for the repo's optimizer/LR helpers, which take a config object."""

    def __init__(self, **fields):
        self.__dict__.update(fields)


# ---------------------------------------------------------------- models

def _rope(length: int, dim: int, base: float = 10_000.0) -> tuple[torch.Tensor, torch.Tensor]:
    """Rotary factors at FULL head_dim, [length, dim], so they broadcast onto q/k.

    `_rotate_half` rotates the two halves of the last axis against each other, so
    each frequency must appear twice: once for a coordinate and once for its
    partner. Building the factors at dim/2 leaves the last axis half-length and
    fails to broadcast against q/k, which carry the batch and head axes.
    """
    inverse = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
    angles = torch.arange(length).float()[:, None] * inverse[None, :]
    cos, sin = angles.cos(), angles.sin()
    return torch.cat((cos, cos), dim=-1), torch.cat((sin, sin), dim=-1)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


class CausalAttention(nn.Module):
    """Conventional multi-head causal self-attention with rotary positions."""

    def __init__(self, d_model: int, n_heads: int):
        super().__init__()
        if d_model % n_heads:
            raise ValueError('d_model must be divisible by n_heads')
        self.n_heads, self.head_dim = n_heads, d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, length, d_model = x.shape
        q, k, v = self.qkv(x).split(d_model, dim=-1)
        q, k, v = (t.reshape(batch, length, self.n_heads, self.head_dim).transpose(1, 2)
                   for t in (q, k, v))
        cos, sin = _rope(length, self.head_dim)
        cos, sin = cos.to(x.device), sin.to(x.device)
        q = q * cos + _rotate_half(q) * sin
        k = k * cos + _rotate_half(k) * sin
        output = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=False)
        return self.o_proj(output.transpose(1, 2).reshape(batch, length, d_model))


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, hidden: int):
        super().__init__()
        self.gate = nn.Linear(d_model, hidden, bias=False)
        self.up = nn.Linear(d_model, hidden, bias=False)
        self.down = nn.Linear(hidden, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(F.silu(self.gate(x)) * self.up(x))


class ARBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, ffn_hidden: int):
        super().__init__()
        self.norm1 = nn.RMSNorm(d_model, eps=1e-5)
        self.attn = CausalAttention(d_model, n_heads)
        self.norm2 = nn.RMSNorm(d_model, eps=1e-5)
        self.ffn = SwiGLU(d_model, ffn_hidden)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        return x + self.ffn(self.norm2(x))


class CausalARLM(nn.Module):
    """Conventional causal AR transformer: pre-norm, RoPE MHA, SwiGLU, tied embeddings."""

    def __init__(self, vocab_size: int, seq_len: int, d_model: int, n_layers: int,
                 n_heads: int, ffn_hidden: int):
        super().__init__()
        self.vocab_size, self.seq_len = vocab_size, seq_len
        self.tokens = nn.Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList([ARBlock(d_model, n_heads, ffn_hidden)
                                     for _ in range(n_layers)])
        self.norm = nn.RMSNorm(d_model, eps=1e-5)
        nn.init.normal_(self.tokens.weight, std=0.02)
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, std=0.02)
        for block in self.blocks:
            for output in (block.attn.o_proj, block.ffn.down):
                nn.init.normal_(output.weight, std=0.02 / math.sqrt(2 * n_layers))

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        if inputs.ndim != 2 or inputs.shape[1] > self.seq_len:
            raise ValueError('expected [batch, seq_len <= configured]')
        hidden = self.tokens(inputs)
        for block in self.blocks:
            hidden = block(hidden)
        return F.linear(self.norm(hidden), self.tokens.weight)


def count_parameters(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())


def build_d1(frozen) -> D1LM:
    return D1LM(frozen['vocab_size'], frozen['seq_len'], D1Config(**frozen['d1']),
                backend=frozen['d1_backend'])


def ar_parameter_count(vocab_size: int, d_model: int, n_layers: int, hidden: int) -> int:
    embedding = vocab_size * d_model
    per_block = 4 * d_model * d_model + 3 * d_model * hidden + 2 * d_model
    return embedding + n_layers * per_block + d_model


def match_ar_width(target_params: int, frozen) -> tuple[int, int]:
    """FFN hidden width that lands the AR arm closest to the D1 parameter count.

    Width, depth and tied embeddings are held equal to D1, so the hidden width is
    the only free count and the parameter count is linear in it. The residual gap
    is at most half of one hidden row per layer, far inside the frozen tolerance.
    """
    d_model = frozen['d1']['d_model']
    vocab = frozen['vocab_size']
    n_layers = frozen['d1']['n_layers']
    best = None
    for hidden in range(8, 8 * d_model):
        total = ar_parameter_count(vocab, d_model, n_layers, hidden)
        gap = abs(total - target_params)
        if best is None or gap < best[0]:
            best = (gap, hidden, total)
    assert best is not None
    return best[1], best[2]


def build_ar(frozen, hidden: int) -> CausalARLM:
    return CausalARLM(frozen['vocab_size'], frozen['seq_len'], frozen['d1']['d_model'],
                      frozen['d1']['n_layers'], frozen['ar']['n_heads'], hidden)


# ---------------------------------------------------------------- data order

def materialize_batches(bundle, steps: int, batch_size: int, seed: int, vocab: int,
                        seq_len: int, split: str = 'train', verify_hashes: bool = False):
    """One fixed list of batches, hashed, shared byte-for-byte by both arms."""
    loader = ShardLoader(bundle, split, batch_size, seed, verify_hashes, vocab=vocab,
                         finite=True)
    batches = []
    for _ in range(steps):
        try:
            batch = next(loader)
        except StopIteration:
            break
        if batch.ndim != 2 or batch.shape[1] != seq_len:
            raise ValueError('unexpected batch shape; exact consumed-token accounting '
                             'requires whole batches')
        batches.append(batch.clone())
    if len(batches) != steps:
        raise ValueError(f'fixture split exhausted: {len(batches)} of {steps} batches')
    hasher = hashlib.sha256()
    for batch in batches:
        hasher.update(batch.numpy().astype('<u2').tobytes())
    return batches, hasher.hexdigest()


def held_out_units(bundle, batch_size: int, vocab: int, seq_len: int) -> torch.Tensor:
    loader = ShardLoader(bundle, 'validation', batch_size, 17, False, vocab=vocab, finite=True)
    units = []
    while True:
        try:
            units.append(next(loader))
        except StopIteration:
            break
    return torch.cat(units, dim=0)


# ---------------------------------------------------------------- training

def schedule_fields(frozen, steps: int) -> Schedule:
    return Schedule(lr=frozen['lr'], steps=steps,
                    warmup=max(1, round(frozen['warmup_ratio'] * steps)),
                    weight_decay=frozen['weight_decay'], beta1=frozen['betas'][0],
                    beta2=frozen['betas'][1], eps=frozen['eps'], fused_optimizer=False)


def _optimizer_and_schedule(model, frozen, steps):
    fields = schedule_fields(frozen, steps)
    optimizer = build_optimizer(model, fields)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: lr_at(step, fields) / fields.lr)
    return optimizer, scheduler


def train_d1(model, batches, frozen, generator):
    """All-block supervision through the repo's own masked-loss path."""
    optimizer, scheduler = _optimizer_and_schedule(model, frozen, len(batches))
    consumed = processed = scored = 0
    losses = []
    started = time.perf_counter()
    model.train()
    for step, targets in enumerate(batches):
        inputs, loss_mask = all_blocks_diffusion_mask(
            targets, frozen['block_size'], min_ratio=frozen['mask_min'],
            max_ratio=frozen['mask_max'], generator=generator)
        optimizer.zero_grad(set_to_none=True)
        loss = model_masked_loss(model, inputs, targets, loss_mask, clean_inputs=targets)
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError(f'non-finite D1 loss at step {step + 1}')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), frozen['grad_clip'])
        optimizer.step()
        scheduler.step()
        consumed += int(targets.numel())
        processed += 2 * int(inputs.numel())
        scored += int(loss_mask.sum())
        losses.append(float(loss.detach()))
    return {'consumed': consumed, 'processed': processed, 'scored': scored,
            'optimizer_steps': len(batches), 'wall_seconds': time.perf_counter() - started,
            'losses': losses}


def train_ar(model, batches, frozen):
    """Standard shifted next-token cross-entropy."""
    optimizer, scheduler = _optimizer_and_schedule(model, frozen, len(batches))
    consumed = processed = scored = 0
    losses = []
    started = time.perf_counter()
    model.train()
    for step, targets in enumerate(batches):
        optimizer.zero_grad(set_to_none=True)
        logits = model(targets[:, :-1])
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets[:, 1:].reshape(-1))
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError(f'non-finite AR loss at step {step + 1}')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), frozen['grad_clip'])
        optimizer.step()
        scheduler.step()
        consumed += int(targets.numel())
        processed += int(targets[:, :-1].numel())
        scored += int(targets[:, 1:].numel())
        losses.append(float(loss.detach()))
    return {'consumed': consumed, 'processed': processed, 'scored': scored,
            'optimizer_steps': len(batches), 'wall_seconds': time.perf_counter() - started,
            'losses': losses}


# ---------------------------------------------------------------- common measure

def scored_positions(length: int, block_size: int) -> torch.Tensor:
    """Token positions both arms score: whole blocks after the first.

    Block 0 has no clean prefix, so D1 cannot predict it; the AR arm drops the
    same positions so both arms are scored on identical held-out bytes.
    """
    if length % block_size:
        raise ValueError('sequence length must be a whole number of blocks')
    return torch.arange(block_size, length)


def scored_mask(units: torch.Tensor, block_size: int) -> torch.Tensor:
    keep = units != EOS_ID                     # document boundaries are not bytes
    keep[:, :block_size] = False
    return keep


def token_bytes_from_tokenizer(tokenizer, vocab_size: int) -> np.ndarray:
    """UTF-8 byte length of each vocabulary entry, decoded exactly."""
    table = np.zeros(vocab_size, dtype=np.int64)
    for token in range(vocab_size):
        table[token] = len(tokenizer.decode([token], skip_special_tokens=False).encode('utf-8'))
    return table


def token_byte_values(tokenizer, vocab_size: int) -> list[bytes]:
    """Exact UTF-8 bytes of each vocabulary entry, for the byte-unigram floor."""
    return [tokenizer.decode([token], skip_special_tokens=False).encode('utf-8')
            for token in range(vocab_size)]


def byte_unigram_floor(train_batches, units, frozen, byte_values) -> dict:
    """Model-free floor: bits/byte of a byte unigram fitted on the training split.

    Coverage alone can look like learning. This baseline sees every byte of the
    training split with no context, and is scored on exactly the held-out bytes
    the arms are scored on. Add-0.5 smoothing over the 256 byte values is fixed
    in advance.
    """
    counts = np.zeros(256, dtype=np.float64)
    for batch in train_batches:
        for token in batch.reshape(-1).tolist():
            if token < len(byte_values) and token not in (0, 1, 2, 3, 4):
                counts += np.bincount(np.frombuffer(byte_values[token], dtype=np.uint8),
                                      minlength=256)
    probabilities = (counts + 0.5) / (counts.sum() + 0.5 * 256)
    keep = scored_mask(units, frozen['block_size'])
    held_out = units[keep].tolist()
    total_bits, total_bytes = 0.0, 0
    for token in held_out:
        for byte in byte_values[token]:
            total_bits += -math.log2(float(probabilities[byte]))
            total_bytes += 1
    return {'bits_per_byte': total_bits / total_bytes, 'scored_bytes': total_bytes,
            'scored_tokens': len(held_out), 'smoothing': 'add-0.5 over 256 byte values',
            'label': 'model-free byte unigram, training split only'}


def bits_per_byte(nll_nats, nbytes) -> float:
    """The single common measure: nats to bits, per held-out UTF-8 byte."""
    if nbytes <= 0:
        raise ValueError('bits per byte needs a positive byte count')
    return float(nll_nats) / (math.log(2) * float(nbytes))


@torch.no_grad()
def unit_nll_d1(model, ids: torch.Tensor, block_size: int) -> torch.Tensor:
    """Summed NLL per sequence under full-block masking from clean prefixes."""
    mask = scored_mask(ids, block_size)
    rows, columns = mask.nonzero(as_tuple=True)
    logits = model(ids, logits_mask=mask, clean_inputs=ids)
    nll = F.cross_entropy(logits.float(), ids[rows, columns], reduction='none')
    return torch.zeros(ids.shape[0], dtype=nll.dtype).index_add_(0, rows, nll)


@torch.no_grad()
def unit_nll_ar(model, ids: torch.Tensor, block_size: int) -> torch.Tensor:
    """Summed NLL per sequence at the same positions under a causal model."""
    keep = scored_mask(ids, block_size)
    rows, columns = keep.nonzero(as_tuple=True)
    logits = model(ids)                                   # logits[t] predicts token t+1
    chosen = logits[rows, columns - 1, :].float().log_softmax(-1)
    nll = -chosen.gather(-1, ids[rows, columns].unsqueeze(-1)).squeeze(-1)
    return torch.zeros(ids.shape[0], dtype=nll.dtype).index_add_(0, rows, nll)


def unit_metrics(arm, model, units, frozen, byte_table) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-unit NLL nats and scored byte counts; the scored set is arm-independent."""
    block = frozen['block_size']
    nll = unit_nll_d1(model, units, block) if arm == 'd1' else unit_nll_ar(model, units, block)
    keep = scored_mask(units, block)
    table = torch.from_numpy(byte_table)[units]
    nbytes = (table * keep).sum(dim=1)
    if int((nbytes > 0).sum()) != units.shape[0]:
        raise ValueError('a held-out unit has no scored bytes')
    return nll.double(), nbytes.double()


def evaluate(arm, model, units, frozen, byte_table, microbatch: int = 64) -> dict:
    nll_parts, nbytes_parts = [], []
    for start in range(0, units.shape[0], microbatch):
        nll, nbytes = unit_metrics(arm, model, units[start:start + microbatch], frozen, byte_table)
        nll_parts.append(nll)
        nbytes_parts.append(nbytes)
    nll, nbytes = torch.cat(nll_parts), torch.cat(nbytes_parts)
    keep = scored_mask(units, frozen['block_size'])
    return {'bench_units': int(units.shape[0]), 'scored_tokens': int(keep.sum()),
            'scored_bytes': float(nbytes.sum()), 'nll_nats': float(nll.sum()),
            'bits_per_byte': bits_per_byte(float(nll.sum()), float(nbytes.sum())),
            'unit_bits_per_byte': (nll / (math.log(2) * nbytes)).tolist(),
            'unit_nll_nats': nll.tolist(), 'unit_bytes': nbytes.tolist()}


def delta_on(ar_eval, d1_eval, index=None) -> float:
    """BPB(AR) - BPB(D1) on one set of held-out units: the reported quantity.

    With per-unit NLL and byte counts this is a ratio of sums, so on the full set
    it equals the difference of the arms' aggregate BPB exactly. Per-unit BPB
    deltas are byte-weighted differently and are only a fallback for older
    records, where the estimator is named in the output.
    """
    if 'unit_nll_nats' in ar_eval and 'unit_nll_nats' in d1_eval:
        ar_nll = np.asarray(ar_eval['unit_nll_nats'], dtype=np.float64)
        d1_nll = np.asarray(d1_eval['unit_nll_nats'], dtype=np.float64)
        nbytes = np.asarray(ar_eval['unit_bytes'], dtype=np.float64)
        if index is not None:
            ar_nll, d1_nll, nbytes = ar_nll[index], d1_nll[index], nbytes[index]
        return bits_per_byte(float(ar_nll.sum()), float(nbytes.sum())) - \
            bits_per_byte(float(d1_nll.sum()), float(nbytes.sum()))
    ar_unit = np.asarray(ar_eval['unit_bits_per_byte'], dtype=np.float64)
    d1_unit = np.asarray(d1_eval['unit_bits_per_byte'], dtype=np.float64)
    if index is not None:
        ar_unit, d1_unit = ar_unit[index], d1_unit[index]
    return float((ar_unit - d1_unit).mean())


def paired_bootstrap(ar_eval, d1_eval, iterations: int, seed: int) -> dict:
    """Resample held-out units and recompute the SAME delta, so the CI brackets it."""
    point = delta_on(ar_eval, d1_eval)
    rng = np.random.default_rng(seed)
    count = len(ar_eval['unit_bits_per_byte'])
    means = np.empty(iterations)
    for index in range(iterations):
        means[index] = delta_on(ar_eval, d1_eval, rng.integers(0, count, count))
    low, high = np.percentile(means, [2.5, 97.5])
    if not low <= point <= high:
        raise ValueError(f'bootstrap CI {low:.6f}..{high:.6f} does not bracket the '
                         f'reported delta {point:.6f}; refusing to report')
    estimator = ('ratio-of-sums on per-unit NLL and bytes (equals the difference of '
                 'aggregate BPB)' if 'unit_nll_nats' in ar_eval
                 else 'mean of per-unit BPB deltas (byte-weighting differs slightly from '
                      'the aggregate difference; older record)')
    return {'mean': point, 'ci95': [float(low), float(high)],
            'iterations': iterations, 'units': count, 'estimator': estimator}


# ---------------------------------------------------------------- accounting

def account_from_logs(verify_dir: Path) -> dict:
    """Reconcile scored/consumed ratios against this repo's own recorded runs."""
    rows = []
    dense = json.loads((verify_dir / 'd1-dense' / 'budget-scenarios.json').read_text())
    basis = dense['basis']
    rows.append({'source': 'd1-dense/budget-scenarios.json (dense all-block, micro 2, T4)',
                 'supervision': 'all-blocks',
                 'consumed': basis['consumed_tokens_per_second'],
                 'processed': basis['processed_tokens_per_second'],
                 'scored': basis['scored_tokens_per_second'],
                 'scored_per_consumed': basis['scored_tokens_per_second'] / basis['consumed_tokens_per_second'],
                 'scored_per_processed': basis['scored_tokens_per_second'] / basis['processed_tokens_per_second'],
                 'label': 'MEASURED (T4 infrastructure, not learning)'})
    p0 = json.loads((verify_dir / 'd1-t4-speed' / 'p0.json').read_text())
    for index, window in enumerate(p0['windows']):
        rows.append({'source': f'd1-t4-speed/p0.json window {index} (frontier, micro 8, T4)',
                     'supervision': 'frontier',
                     'consumed': window['tokens_seen'], 'processed': window['tokens_processed'],
                     'scored': window['tokens_scored'],
                     'scored_per_consumed': window['tokens_scored'] / window['tokens_seen'],
                     'scored_per_processed': window['tokens_scored'] / window['tokens_processed'],
                     'label': 'MEASURED (T4 infrastructure, not learning)'})
    return {'rows': rows,
            'verdict': ('Both figures are right for their own supervision mode. All-block scores '
                        '~0.496 of consumed and ~0.248 of processed; frontier scores ~0.0157 of '
                        'consumed and ~0.030 of processed. The ratio is a property of the objective, '
                        'not a project constant, so neither figure may stand in for the other in a '
                        'runtime budget.')}


def measure_accounting(bundle, frozen, vocab, steps=4) -> dict:
    """Local CPU check that the accounting code reproduces the recorded ratios."""
    batches, _ = materialize_batches(bundle, steps, frozen['batch_size'], 17, vocab,
                                     frozen['seq_len'])
    generator = torch.Generator().manual_seed(17)
    consumed = processed = scored = 0
    for targets in batches:
        inputs, loss_mask = all_blocks_diffusion_mask(
            targets, frozen['block_size'], min_ratio=frozen['mask_min'],
            max_ratio=frozen['mask_max'], generator=generator)
        consumed += int(targets.numel())
        processed += 2 * int(inputs.numel())
        scored += int(loss_mask.sum())
    return {'rows': [{'supervision': 'all-blocks', 'steps': steps, 'consumed': consumed,
                      'processed': processed, 'scored': scored,
                      'scored_per_consumed': scored / consumed,
                      'scored_per_processed': scored / processed,
                      'label': 'MEASURED (CPU fixture, accounting only)'}]}


# ---------------------------------------------------------------- driver

def resolve_frozen(bundle) -> tuple[dict, dict]:
    frozen = dict(FROZEN)
    meta = load_manifest(bundle, verify_hashes=True)
    frozen['vocab_size'] = bundle_vocab(bundle)
    frozen['seq_len'] = meta['seq_len']
    frozen['d1_backend'] = 'chunk'
    if frozen['seq_len'] % frozen['block_size']:
        raise ValueError('block_size must divide seq_len')
    return frozen, meta


def check_protocol(bundle, allow_unfrozen: bool) -> dict:
    """Refuse anything but the frozen fixture tokenizer and manifest."""
    tokenizer = filehash(Path(bundle) / 'tokenizer.json')
    manifest = filehash(Path(bundle) / 'manifest.json')
    checks = {'tokenizer_sha256': tokenizer, 'manifest_sha256': manifest,
              'frozen_tokenizer_sha256': FROZEN['tokenizer_sha256'],
              'frozen_manifest_sha256': FROZEN['fixture_manifest_sha256']}
    if not allow_unfrozen:
        if FROZEN['tokenizer_sha256'] is None or FROZEN['fixture_manifest_sha256'] is None:
            raise ValueError('protocol has no frozen fixture hash; refusing an unfrozen comparison')
        if tokenizer != FROZEN['tokenizer_sha256'] or manifest != FROZEN['fixture_manifest_sha256']:
            raise ValueError('bundle is not the frozen fixture tokenizer/manifest; '
                             'pass --allow-unfrozen-fixture only for an exploratory run')
    checks['status'] = 'exploratory' if allow_unfrozen else 'frozen'
    return checks


def run(bundle, out, *, allow_unfrozen=False, threads=1, seeds=None, steps=None,
        match='both', log=print) -> dict:
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)
    bundle = Path(bundle)
    frozen, meta = resolve_frozen(bundle)
    if steps:
        frozen['steps'] = steps
    seeds = tuple(seeds) if seeds else frozen['seed_list']
    protocol = check_protocol(bundle, allow_unfrozen)
    provenance = bundle_provenance(bundle, meta)
    vocab = frozen['vocab_size']

    from tokenizers import Tokenizer
    tokenizer = Tokenizer.from_file(str(bundle / 'tokenizer.json'))
    byte_table = token_bytes_from_tokenizer(tokenizer, vocab)

    d1_params = count_parameters(build_d1(frozen))
    ar_hidden, ar_params = match_ar_width(d1_params, frozen)
    gap = abs(ar_params - d1_params) / d1_params
    if gap > frozen['parameter_tolerance']:
        raise ValueError(f'AR arm cannot match parameters within tolerance: {gap:.4%}')

    batches, data_order = materialize_batches(bundle, frozen['steps'], frozen['batch_size'],
                                              17, vocab, frozen['seq_len'])
    units = held_out_units(bundle, frozen['batch_size'], vocab, frozen['seq_len'])
    byte_values = token_byte_values(tokenizer, vocab)
    floor = byte_unigram_floor(batches, units, frozen, byte_values)
    log(json.dumps({'stage': 'learning_floor', **floor}))
    consumed_per_run = sum(int(batch.numel()) for batch in batches)
    log(json.dumps({'stage': 'data', 'data_order_sha256': data_order,
                    'consumed_per_run': consumed_per_run,
                    'held_out_sequences': int(units.shape[0]),
                    'd1_params': d1_params, 'ar_params': ar_params, 'ar_hidden': ar_hidden}))

    def estimated_flops(params: int, processed_tokens: int) -> float:
        return 6.0 * params * processed_tokens   # ESTIMATE: leading term only

    ar_flops_multiplier = (2 * frozen['seq_len']) / (frozen['seq_len'] - 1)

    results = []
    for seed in seeds:
        torch.manual_seed(seed)
        random.seed(seed)
        model = build_d1(frozen)
        generator = torch.Generator().manual_seed(seed + 1000)
        record = train_d1(model, batches, frozen, generator)
        evaluation = evaluate('d1', model, units, frozen, byte_table)
        results.append({'arm': 'd1', 'seed': seed, 'params': d1_params, 'match': 'consumed',
                        'data_order_sha256': data_order, **record, 'eval': evaluation,
                        'estimated_train_flops': estimated_flops(d1_params, record['processed'])})
        log(json.dumps({'stage': 'run', 'arm': 'd1', 'seed': seed,
                        'bits_per_byte': evaluation['bits_per_byte'],
                        'wall_seconds': record['wall_seconds']}))

        torch.manual_seed(seed)
        random.seed(seed)
        ar_model = build_ar(frozen, ar_hidden)
        record = train_ar(ar_model, batches, frozen)
        evaluation = evaluate('ar', ar_model, units, frozen, byte_table)
        results.append({'arm': 'ar', 'seed': seed, 'params': ar_params, 'match': 'consumed',
                        'data_order_sha256': data_order, **record, 'eval': evaluation,
                        'estimated_train_flops': estimated_flops(ar_params, record['processed'])})
        log(json.dumps({'stage': 'run', 'arm': 'ar', 'seed': seed,
                        'bits_per_byte': evaluation['bits_per_byte'],
                        'wall_seconds': record['wall_seconds']}))

    if match in ('flops', 'both'):
        ar_steps = round(frozen['steps'] * ar_flops_multiplier)
        flops_batches, flops_order = materialize_batches(bundle, ar_steps, frozen['batch_size'],
                                                         17, vocab, frozen['seq_len'])
        for seed in seeds:
            torch.manual_seed(seed)
            random.seed(seed)
            ar_model = build_ar(frozen, ar_hidden)
            record = train_ar(ar_model, flops_batches, frozen)
            evaluation = evaluate('ar', ar_model, units, frozen, byte_table)
            results.append({'arm': 'ar', 'seed': seed, 'params': ar_params,
                            'match': 'estimated-flops', 'data_order_sha256': flops_order,
                            **record, 'eval': evaluation,
                            'estimated_train_flops': estimated_flops(ar_params, record['processed'])})

    document = {
        'schema': SCHEMA, 'label': 'CPU-scale screen; not a learning result at scale',
        'protocol': {'version': frozen['protocol_version'],
                     'doc': 'docs/LEARNING_COMPARISON.md', 'checks': protocol,
                     'decision_rule': DECISION},
        'frozen': {key: (list(value) if isinstance(value, tuple) else value)
                   for key, value in frozen.items()},
        'bundle': {'path': str(bundle), 'provenance': provenance},
        'data_order_sha256': data_order,
        'ar_config': {'d_model': frozen['d1']['d_model'], 'n_layers': frozen['d1']['n_layers'],
                      'n_heads': frozen['ar']['n_heads'], 'ffn_hidden': ar_hidden,
                      'params': ar_params, 'parameter_gap': gap},
        'hardware': {'device': 'cpu', 'threads': threads,
                     'cuda_available': torch.cuda.is_available()},
        'learning_floor': floor, 'runs': results, 'summary': summarize(results, seeds, floor),
        'accounting': {'logs': account_from_logs(Path('.verify')),
                       'fixture': measure_accounting(bundle, frozen, vocab)},
        'unmeasured': ['CUDA/T4 execution', 'GPU throughput', 'model quality at scale',
                       'any behavior beyond held-out bits per byte'],
    }
    Path(out).write_text(json.dumps(document, indent=2) + '\n', encoding='utf-8')
    return document


def summarize(results, seeds, floor) -> dict:
    """The only place a verdict is formed. Every row names the budget actually run."""
    margin = FROZEN['decision_margin_bpb']
    floor_margin = FROZEN['learning_floor_margin_bpb']
    floor_bpb = floor['bits_per_byte']
    clears_floor = {arm: next(r for r in results
                              if r['arm'] == arm and r['match'] == 'consumed')['eval']['bits_per_byte']
                    <= floor_bpb - floor_margin for arm in ('d1', 'ar')}
    per_seed = {}
    for seed in seeds:
        d1 = next(r for r in results if r['arm'] == 'd1' and r['seed'] == seed)
        ar = next(r for r in results if r['arm'] == 'ar' and r['seed'] == seed
                  and r['match'] == 'consumed')
        boot = paired_bootstrap(ar['eval'], d1['eval'], FROZEN['bootstrap_iterations'],
                                FROZEN['bootstrap_seed'] + seed)
        per_seed[str(seed)] = {
            'd1_bits_per_byte': d1['eval']['bits_per_byte'],
            'ar_bits_per_byte': ar['eval']['bits_per_byte'],
            'paired_delta_bpb': boot['mean'],
            'delta_bootstrap': boot,
            'd1_wall_seconds': d1['wall_seconds'], 'ar_wall_seconds': ar['wall_seconds'],
            'consumed_equal': d1['consumed'] == ar['consumed'],
            'scored_tokens_d1': d1['eval']['scored_tokens'],
            'scored_tokens_ar': ar['eval']['scored_tokens'],
            'scored_bytes_d1': d1['eval']['scored_bytes'],
            'scored_bytes_ar': ar['eval']['scored_bytes'],
        }
    deltas = np.asarray([row['paired_delta_bpb'] for row in per_seed.values()])
    mean = float(deltas.mean())
    reference = next(r for r in results if r['match'] == 'consumed')
    scope = (f"synthetic smoke_only fixture, {reference['params'] / 1e6:.2f}M parameters, "
             f"{reference['optimizer_steps']} steps, {len(per_seed)} seeds")
    positives = bool((deltas > 0).all())
    negatives = bool((deltas < 0).all())
    ci_excludes_zero = all(row['delta_bootstrap']['ci95'][0] > 0
                           or row['delta_bootstrap']['ci95'][1] < 0
                           for row in per_seed.values())
    if not all(clears_floor.values()):
        decision = 'unmeasured'
    elif mean >= margin and positives and ci_excludes_zero:
        decision = 'screen-favours-D1'
    elif mean <= -margin and negatives and ci_excludes_zero:
        decision = 'screen-rejects-D1'
    else:
        decision = 'inconclusive'
    return {'per_seed': per_seed,
            'mean_paired_delta_bpb': mean,
            'seed_sd_bpb': float(deltas.std(ddof=1)) if len(deltas) > 1 else None,
            'min_delta_bpb': float(deltas.min()), 'max_delta_bpb': float(deltas.max()),
            'delta_definition': 'AR bits/byte - D1 bits/byte; positive favours D1',
            'decision': decision,
            'learning_floor': {'bits_per_byte': floor_bpb,
                               'margin_bpb': floor_margin,
                               'clears_floor': clears_floor,
                               'meaning': 'an arm inside the margin shows no learning at this '
                                          'budget: the verdict is unmeasured, not inconclusive'},
            'scope': scope,
            'certification': 'none: a CPU screen can reject an arm and cannot certify one',
            'd1_win_is_not_sample_efficiency': ('at matched consumed tokens all-block D1 processes '
                                                '~2x tokens per step, so a D1 win is confounded '
                                                'with about twice the compute; screen-rejects-D1 '
                                                'is the stronger result'),
            'accounting_rule': ('consumed = tokens drawn from the loader; processed = tokens passed '
                                'through the model; scored = masked targets in the loss')}


def backfill_unit_metrics(document) -> bool:
    """Derive per-unit bytes and NLL for a record that stored only per-unit BPB.

    Bytes per held-out unit are a deterministic function of the pinned bundle and
    the stored evaluation; no model is involved, so this reconstructs the exact
    byte weights rather than approximating them. Each unit's NLL follows from its
    stored bits/byte. The reconstruction is checked against the record's own
    aggregate before it is kept.
    """
    runs = [run for run in document['runs'] if run['match'] == 'consumed']
    if all('unit_bytes' in run['eval'] for run in runs):
        return False
    bundle = Path(document['bundle']['path'])
    frozen, _ = resolve_frozen(bundle)
    from tokenizers import Tokenizer
    tokenizer = Tokenizer.from_file(str(bundle / 'tokenizer.json'))
    table = token_bytes_from_tokenizer(tokenizer, frozen['vocab_size'])
    units = held_out_units(bundle, frozen['batch_size'], frozen['vocab_size'], frozen['seq_len'])
    keep = scored_mask(units, frozen['block_size'])
    nbytes = (torch.from_numpy(table)[units] * keep).sum(dim=1).double()
    for run in runs:
        evaluation = run['eval']
        unit_bpb = np.asarray(evaluation['unit_bits_per_byte'], dtype=np.float64)
        if len(unit_bpb) != len(nbytes):
            raise ValueError('stored per-unit BPB does not line up with the pinned held-out set')
        unit_nll = unit_bpb * math.log(2) * nbytes.numpy()
        rebuilt = bits_per_byte(float(unit_nll.sum()), float(nbytes.sum()))
        if abs(rebuilt - evaluation['bits_per_byte']) > 1e-9:
            raise ValueError(f'reconstructed aggregate {rebuilt} disagrees with the record '
                             f'{evaluation["bits_per_byte"]}')
        evaluation['unit_bytes'] = nbytes.tolist()
        evaluation['unit_nll_nats'] = unit_nll.tolist()
        evaluation['unit_metrics'] = 'reconstructed from stored per-unit BPB and the pinned bundle'
    return True


def rescore(path, out=None, note=None) -> dict:
    """Recompute a record's verdict from its stored per-arm evaluations.

    Trains nothing and reads no corpus: the arms' held-out evaluations are in the
    record, so a mistake in the summary can be corrected without rerunning the
    screen, and the correction stays attached to the record it changes.
    """
    path = Path(path)
    document = json.loads(path.read_text())
    backfilled = backfill_unit_metrics(document)
    seeds = [run['seed'] for run in document['runs']
             if run['arm'] == 'd1' and run['match'] == 'consumed']
    previous = document.get('summary', {}).get('decision')
    summary = summarize(document['runs'], seeds, document['learning_floor'])
    document['summary'] = summary
    if note:
        document.setdefault('corrections', []).append({'decision_before': previous,
                                                       'decision_after': summary['decision'],
                                                       'note': note, 'training_rerun': False,
                                                       'unit_metrics_backfilled': backfilled})
    Path(out or path).write_text(json.dumps(document, indent=2) + '\n', encoding='utf-8')
    return document


# ---------------------------------------------------------------- CLI

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    run_p = sub.add_parser('run', help='train both arms and write the comparison record')
    run_p.add_argument('--bundle', required=True)
    run_p.add_argument('--out', required=True)
    run_p.add_argument('--allow-unfrozen-fixture', action='store_true')
    run_p.add_argument('--threads', type=int, default=1)
    run_p.add_argument('--seeds', type=int, nargs='+')
    run_p.add_argument('--steps', type=int)
    run_p.add_argument('--match', choices=['consumed', 'flops', 'both'], default='both')
    acc_p = sub.add_parser('accounting', help='reconcile scored-token ratios from repo logs')
    acc_p.add_argument('--bundle', required=True)
    acc_p.add_argument('--verify-dir', default='.verify')
    res_p = sub.add_parser('rescore', help='recompute a record verdict without training')
    res_p.add_argument('--record', required=True)
    res_p.add_argument('--out')
    res_p.add_argument('--note')
    cmp_p = sub.add_parser('compare', help='verify two records are comparable before differencing')
    cmp_p.add_argument('--a', required=True)
    cmp_p.add_argument('--b', required=True)
    args = parser.parse_args(argv)
    if args.command == 'run':
        document = run(args.bundle, args.out, allow_unfrozen=args.allow_unfrozen_fixture,
                       threads=args.threads, seeds=args.seeds, steps=args.steps, match=args.match)
        print(json.dumps({'decision': document['summary']['decision'],
                          'mean_paired_delta_bpb': document['summary']['mean_paired_delta_bpb'],
                          'out': args.out}, indent=2))
    elif args.command == 'accounting':
        frozen, _ = resolve_frozen(args.bundle)
        print(json.dumps({'logs': account_from_logs(Path(args.verify_dir)),
                          'fixture': measure_accounting(args.bundle, frozen,
                                                        frozen['vocab_size'])}, indent=2))
    elif args.command == 'rescore':
        document = rescore(args.record, args.out, args.note)
        print(json.dumps({'decision': document['summary']['decision'],
                          'mean_paired_delta_bpb': document['summary']['mean_paired_delta_bpb'],
                          'scope': document['summary']['scope']}, indent=2))
    else:
        a = json.loads(Path(args.a).read_text())
        b = json.loads(Path(args.b).read_text())
        for name, left, right in (('tokenizer', a['protocol']['checks']['tokenizer_sha256'],
                                   b['protocol']['checks']['tokenizer_sha256']),
                                  ('data_order', a['data_order_sha256'], b['data_order_sha256'])):
            if left != right:
                raise SystemExit(f'refusing comparison: {name} differs ({left} vs {right})')
        print(json.dumps({'comparable': True,
                          'tokenizer': a['protocol']['checks']['tokenizer_sha256'],
                          'data_order': a['data_order_sha256']}, indent=2))
    return 0


if __name__ == '__main__':
    sys.exit(main())
