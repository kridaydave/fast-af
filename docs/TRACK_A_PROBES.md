# Track A probes: attention KV eviction and cached-mask skip

Recorded 2026-12-04. Two Track A ideas from
[the approved shortlist](approved-shortlist.md) — #3 attention KV eviction parity
and #1 cached-mask skip — chosen because the shortlist puts them at no training
and no GPU. Both bars were fixed in code before either probe ran
(`scripts/probe_kv_eviction.py`, `scripts/probe_cached_mask_skip.py`) and neither
was moved afterwards.

Nothing here is a CUDA, T4, throughput or model-quality result. Both probes run a
random-weight reduced-width D1 hybrid on CPU FP32, so they measure properties of
the model and decode code, not of a trained model.

| # | Probe | Frozen FAIL bar | Verdict | Status |
|---|---|---|---|---|
| 3 | Attention KV eviction, 128-token window + 4 sinks | top-1 parity < 90% on random weights | **PASS** | MEASURED on CPU |
| 1 | Cached-mask skip, bit-identical variant, 8,192 tokens | any token mismatch, or < 15% fewer forwards | — | **UNMEASURED** |

## Probe #3: attention KV eviction (MEASURED, PASS)

Eviction keeps the first 4 attention positions (sinks) and the last 128 per
attention layer, and drops everything between. GDN's recurrent and convolution
state is passed through untouched, because the hypothesis is that GDN carries
long-range state and the attention layers only need local context. The evicted
cache still counts every consumed position: eviction drops stored state, not the
position accounting.

| Quantity | Value | Label |
|---|---|---|
| Config | reduced-width D1 hybrid, 8 layers, 4 attention layers, d_model 320, 1 KV head, 5 query heads, head_dim 64, block 32, vocab 32,000, context 1,280, batch 1, CPU FP32, seed 0 | MEASURED |
| Weights | random initialization; no checkpoint exists | MEASURED (as a scope fact) |
| Top-1 parity, teacher-forced over 1,024 positions | **1.000** (1,024/1,024) | MEASURED |
| KL(full ‖ evicted), nats per position | 0.00119 | MEASURED |
| Attention KV cache, FP32 probe model | 1,048,576 → 135,168 B (87.1% less) | MEASURED |
| Attention KV cache, full 109.1M D1 at fp16, 1,024 context | 2.00 MiB → 0.258 MiB | DERIVED (arithmetic only, nothing ran at that width) |
| No-eviction control (window = context) | bit-identical logits, parity 1.000 | MEASURED |
| Self-feeding block-greedy agreement, 256 tokens | **0.827** | MEASURED diagnostic |

The frozen bar is top-1 parity, and parity is 1.000, so the verdict is PASS: on
random weights, dropping all attention history outside 4 sinks plus 128 tokens
does not change any argmax when the true prefix is fed back.

The greedy diagnostic is the caveat and it disagrees. When tokens are fed back
instead of teacher-forced, agreement falls to 82.7% over 256 tokens: once a
single diff-token differs, everything downstream diverges, so the design's own
"< 95% greedy agreement" bar would fail. This is recorded, not used to move the
frozen bar. The honest reading is that a window-plus-sinks attention cache is
worth following up on a trained checkpoint with a proper generation protocol,
and that teacher-forced parity overstates it.

Random weights make both halves weaker than they look: an untrained model has no
long-range behaviour to lose, so this probe cannot show that the hypothesis
("GDN carries long-range state") holds for a trained model. That is the real
question and it needs the D1 checkpoint that does not exist yet.

## Probe #1: cached-mask skip (UNMEASURED)

The exact variant skips the remaining denoise rounds of a block when the model's
predicted tokens at every still-pending position are bit-identical to the
previous round's predictions, and commits those cached predictions. The reference
decoder is `D1LM.generate`'s fixed-length greedy confidence decode, reproduced in
`scripts/probe_cached_mask_skip.py` so a test can pin it against the model and a
stub can drive the skip rule.

The 8 prompts × 1,024 tokens run was started on this device and **killed** on the
Captain's instruction to stop CPU work on the person's machine; no cached-mask
numbers exist and none are written here. `results_track_a.yaml` therefore carries
probe #3 only, and the collector refuses to emit a row for a probe with no JSON.

To run it (one process, one torch thread):

```bash
OMP_NUM_THREADS=1 .venv/bin/python -m scripts.probe_cached_mask_skip \
  --out .verify/track-a/cached-mask-skip.json
.venv/bin/python -m scripts.collect_track_a_results
```

What is already pinned by tests, without the run: the reference decoder equals
`D1LM.generate` bit-for-bit on a tiny model, the skip rule never changes tokens
when it does not fire, it fires and cuts at least 15% of forwards when it does,
and the verdict needs both zero mismatches and the forward cut.

## Environment

The device had Python 3.14.8, uv, and no torch. Setup, recorded verbatim:

```bash
uv venv --python 3.14 .venv
uv pip install --python .venv/bin/python --index-url https://download.pytorch.org/whl/cpu torch
uv pip install --python .venv/bin/python numpy pytest pyyaml
```

That installed torch 2.15.0+cpu; `torch.cuda.is_available()` is False, so the
probes ran CPU only. The probes record the torch version, thread count, device and
source hashes in their JSON so a rerun on another stack is comparable.

## Reproducing

```bash
OMP_NUM_THREADS=1 .venv/bin/python -m scripts.probe_kv_eviction \
  --out .verify/track-a/kv-eviction.json
.venv/bin/python -m pytest tests/test_probe_kv_eviction.py tests/test_probe_cached_mask_skip.py -q
```

Probe #3 took 115.01 s wall on 2 torch threads. Raw JSON, including the frozen
source hashes, is under [`.verify/track-a/`](../.verify/track-a/).

## What CPU parity cannot show

- Nothing about CUDA or a T4. Eviction changes memory traffic and kernel shapes;
  a parity result on CPU FP32 says nothing about a T4 run's numerics or speed.
- Nothing about throughput. No token-per-second number here is a performance
  claim, and the probe measures no TPS.
- Nothing about trained-model quality. Random weights have no long-range
  structure to forget, so a PASS is necessary, not sufficient.
- Nothing about the frozen benchmark decode policy. Both probes use the
  development decoder, which is not the evaluation protocol.
