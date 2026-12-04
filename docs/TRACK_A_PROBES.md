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

Measured at `8ffdfa8`; this record is rebased onto `84081bc` (P1 controls and the
feasibility suite merged), which changes no probe source and no number here.

| # | Probe | Frozen FAIL bar | Verdict | Status |
|---|---|---|---|---|
| 3 | Attention KV eviction, 128-token window + 4 sinks | top-1 parity < 90% on random weights | **PASS** | MEASURED on CPU |
| 1 | Cached-mask skip, bit-identical variant, 8,192 tokens | any token mismatch, or < 15% fewer forwards | **FAIL** | MEASURED on CPU |

Probe #1 fails on the losslessness half, not the saving half: it cut 34.4% of
forward passes and still changed 4,174 of 8,192 tokens.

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

## Probe #1: cached-mask skip (MEASURED, FAIL)

The exact variant skips the remaining denoise rounds of a block when the model's
predicted tokens at every still-pending position are bit-identical to the
previous round's predictions, and commits those cached predictions. The reference
decoder is `D1LM.generate`'s fixed-length greedy confidence decode, reproduced in
`scripts/probe_cached_mask_skip.py`; a test pins it bit-exact against the model.

| Quantity | Value | Label |
|---|---|---|
| Config | 8 layers, 4 attention layers, d_model 160, 5 query heads, 1 KV head, head_dim 32, ffn 432, block 32, vocab 32,000, context 1,152, batch 1, 8 prompts × 128 prompt tokens + 1,024 generated tokens, steps 8, CPU FP32, one torch thread, seed 0 | MEASURED |
| Weights | random initialization; no checkpoint exists | MEASURED (as a scope fact) |
| Tokens compared | 8,192 | MEASURED |
| **Token mismatches** | **4,174** (51.0%) | MEASURED |
| Forward passes, reference → variant | 2,336 → 1,532 (**34.4% fewer**) | MEASURED |
| Skip events / rounds skipped | 222 / 804 | MEASURED |
| Median latency per 1,024-token prompt, reference → variant | 32,366.7 ms → 20,242.2 ms (37.5% less) | MEASURED on CPU, one thread |
| Wall time / resident set | 517.92 s / 68–304 MB across two samples | MEASURED |
| Verdict | **FAIL** — the frozen bar allows zero mismatches | MEASURED |

The rule fires and it is cheap: a third of the forward passes disappear and the
wall clock drops by more than a third. It is also not lossless. Repeated
predictions across two rounds are not evidence of convergence: the reference
decoder's later rounds see more committed context and revise the still-pending
positions, so committing early changes about half the tokens. The design called
this the "exact" variant on the assumption that bit-identical predictions mean a
fixed point; over 8,192 tokens they do not.

That is a finished result, not a probe to tune: the bar stays at zero mismatches
and the variant is not shippable as a free speedup. A 51.0% mismatch rate is far
too large to be a boundary effect, and it is measured on random weights, so the
number belongs to this instrument — it needs re-measuring on a trained
checkpoint before anyone claims what it is there.

## Environment

The device had Python 3.14.8, uv 0.13.12, and no torch. Setup, recorded verbatim
and in order, with the versions it left behind:

```bash
uv venv --python 3.14 .venv                                        # CPython 3.14.8
uv pip install --python .venv/bin/python --index-url https://download.pytorch.org/whl/cpu torch
                                                                  # torch 2.15.0+cpu
uv pip install --python .venv/bin/python pytest pyyaml            # pytest 9.2.0, pyyaml 6.0.4
uv pip install --python .venv/bin/python numpy                    # numpy 2.5.5, then pinned back by the next line
uv pip install --python .venv/bin/python -r requirements-data.txt  # numpy 2.5.4, tokenizers 0.23.3, datasets 5.1.0,
                                                                  # huggingface-hub 2.2.0, pyarrow 26.0.0
uv pip install --python .venv/bin/python -r requirements-test.txt   # safetensors==0.8.0; see below
```

`torch.cuda.is_available()` is False, so the probes ran CPU only. The probes
record the torch version, thread count, device and source hashes in their JSON so
a rerun on another stack is comparable.

Two environment facts that decide whether a count is comparable at all, both of
which produced failures in this venv that had nothing to do with the code:

- **`tokenizers` and `safetensors` missing.** Without `tokenizers`,
  `tests/test_train_diffusion.py` alone reports 39 failures, all
  `ModuleNotFoundError: No module named 'tokenizers'`. Without `safetensors`, two
  test modules fail at import and the session reports 9. Neither is a grad-mode
  failure, and neither count belongs beside a suite result.
- **`safetensors==0.8.0` is pinned in `requirements-test.txt`.** No other
  requirements file lists it; the smoldlm test modules import it, so it is a
  test-side dependency and it lives with the test-side dependencies, with the
  reason at the top of that file and a version the green used. A suite result that
  depends on an undocumented install is not a result anyone can reproduce.
  `docs/T4_QUALIFICATION.md` installs the same file, so the two reproduce blocks
  cannot drift apart.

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
