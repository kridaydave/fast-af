# Minimal diffusion training loop

`scripts/train_diffusion.py` is a CPU/CUDA training pipeline for an existing
`training-mixture/v1` bundle. It is deliberately separate from `bench/`, the
decode/cache experiments, and evaluation: the only metric it computes is masked
cross-entropy on the bundle's own validation split.

As of 2026-11-14, `--profile d1` implements the forward-GDN/GQA hybrid and
blockwise objective. The default remains the original small smoke transformer.
See [D1 architecture and usage](D1_ARCHITECTURE.md) for the exact model, cache
contract, accelerated dependency, validation commands and pending GPU gates.
The notes below about the earlier integration describe the smoke pipeline;
D1 changes are specified in that document. Current checkpoints use format 4,
and validation logs use `val_masked_ce` rather than `val_loss`.

## Usage

```bash
# CPU-only bootstrap on a device with no GPU and no torch installed
uv venv --python 3.13 .venv
uv pip install --python .venv/bin/python -r requirements-data.txt
uv pip install --python .venv/bin/python --index-url https://download.pytorch.org/whl/cpu torch
uv pip install --python .venv/bin/python pytest safetensors   # safetensors: the SmolLM2 harness
.venv/bin/python -m pytest -q                                 # the whole suite

# Tiny synthetic fixture used by the tests (no network, a few seconds)
python -m pytest tests/test_train_diffusion.py -q

# Real bundle, small CPU run; writes checkpoints and config.json under --out
python scripts/train_diffusion.py \
  --bundle /home/kriday/Code/AI/fast-af-boi/artifacts/training-v1/final \
  --out /tmp/train-run --steps 100 --warmup 10 \
  --batch-size 8 --checkpoint-every 50 --eval-every 50

# GPU usage example; current implementation has no verified GPU run
python scripts/train_diffusion.py --bundle ... --out /tmp/train-run \
  --device cuda --steps 100 --warmup 10 --batch-size 8 \
  --checkpoint-every 50 --eval-every 50

# CUDA fp16 autocast with fp32 master weights
python scripts/train_diffusion.py --bundle ... --out /tmp/train-run \
  --device cuda --amp --grad-accum 8 --batch-size 8

# P1 guard: exits 2 and names every prerequisite still missing
python scripts/train_diffusion.py --bundle ... --out /tmp/train-run --p1

# P1 with the operational controls configured; a CPU host still refuses
python scripts/train_diffusion.py --bundle ... --out /tmp/train-run --p1 \
  --profile d1 --device cuda --amp --eval-full --verify-hashes \
  --batch-size 8 --grad-accum 8 \
  --retention-keep-last 3 --retention-keep-best 1 --retention-keep-every 1525 \
  --export-dir /kaggle/working/ckpt --quota-snapshot quota.json \
  --quota-ledger ledger.json --session-chunk-hours 2.5 \
  --max-session-minutes 135

# A Colab usage line without a GPU: its own provider, unit and window, charged
# into its own ledger and never against the Kaggle allowance
cat > quota-colab.json <<'JSON'
{"schema": "provider-quota/v1", "provider": "colab",
 "unit": "Colab session wall-clock hours", "allowed_hours": 4.0, "used_hours": 0.5,
 "next_reset_utc": "2026-12-05T00:00:00+00:00"}
JSON
python scripts/train_diffusion.py --bundle ... --out /tmp/colab-run \
  --quota-snapshot quota-colab.json --quota-ledger colab-ledger.json \
  --session-chunk-hours 3.5 --max-session-minutes 200 --session-cap-minutes 240

# A session budget that stops at a checkpoint boundary: exit code 3, then resume
python scripts/train_diffusion.py --bundle ... --out /tmp/train-run \
  --device cuda --amp --grad-accum 8 --batch-size 8 --steps 1525 \
  --checkpoint-every 250 --eval-every 250 --eval-full --verify-hashes \
  --max-session-minutes 135 --resume /tmp/train-run/checkpoint-000250.pt

# Resume from an exact checkpoint; the config hash must match
python scripts/train_diffusion.py --bundle ... --out /tmp/train-run \
  --device cuda --resume /tmp/train-run/checkpoint-000050.pt
```

The bundle is never modified. Shards are opened read-only with `np.memmap`.

## What it does

- **Manifest validation.** Checks the `training-mixture/v1` schema, canonical
  manifest fingerprint, `<u2` dtype, shard existence and exact byte size,
  positive whole-sequence dimensions, sequence and split totals, fixed special
  IDs, and optionally SHA-256 shard hashes (`--verify-hashes`). The tokenizer
  manifest is fingerprint-checked and supplies the vocabulary size.
- **Shard loading.** `ShardLoader` concatenates nothing: it iterates rows of one
  packed shard at a time, yielding contiguous `[batch, seq_len]` int64 batches.
  Each epoch uses a shard permutation derived only from `(seed, epoch)`. The
  resumable cursor is `(epoch, position, sequence)`; the last batch of a shard
  may be partial. Target IDs are checked to be in `[1, vocab)` and free of
  MASK/PAD/UNK/BOS.
- **Dynamic masking.** `diffusion_mask` draws a per-sequence rate uniformly
  from `[mask_min, mask_max]` (default `0.10–0.90`), then replaces each token
  independently with that probability. EOS and reserved control ids are never
  masked. A row with at least one eligible token is guaranteed one masked token
  so the loss is defined; stored targets are never modified. Masking is driven
  by the global torch RNG, whose state is checkpointed.
- **Objective.** Mean cross-entropy over masked positions only, token-weighted
  across the global batch. A row may be heavily masked; an empty batch-wide
  mask is rejected.
- **Model.** A small bidirectional pre-norm transformer with tied token
  embeddings and learned absolute positions, plus a final LayerNorm and
  vocabulary projection. This is a pipeline smoke model, not the spec's GDN
  hybrid or a block-diffusion decoder. `profile=d1` is rejected explicitly.
- **Schedule and optimizer.** Linear warmup, then cosine decay to 10% of peak
  LR. AdamW with recipe-style groups: weight decay on matrices only, not norms,
  biases, embeddings, or positions. Optional CUDA AMP and gradient accumulation.
- **Checkpoints.** Atomic checkpoint writes (sibling `.tmp`, fsync, rename)
  contain model, optimizer, scheduler, AMP scaler, loader cursor,
  attempted step, tokens consumed, config hash, corpus/tokenizer provenance (manifest,
  tokenizer, and shard hashes), library versions, git commit, GPU, and
  Python/NumPy/PyTorch/CUDA RNG states. A SHA-256 sidecar verifies the file.
  `checkpoint-last.txt` names the newest
  checkpoint. Resuming rejects a different config hash, corpus provenance, or
  cursor/token/step inconsistency, including partial batches and completed epochs.
  Format 4 rejects earlier checkpoints because the architecture, counters
  and metric contract changed. A failed integrity or progress check always rejects resume.

## Assumptions

- A bundle is a directory with `manifest.json`, `tokenizer_manifest.json`, and
  `.bin` shards as produced by `scripts/build_training_mix.py`.
- `MASK=0`, `PAD=2`, `UNK=3`, `BOS=4` are control IDs; `EOS=1` is a legal
  target. Stored shards contain no control IDs other than EOS.
- A per-sequence rate with per-token Bernoulli corruption is an adequate
  dynamic-diffusion objective for pipeline validation. The spec's 32-token
  blocks, 8-16 denoising rounds, and few-round consistency training are not
  implemented here.
- CPU execution with one torch thread is the reproducible default. Determinism
  covers the same machine, library versions, and config. GPU bitwise
  reproducibility is not guaranteed, and this integration ran no GPU checks.
- Validation is a fixed batch count (default 8) from the validation split with
  a separate generator, or the whole split with `--eval-full`; the loss is
  token-weighted.

## Recipe alignment (draft `TRAINING_RECIPE_T4_PILOT.md`, 2026-11-13)

Implemented against the draft:

- Classical masking is now per-token Bernoulli with one rate per sequence drawn
  from `U(0.10, 0.90)`; EOS and reserved ids are excluded. The old
  exact-count scheduler is gone; the first eligible token is still forced when
  Bernoulli draws select none, a documented short-row bias.
  `mask_mode=classical` is recorded in the run config. D1 uses the separate blockwise objective described in
  `D1_ARCHITECTURE.md`.
- Gradient accumulation (`--grad-accum`) and CUDA AMP (`--amp`) are wired into
  the training loop. AMP uses fp16 autocast with fp32 master weights and a
  `GradScaler`; its state is checkpointed.
- Optimizer groups follow the recipe: AdamW `betas=(0.9, 0.95)`, `eps=1e-8`,
  weight decay only on matrices.
- Validation can consume the whole split (`--eval-full`) and is token-weighted.
- Checkpoints bind manifest, tokenizer manifest, tokenizer model, and shard
  hashes; they carry library versions, git commit, GPU, step/tokens, and RNG
  states. Saves are fsynced and have SHA-256 sidecars; resume validates
  the corpus hashes, loader cursor, and exact token/step consistency. Library
  versions and git commit are recorded, not compatibility-checked on resume.
- `--p1` is a hard guard. It refuses to run without `profile=d1`, `device=cuda`,
  `amp=true`, `eval_full=true`, `verify_hashes=true`, a 64-sequence global batch,
  and the four operational controls below configured. `profile=d1` now
  constructs the real hybrid. `p1_missing(cfg)` returns the exact list a refusal
  prints, so the guard names what it lacks instead of one blanket sentence. P1
  stays blocked pending the frozen evaluation protocol, actual GPU checks and a
  measured P0 probe.

Remaining gaps, explicitly not claimed as D1-ready:

- The default model remains the ~2.2M-param smoke transformer. D1 is an
  implemented, separate 109M profile; its GPU validation remains pending.
- No GPU run was verified in this integration. CUDA AMP, accumulation, and
  masking still need an actual GPU run. No P1 throughput, loss, or convergence
  claim is made.
- D1 now implements blockwise masking and a development decoder. Denoiser-round
  training unrolling, production checkpoint retention, full-corpus training,
  gPPL/MBPP and frozen decode-policy integration are still absent.
- The draft recipe may still change; this code follows the 2026-11-13 draft.

## Validation

Current integration evidence is in `TRAINING_INTEGRATION_REVIEW.md`. Checks use
`/usr/bin/python -m pytest`, including real-bundle hash verification and a CPU
forward. Regression coverage includes exact resume with partial shard batches,
accumulation across epochs, invalid dimensions and metadata, corrupted cursors,
non-finite loss and gradient rejection, LR endpoints, and overflow recovery using
the real CPU GradScaler. CPU GradScaler coverage is not CUDA AMP validation.

A separate CPU process check on the real bundle trained six updates of four
sequences each, with accumulation two. A second process was SIGKILLed after
step four and restarted from checkpoint three. Final loss records, model,
optimizer, scheduler, scaler, loader, and torch RNG matched the uninterrupted
run exactly at step six and 24,576 consumed tokens. Only one validation batch
was scored per evaluation in this check.

The source branch reported a pre-alignment Colab T4 smoke, but the branch has
no raw training logs or checkpoints to verify it. That report is historical,
unverified here, and is not evidence for the current implementation or D1.

The source branch attributed its earlier full-suite failure to an AppImage
Python launcher; that original process is unavailable to rerun here.
Here the bare `pytest` launcher points to a deleted Synara AppImage and exits
127. `/usr/bin/python -m pytest` runs the standard-library CLI regression
successfully, including its `sys.executable -S` subprocess. The global launcher
was left unchanged; no test was skipped or weakened to accommodate it.

## Update and overflow accounting

`step` counts attempted global batches and `tokens_seen` counts consumed tokens,
including batches skipped by AMP after overflow. `optimizer_steps` in each log
record counts successful updates. Overflow backs off the scaler and leaves the
model, optimizer, and LR schedule unchanged; the record contains
`optimizer_step_skipped=true` and `grad_norm=null`. FP32 non-finite gradients and
non-finite losses fail before an optimizer update. This follows the
[AMP accumulation and clipping order](https://docs.pytorch.org/docs/2.15/notes/amp_examples.html).

The logged LR is the value used for that update. Without skipped updates, runs
of at least two steps reach 10% of peak on the final update. A one-step run uses
peak LR. Shard tails may produce partial global batches: `batch_size * grad_accum` is a maximum, so budget using actual
token counts. The production bundle supports full micro-batches of 4 or 8;
its 5,480-row tail produces a partial batch at micro-batch 16.

## Operational controls (P1 prerequisites)

`scripts/run_controls.py` implements the three operational prerequisites the
guard names; `scripts/train_diffusion.py` wires them behind flags that all
default off. A run that configures none of them is still refused, and
`--p1` lists each missing one by name. All of this is CPU-testable: no flag
below changes the model, the objective, the batch, the corpus or the tokenizer,
and none of them enters the config hash, so a checkpoint resumes under a
different session budget or sink.

| Flag | What it establishes | Failure mode |
| --- | --- | --- |
| `--retention-keep-last N` | keep the N newest checkpoints in `--out` | `N < 1` (or absent) leaves retention off and `--p1` refuses |
| `--retention-keep-best N` | also keep the N lowest `val_masked_ce` (default 1) | a retention knob without `--retention-keep-last` is refused |
| `--retention-keep-every K` | also keep every checkpoint whose step is a multiple of K | steps that are not multiples are never kept |
| `--export-dir DIR` | directory sink; copies each kept checkpoint and re-hashes the copy | manifest defaults to `DIR/manifest.json`; `--p1` refuses without a sink |
| `--export-command CMD` | command sink; `{path}`, `{sha256}`, `{name}`, `{step}` substituted, exit 0 required | a command without `{path}`, or both sinks at once, is refused before training |
| `--export-manifest PATH` | manifest the sink appends to | required with `--export-command` |
| `--quota-snapshot PATH` | provider reading, read by its registered format (the `.verify/d1-t4-parallel/weekly-budget.json` shape is `kaggle-weekly`) | a reading with no next reset time is refused: usage would never renew |
| `--quota-format NAME` | which snapshot reader to use: `auto` (default), `kaggle-weekly` or `provider-line` | an unregistered name is refused, listing the registered ones |
| `--quota-ledger PATH` | ledger the session hours are charged to | snapshot without ledger, or ledger without snapshot, is refused |
| `--session-chunk-hours H` | hours this stage declares against the allowance | a chunk above the remaining allowance is refused before a step runs |
| `--max-session-minutes M` | stop at a checkpoint boundary inside M minutes | `M` at or above the provider cap, or above the declared chunk, is refused |
| `--session-cap-minutes C` | the provider's own per-session limit, default 720 (Kaggle's documented 12 h) | a `--max-session-minutes` at or above `C` is refused |

Retention prunes only after the newest kept checkpoint loads and verifies, so a
prune pass never deletes the file a resume needs. The export sink records
`size_bytes`, `sha256`, `step` and `tokens_seen` for every delivered file and
reports `unverifiable` entries for a command sink, whose bytes it cannot re-read.
Only rank zero keeps the index, delivers exports, charges the ledger and decides
where the session ends; every rank checks the same refusal and agrees on the
stop, so no rank leaves a collective early.

**Units, per field.** The ledger is a provider allowance counter, so every field
carries the provider's own unit and nothing is multiplied by device count. For
`kaggle-weekly`: `allowed_hours` is the renewable weekly GPU-enabled session
allowance (30 h), `used_hours` and `provider_reserved_hours` are the provider's
reading of usage and reservations in the same session hours, `next_reset_utc` is
the provider's window boundary, and one wall-clock session hour with two T4s
charges one hour. Those hours are not physical GPU-hours: two devices for one
hour is two device-hours and still one allowance hour.
For `provider-line` the file names its own `provider` and `unit`, so a Colab
usage line is charged into its own ledger in Colab's units and its own window and
is never debited to the Kaggle allowance (`docs/PROJECT_PLAN.md`: Colab usage is
separate). A ledger whose stored `provider`/`unit` differ from the snapshot is
refused rather than mixed. The ledger is keyed by the provider's next reset time:
a fresh window discards the stored entries rather than carrying prior weeks'
usage, and every session is charged once with a `training`/`evaluation`/`transfer`
split, marked `failed` when the session aborted. `read_quota_snapshot` takes an
optional format name and `register_snapshot_reader` adds a reader for another
provider's shape; the format is a name in the file, never an assumption.

The wall-time controller belongs to the runner, not to a provider: it knows a
session budget, a monotonic clock and the provider cap it must stop ahead of
(`--session-cap-minutes`, 720 for Kaggle). It stops only at a checkpoint
boundary, and only when the next interval would cross the budget, so a stopped
session leaves a checkpoint, a `run-progress.json` record and exit code **3**
(distinct from 1 for a crash and 2 for a refused configuration). The record
carries `step`, `tokens_seen`, `tokens_processed`, `tokens_scored`,
`optimizer_steps`, the checkpoint name, the session seconds and their split, the
provider cap, the remaining allowance hours and reset time with their provider
and unit, and the resume command. The resumed run restores the same counters,
loader cursor, both ranks' RNG and the corruption RNG from that checkpoint; a
session budget never changes what a step computes.

## Limitations

- D1 is implemented as a separate 109M profile. `--p1` remains blocked until
  GPU correctness and P0 measurements are available.
- AMP and gradient accumulation are implemented; CUDA execution is unvalidated
  in this integration because this machine has CPU-only PyTorch.
- No distributed training, fused optimizer, or production checkpoint retention.
- GPU bitwise reproducibility is not guaranteed; CPU resume is exact in tests.
- The smoke profile trains classical masked-token prediction. D1 has blockwise
  training and a fixed-length development decoder, with no benchmark-policy
  integration, looping or quality/convergence claim.
- Validation is a sample by default; `--eval-full` covers one full pass but is
  not run at 100M-token scale here.
- Resume determinism is verified on CPU exactly. CUDA and multi-GPU resume
  were not tested here. Checkpoint versions before 4 are rejected.
- The loader holds one memmap per shard at a time and validates target ranges on
  every batch, which is intentionally simple rather than throughput-optimal.
- Training throughput and convergence at 100M-token scale were not measured.
