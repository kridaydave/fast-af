# Dense D1 GPU qualification

This is the exact recipe for turning "dense throughput and process-resume parity
remain unmeasured" into one bounded session that measures them. The primary
runtime is **one Colab T4 launched through the Google Colab CLI**; a paired-T4
run is a documented option with its own command, not the acceptance gate.
Nothing here is a pretraining plan and nothing changes a threshold or a
training guard.

The kit has run once, on 2026-12-04. Head `6cfde66574972578115c8533fe1795698352aac1`,
base `master` `84081bc`. The frozen training-v1 probe bundle is not on this
device and cannot be rebuilt here (the Stack source is gated and the full
benchmark suites are required for decontamination), so that run used an
explicitly **synthetic** fixture: seeded random uint16 ids in [5, 32000),
context 1024, vocab 32000, 128 train / 32 validation sequences. All its numbers
are **MEASURED** on that fixture. Real-token throughput, dense two-T4 scaling
and any model-quality result remain **UNMEASURED**.

## What one session measures

One private notebook, one runtime, context 1024, block size 32, global batch 64
sequences, `chunk-tc` v3 with FP16 autocast and FP32 state when the runtime
supports `bmm` with FP32 output, otherwise the `chunk` backend. The controller
runs five probes in order and stops on the first failed correctness check:

1. **Hardware.** Every visible device is `Tesla T4` / capability (7, 5), and the
   count must equal the requested world size. The JSON records the actual Torch
   and CUDA versions, `nvidia-smi` and topology text.
2. **Bundle hashes.** `manifest.json`, every shard and the tokenizer manifest are
   rehashed from their bytes, `load_manifest(verify_hashes=True)` checks the
   fingerprint, and `bundle_provenance` binds the exact corpus. Context must be
   1024 and the vocabulary 32000.
3. **Micro-batch screen from measured peak allocation.** Two bounded dense
   all-block updates at each candidate global micro-batch, descending: single T4
   8, 4, 2, 1 (accumulation 8, 16, 32, 64); paired T4 16, 8, 4, 2. Two updates,
   not one, expose the steady allocation the timed windows use: a single update
   under-reports the peak. Each screen records per-device peak allocated and
   reserved bytes (maximum across ranks when paired), masked CE, grad norm,
   token counts and whether the AMP step skipped. The largest micro-batch whose measured peak stays under the existing
   **85% device-memory safety margin** is selected. Micro-batch 8 is never
   inherited: if it exceeds the margin or OOMs, 4, 2 or 1 is measured next.
4. **Process-resume parity before timing.** A full run of 6 updates with
   checkpoints at 3 and 6; an identical run killed with SIGKILL on the real
   worker tree when update 4 is logged (the launcher, workers and any separate
   process sessions); a restart from checkpoint 3 through update 6. The checker
   requires the observed update sequences 1–6, 1–4 and 4–6, no checkpoint 6 from
   the interrupted run, all updates applied, and exact equality of `step`,
   `tokens_seen`, `tokens_processed`, `tokens_scored`, optimizer steps, loader
   cursor, scheduler, scaler and RNG (both ranks' Torch CPU/CUDA states plus the
   shared corruption generator when paired). Model weights and optimizer tensors
   must match within the repository's existing 0.003 relative-L2 / 1e-5
   absolute bounds. A timing result is never produced when resume fails.
5. **Bounded throughput.** One untimed warmup and three timed windows of two
   successful updates at the selected micro-batch. Rates are summed token counts
   divided by summed wall seconds across windows, never an average of rates:
   processed input tokens/s, consumed corpus tokens/s and scored targets/s, plus
   per-device peak allocated and reserved memory.

The attempt has a **1,200-second provider cap** and a **1,100-second internal
phase budget**; the controller refuses a phase whose cap no longer fits, and
both caps are command-line arguments. Checkpoints are deleted after
verification. The session writes one `run/qualification.json`, per-phase logs,
and `d1-dense-evidence.zip`.

## Measured record, 2026-12-04

One Google Colab T4 through the Colab CLI, Torch 2.14.1+cu130, CUDA 13.0,
15,637,086,208 B device memory, synthetic fixture as described above. The
corrected run is the record; its pre-pooling-fix predecessor is retained under
`pre-pooling-fix/`.

The two poolings disagree on this short session, so both are stated and the
gate follows the frozen rule below (aggregate over `wall_seconds` below
1,800 s):

| Quantity | MEASURED | Pooling |
| --- | ---: | --- |
| Selected global micro-batch / accumulation | 2 / 32 | measured choice |
| Processed input tokens/s | 6,106.14 | steady mean over the three windows (127.53 s) |
| Processed input tokens/s | 5,171.93 | aggregate over `wall_seconds` 152.06 — **the gate** |
| Consumed corpus tokens/s | 3,053.07 / 2,585.96 | steady / wall |
| Scored targets/s | 1,524.58 / 1,291.32 | steady / wall |
| Peak allocated / reserved per device | 8,151,225,344 B / 8,701,083,648 B | max across the timed windows |
| Gate band | **BELOW_STOP_THRESHOLD** (5,171.93 < 6,000) | wall |
| Steady band | ABOVE_STOP_BELOW_GREEN_BAND (6,106.14, under 13,000) | steady |
| Resume continuity | PASS: sequences 1–6, 1–4, 4–6; `tokens_seen` 12,288; `optimizer_steps` 6; RNG equal; weight and optimizer max abs error 0.0 | — |
| Warmup / timed / wall seconds | 23.26 / 128.79 / 152.06 | measured |
| Untimed seconds | 23.26 (warmup 23.26 plus 0.007 s of barrier, synchronize and report writes outside the window timers) | measured |

The 23.26 s is one untimed warmup update at the selected micro-batch, and it is
the whole untimed region: the barriers, CUDA synchronizes and JSON writes cost
0.007 s. That is why the steady and wall rates differ by about 15% on a 152 s
run, and why the gate cannot be the steady mean here.

Because the gate is below the 6,000 stop, this session's verdict is
**REJECT_BELOW_STOP_THRESHOLD** even though the steady windows cleared it. The
selection itself is unaffected: micro 8 OOMed, micro 4 measured a two-update
peak of 14,134,778,368 B against the 13,291,523,276 B (85%) margin and was
rejected, and micro 2 measured 8,136,921,088 B and was selected. A one-update
screen had falsely accepted micro 4 at 13,196,867,584 B, so the screen now runs
two updates. Phase seconds: hardware 3.62, micro 8 14.37 (OOM), micro 4 47.24,
micro 2 50.05 (both screens PASS, only micro 2 under the margin), resume 85.14,
throughput 157.81. The corrected measurement was one T4 VM held about 7 minutes
(DERIVED from timestamps); the earlier diagnostic session was a separate VM
held about 28 minutes across four execs, of which three fixed harness bugs and
are not the record. Kaggle quota was not touched; Colab usage is separate.

Raw report with hashes and per-phase logs:
[.verify/d1-two-t4-dense/kit/2026-12-04](../.verify/d1-two-t4-dense/kit/2026-12-04/),
with the earlier run at `pre-pooling-fix/`. In that retained raw file,
`timing_accounting.untimed_seconds` is the non-warmup remainder (0.007 s); the
record's `metrics.untimed_seconds` is the whole untimed region (23.26 s) and the
code now names the remainder `other_untimed_seconds`. The record's own `source_commit` is
the branch head; the base is `master` `84081bc`.

## Pooling rule (frozen before the next run)

The stop threshold is a session property, so it is gated on the aggregate over
`wall_seconds`: `processed / wall_seconds`, where `wall_seconds` covers the
untimed warmup, the timed windows and the barrier, synchronize and report work
around them. Below 1,800 s this is the gate, because a short screen is mostly
untimed overhead and ignoring it flatters the result. At or above 1,800 s the
gate is the steady-window mean (`processed / timed_seconds`) and the untimed
overhead is still reported beside it, because a long run amortizes it and the
amortization is then stated rather than hidden. Both rates, each labelled with
its pooling, always appear in `metrics` and `throughput`, with a band for each;
`metrics.band` and the verdict follow the gate. The rule is code
(`GATE_RULE`, `LONG_SESSION_SECONDS`) and is not chosen after a number is seen.

## Accept and reject thresholds

These are the existing project thresholds, not new ones:

| Processed input tokens/s | Verdict |
| ---: | --- |
| **≥ 13,000** | `PASS`, green band reached. Still a short screen, not production P0. |
| **6,000 – 13,000** | `PASS` on the stop threshold, `ABOVE_STOP_BELOW_GREEN_BAND`. |
| **< 6,000** | `REJECT_BELOW_STOP_THRESHOLD`: do not select this configuration. |

The 6,000 stop and 13,000 green band were recorded against the **single-T4
native `chunk` version-2** path: [D1_ARCHITECTURE.md](D1_ARCHITECTURE.md) says
"Version 2 clears the 6,000 processed-token/s stop threshold on T4" and "does
not satisfy the 13,000" green band. This kit's primary run is `chunk-tc` with
fused AdamW at micro-batch 2 on one T4, so its gate verdict is evidence about
**this configuration on one T4**, not proof that the dense path is slow in
general. The two-T4 scaling question stays open behind it, and a changed
backend, precision or batching needs its own measurement.

Additional hard gates: resume continuity `PASS`; every timed update applied (no
AMP skip); measured peak allocation under 85% of device memory at the selected
micro-batch; device count matches world size and every device is T4/SM75; bundle
hashes valid. A failed gate ends the session as `FAIL` with the failing phase's
log. A single-T4 pass says nothing about paired-T4 throughput or scaling.

## What Kriday runs

Locally, with the verified training-v1 corpus:

```bash
cd /path/to/fast-af
uv venv --python 3.13 .venv
uv pip install --python .venv/bin/python -r requirements-data.txt
uv pip install --python .venv/bin/python -r requirements-test.txt
uv pip install --python .venv/bin/python torch --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .venv/bin/python pytest ruff pyright

# Logic only, no GPU: parser, selection, kill-tree and checkpoint comparison.
python -m pytest tests/test_two_t4_qualification.py tests/test_parallel_resume_checker.py -q
python -m experiments.d1_two_t4.dry_run

# A verified 128/32-sequence byte-prefix; the real corpus is only read.
python scripts/build_probe_bundle.py \
  --corpus /path/to/training-v1/final --out /path/to/probe-bundle \
  --train-sequences 128 --validation-sequences 32

# Self-contained notebook: sources and bundle embedded, no internet, no secrets.
python -m experiments.d1_two_t4.package --bundle /path/to/probe-bundle \
  --out /path/to/packaged-notebook
```

Then, on the primary Colab T4 runtime:

```bash
uv tool install google-colab-cli
colab new -s d1-qual --gpu T4
colab exec -s d1-qual -f /path/to/packaged-notebook/d1-dense-qualification.ipynb
colab download -s d1-qual /content/d1-dense-qualification/d1-dense-evidence.zip \
  ./d1-dense-evidence.zip
colab log -s d1-qual -o d1-session.ipynb
colab stop -s d1-qual
```

The notebook's only settings are the bundle path and the two session caps
(`ATTEMPT_CAP`, `JOB_CAP`); nothing else needs editing. If `colab new` cannot
allocate a T4, that is a provider fact: record it and retry later. Do not
substitute CPU, single-T4 throughput for a paired-T4 claim, or a Colab timing
for a Kaggle one.

**Paired-T4 option** (not the acceptance gate): start a runtime that exposes two
T4s, set `WORLD_SIZE = 2` in the launch cell, and run the same notebook. The
session cost is still counted once per runtime hour, not twice. The Kaggle
variant is packaged with `--owner YOUR_KAGGLE_USERNAME`, which also writes
`kernel-metadata.json` for `kaggle kernels push -p ... --accelerator
NvidiaTeslaT4 --timeout 1200`.

## Session length and quota cost

- **One session:** provider cap 1,200 s, internal budget 1,100 s, so **20
  minutes = 0.3333 GPU-enabled session hours per attempt**. On Kaggle both T4s
  run inside the same hours; the weekly allowance is not divided by two.
  `gpu_seconds` in raw reports counts participating devices and is a different
  metric from session hours.
- Charge the attempt once against the window it starts in: replace any local
  reservation with the provider reservation when the job is allocated, never
  subtract both. Colab usage is separate from the Kaggle ledger, which stays
  with the thread that owns it.
- Phase durations are **ESTIMATE**, not measurements, until a real session
  writes them: hardware ≤ 60 s, each screen ≤ 100 s, resume ≤ 480 s, throughput
  ≤ 300 s, total ≤ 1,100 s. A phase that hits a cap reports `SKIP_BUDGET` or
  `FAIL` with its log; it is not a pass.

## Evidence and JSON schema

Notebook output: `d1-dense-evidence.zip` with `qualification.json`,
`phases.json`, `screens.json`, `resume.json`, `throughput.json` and each phase's
`.log`. Keep the zip's SHA-256 beside the source commit it recorded.

`qualification.json` is stable for a later research thread:

| Path | Type | Meaning |
| --- | --- | --- |
| `schema` | str | `d1-dense-qualification/v1` |
| `status` | str | `RUNNING`, `PASS`, `REJECT_BELOW_STOP_THRESHOLD`, `FAIL` |
| `metrics` | object | Flat summary; the only block most consumers need |
| `metrics.selected_micro_batch`, `.grad_accum` | int | Measured choice, global micro-batch and accumulation |
| `metrics.processed_input_tokens_per_second` | float | Gated rate: prefix + active tokens over the gate's pooling |
| `metrics.processed_input_tokens_per_second_pooling` | str | `wall_seconds` (short session) or `timed_windows` (long session) |
| `metrics.processed_input_tokens_per_second_steady_windows`, `.processed_input_tokens_per_second_wall` | float | Both poolings, always reported |
| `metrics.band` / `.bands` | str / object | Band under the gate, and each pooling's band |
| `metrics.warmup_seconds`, `.timed_seconds`, `.untimed_seconds` | float | Measured overhead accounting; `untimed_seconds` is wall minus timed, warmup included |
| `throughput.timing_accounting` | object | `warmup_seconds`, `timed_seconds`, `other_untimed_seconds` (barrier, synchronize, report writes) |
| `metrics.gate_rule` | str | The frozen pooling rule |
| `metrics.consumed_corpus_tokens_per_second` | float | Loader tokens over the same seconds |
| `metrics.scored_targets_per_second` | float | Masked targets contributing to loss |
| `metrics.peak_allocated_bytes_per_device`, `.peak_reserved_bytes_per_device` | int | Torch peaks, max across ranks |
| `metrics.resume_exact`, `.resume_tokens_seen`, `.resume_optimizer_steps`, `.resume_rng_equal` | bool/int | Continuity verdict and exact counters |
| `metrics.band`, `.verdict` | str | Gate band and overall status (`REJECT_BELOW_STOP_THRESHOLD` here) |
| `screen.candidates` | list | Every measured candidate: status, peaks, seconds, skips |
| `screen.rejected` | list | Candidates rejected by margin, skip or OOM |
| `resume` | object | `checks`, `failed`, `update_sequences`, `checkpoint_boundary`, per-run `steps`/`seconds`/`exit_code`, `world_size` |
| `throughput.windows` | int | Timed windows (3); raw windows stay in `throughput.json` |
| `phases` | list | Each phase's status, exit code, seconds and cap |
| `source_sha256` | object | SHA-256 of every delivered kit or training script |
| `bundle` | object | Manifest fingerprint, shard and tokenizer hashes |
| `unmeasured` | list | What a pass still does not qualify |

Programmatic read:

```bash
python -c "import json;d=json.load(open('qualification.json'));print(json.dumps(d['metrics'],indent=2))"
```

Commit the inspected result under `.verify/d1-two-t4-dense/kit/<UTC-date>/` and
update [the measurement record](../.verify/d1-two-t4-dense/README.md) with the
measured values, the source hashes the notebook printed, and the verdict. The
CPU dry run lives at [kit-dry-run.json](../.verify/d1-two-t4-dense/kit-dry-run.json);
it is labelled a logic check and is not CUDA, T4, throughput or resume evidence.

## Fields measured on the synthetic fixture, and what remains

These fields were filled by the 2026-12-04 run above and read from its own
output, never from a report or an earlier run. They stay MEASURED for that
fixture only.

| Field | Status | Command that reads it |
| --- | --- | --- |
| `selected_micro_batch`, `grad_accum` | **MEASURED** (synthetic) | `python -c "import json;print(json.load(open('qualification.json'))['screen']['selection'])"` |
| per-device peak allocated / reserved bytes | **MEASURED** (synthetic) | `python -c "import json;m=json.load(open('qualification.json'))['metrics'];print(m['peak_allocated_bytes_per_device'],m['peak_reserved_bytes_per_device'])"` |
| processed input tokens/s | **MEASURED** (synthetic), gate wall 5,171.93 / steady 6,106.14 | `python -c "import json;m=json.load(open('qualification.json'))['metrics'];print(m['processed_input_tokens_per_second'],m['processed_input_tokens_per_second_pooling'],m['processed_input_tokens_per_second_steady_windows'],m['processed_input_tokens_per_second_wall'])"` |
| consumed corpus tokens/s | **MEASURED** (synthetic), gate 2,585.96 / steady 3,053.07 | same file, `['metrics']['consumed_corpus_tokens_per_second']` |
| scored targets/s | **MEASURED** (synthetic), gate 1,291.32 / steady 1,524.58 | same file, `['metrics']['scored_targets_per_second']` |
| resume verdict, killed boundary, counters, RNG | **MEASURED** (synthetic) | `python -c "import json;print(json.load(open('qualification.json'))['resume'])"` |
| phase wall seconds | **MEASURED** | `python -c "import json;print(json.load(open('qualification.json'))['phases'])"` |
| overall verdict and band | **MEASURED** (synthetic): `REJECT_BELOW_STOP_THRESHOLD` under wall pooling, steady band above stop | `python -c "import json;print(json.load(open('qualification.json'))['verdict'])"` |

The same fields on the frozen training-v1 bundle remain **UNMEASURED**. Fill
them by placing that bundle at `--bundle` and rerunning the notebook; the
schema and commands are identical, and a real-token run must rewrite the
record rather than inherit these synthetic numbers.

Fields that stay **UNMEASURED** even after a fixture pass: real-token
throughput and scored-target rates, paired-T4 scaling unless `world_size` was 2,
trained-model quality and coherent conversation, long-run AMP stability beyond
six resume updates, full-corpus validation latency, checkpoint upload and
retention, production P0 confidence intervals, and cross-stack bitwise
determinism.

## What changed in delivered code

- `experiments/d1_two_t4/qualify.py`: controller and its `hardware` and `screen`
  phases, micro-batch selection from measured peak allocation, resume execution
  for one or two ranks, continuity comparison, flat `metrics` block and the
  single evidence JSON.
- `experiments/d1_two_t4/dry_run.py`: local CPU logic check.
- `experiments/d1_two_t4/package.py`: builds the self-contained Colab notebook
  (and Kaggle kernel metadata for the paired option).
- `tests/test_two_t4_qualification.py`: selection, aggregation, exact-continuity
  drift detection and notebook packaging.
- `scripts/check_d1_parallel.py`: `resume_check` accepts the selected
  micro-batch, accumulation, steps, kill point, checkpoint interval and bundle
  path, and reports the observed sequences, boundary, counters, optimizer steps
  and RNG equality. Defaults remain the frozen single-T4 check; no tolerance was
  widened.

`scripts/train_diffusion.py` is unchanged, and `--p1` remains blocked.
