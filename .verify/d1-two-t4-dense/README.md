# Dense two-T4 qualification

The saved Kaggle credential is outside the repository in the standard credential
store, with directory mode 0700 and file mode 0600. Authentication was verified
from a fresh process. No token value or credential file is part of the notebook,
this record, or the repository.

The private bounded job is
[d1-dense-two-t4-qualification-20261116](https://www.kaggle.com/code/kridaydave/d1-dense-two-t4-qualification-20261116).
Each attempt has a 1,200-second provider runtime cap and a 1,100-second internal
phase budget. These are qualification jobs, not long pretraining. Kaggle quota
is charged in GPU-enabled session wall time, not multiplied by two devices.

## Dense qualification kit (2026-12-04)

The executable kit and its exact steps are
[docs/T4_QUALIFICATION.md](../../docs/T4_QUALIFICATION.md). The primary runtime
is now one Colab T4 launched through the Colab CLI; the paired-T4 path is a
documented option, not the acceptance gate. The kit verifies bundle hashes,
selects the global micro-batch from measured peak allocation under the existing
85% device-memory margin, kills the real worker tree after update 4, restarts
from checkpoint 3, requires exact continuation of update/checkpoint boundaries,
token counters, optimizer steps and RNG, and only then times throughput against
the 6,000 processed-token/s stop threshold and 13,000 green band.

`kit-dry-run.json` records the CPU logic check on a tiny real model: buffered
multiline log parsing, selection from synthetic peak rows, a nested worker in
its own session killed by SIGKILL, and full/restarted checkpoint equality plus
detected counter and RNG drift. It is **not** CUDA, T4, throughput or resume
evidence.

## Measured on one Colab T4, 2026-12-04

Source head `8cae768f845fedadb2f8bf278f9c3769ad61db2f`, base `master`
`84081bc` (P1 controls and feasibility suite). One Google Colab T4 through the
Colab CLI, Torch 2.14.1+cu130, CUDA 13.0, 15,637,086,208 B device memory. The
bundle is an explicitly **synthetic** fixture (seeded random uint16 ids in
[5, 32000), context 1024, vocab 32000, 128 train / 32 validation sequences):
the frozen training-v1 probe bundle is not on this device. Every number below
is **MEASURED** on that fixture and says nothing about the real corpus,
trained-model quality, or paired T4s.

The two poolings disagree on this short session, so both are stated and the
gate follows the frozen rule (aggregate over `wall_seconds` below 1,800 s):

| Quantity | MEASURED |
| --- | ---: |
| Selected global micro-batch / accumulation | 2 / 32 |
| Processed input tokens/s, steady windows (127.53 s) | 6,106.14 |
| Processed input tokens/s, wall (152.06 s) — **the gate** | **5,171.93** |
| Consumed corpus tokens/s, steady / wall | 3,053.07 / 2,585.96 |
| Scored targets/s, steady / wall | 1,524.58 / 1,291.32 |
| Peak allocated / reserved per device | 8,151,225,344 B / 8,701,083,648 B |
| Gate band | **BELOW_STOP_THRESHOLD** (5,171.93 < 6,000) |
| Steady band | ABOVE_STOP_BELOW_GREEN_BAND (6,106.14, under 13,000) |
| Resume continuity | PASS; sequences 1–6, 1–4, 4–6; `tokens_seen` 12,288; `optimizer_steps` 6; RNG equal; weight/optimizer max abs error 0.0 |
| Warmup / timed / wall seconds | 23.26 / 128.79 / 152.06 |
| Untimed seconds | 23.26 (warmup 23.26 plus 0.007 s of barrier, synchronize and report writes) |

The 23.26 s untimed region is one warmup update, not a hidden cost: the
barriers, CUDA synchronizes and JSON writes outside the window timers cost
0.007 s. That is why the steady and wall rates differ by about 15% on a 152 s
run, and why the gate cannot be the steady mean here. The screen OOMed at
micro 8 and rejected micro 4 with a two-update peak of 14,134,778,368 B against
the 13,291,523,276 B (85%) margin; micro 2 passed at 8,136,921,088 B. A
one-update screen had falsely accepted micro 4 at 13,196,867,584 B, so the
screen now runs two updates. Phase seconds: hardware 3.62, micro 8 14.37 (OOM),
micro 4 47.24, micro 2 50.05, resume 85.14, throughput 157.81. The corrected
measurement was one T4 VM held about 7 minutes (DERIVED from timestamps); the
earlier diagnostic session was a separate VM held about 28 minutes across four
execs, of which three fixed harness bugs and are not the record. Kaggle quota
was not touched; Colab usage is separate.

Raw report: [kit/2026-12-04](kit/2026-12-04/), with the pre-pooling-fix run
retained at [kit/2026-12-04/pre-pooling-fix](kit/2026-12-04/pre-pooling-fix/),
SHA-256 of the record `qualification.json`
`97f4994da5ed0dcf2fe53531b54fe53b5550f8a0522dfeda977ead6efa3d048f`. Dense
two-T4 throughput and resume, and any real-token throughput, remain
**UNMEASURED**.

## Runtime and checks

The first two attempts ran on actual Tesla T4 ×2 / SM75, Torch 2.11.0+cu130 and
CUDA 13.0. Both native and Tensor Core dense parity passed against the small CPU
reference and full 109M-model context-1024 cache path. The real two-rank gradient
check passed for all model parameter tensors, including a rank with zero scored
targets. This does not establish full-model CPU gradient parity at context 1024.

## Resume checker defects

Attempt v1 failed when `communicate()` returned multiple JSON records in one
stdout chunk. Inspecting the interrupted trace also showed that killing only
the torchrun launcher did not reliably kill workers in separate sessions.
Attempt v2 added an explicit pause after update 4; it then exposed the surviving
workers by timing out while their stdout remained open. Neither failed attempt
qualifies as successful checkpoint resume. See [attempt-v1](attempt-v1) and
[attempt-v2](attempt-v2).

The corrected checker:

- Parses newline-delimited records after joining buffered chunks.
- Holds rank zero at the update-4 log boundary, preventing a later collective
  optimizer update before the controller intervenes.
- Captures the launcher's descendants and sends SIGKILL to the launcher and
  workers even when they have separate process groups.
- Requires exact observed update sequences 1–6, 1–4 and 4–6 for uninterrupted,
  interrupted and restarted processes, and refuses a final checkpoint from the
  interrupted process.

The final CPU suite passed **302 tests**, with two GPU-only skips. The three new
regressions cover buffered log tails, actual small-model CPU training held and
killed after update 4, and a real nested worker that starts a separate session.
See [the test log](full-suite-final.log) and
[source alignment](source-alignment-final.json). Six measured runtime/numerical
scripts remain byte-identical to the single-T4 implementation. Only the
qualification checker changed; no model, objective, optimizer or trainer
arithmetic changed.

## Earlier frontier request

The earlier non-dense final qualification request eventually ran and failed at
single-GPU micro-batch 8: Torch allocated 13.53 GiB and a further 302 MiB request
could not fit. Its parity, cache and two-rank gradient phases passed, but it never
reached two-GPU resume. This is frontier evidence, not dense timing or resume.
[prior-frontier](prior-frontier) preserves those reports. The dense job uses
single-GPU micro 2 and two-GPU global micro 4, two sequences per GPU, with global
batch 64 for timing and a separate global-batch-2 resume check.

The controller runs required correctness and resume before timing. It then
compares one-GPU and two-GPU dense timing on the same Kaggle runtime. A matched
global-micro-2 two-GPU control runs if the internal budget permits. Each timing
configuration has one untimed warmup and three timed successful updates.
Reports record actual consumed, processed and scored tokens, peak per-rank
memory and skipped AMP updates. These short screens do not qualify production
P0, trained-model quality, broad-base data or sufficient pretraining volume.

Version 3 contains the corrected checker. Its final allocation/execution status
is recorded separately; no dense resume or throughput success is claimed until
those actual reports pass.

Latest version-3 snapshot: **QUEUED** at 2026-11-16T17:40:47.138460+00:00; provider
reserved hours 0.0. Resume and throughput remain unqualified.
