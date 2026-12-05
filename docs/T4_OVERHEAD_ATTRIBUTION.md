# Where the 5,171.93 gate number sits, and what the next session prices

This is attribution and a measurement plan. It adds no GPU evidence, changes no
threshold, and edits no recorded number. Every figure below is read back from the
record at [.verify/d1-two-t4-dense/kit/2026-12-04](../.verify/d1-two-t4-dense/kit/2026-12-04/)
(`qualification.json`, `throughput.json`, `screens.json`), labelled **MEASURED**,
or **DERIVED** from those bytes.

## The frozen numbers, read back

| Quantity | Value | Label |
| --- | ---: | --- |
| Wall seconds | 152.057809 | MEASURED |
| Timed seconds (three windows: 43.279 + 42.737 + 42.777) | 128.793745 | MEASURED |
| Warmup seconds (one update) | 23.256815 | MEASURED |
| Other untimed (barriers, synchronizes, report writes) | 0.007250 | MEASURED |
| Processed input tokens (six timed updates × 131,072) | 786,432 | DERIVED |
| Processed input tokens/s, wall pooling — **the gate** | 5,171.93 | DERIVED |
| Processed input tokens/s, steady windows | 6,106.13 | DERIVED |
| Per timed update, steady | 21.4656 s | DERIVED |

## Terms, largest first

| Term | Seconds | Share of wall | Can it be cut? |
| --- | ---: | ---: | --- |
| Six timed updates | 128.794 | 84.7% | yes — the only term big enough to matter |
| One untimed warmup update | 23.257 | 15.3% | only its **1.79 s** excess over a steady update (23.257 − 21.466); the update itself is the frozen recipe |
| Barriers, synchronizes, report writes | 0.007 | 0.005% | no |

The overhead route does not reach the gate. Charging the timed window rate over
the whole wall — that is, making the warmup free, which the frozen recipe does
not allow — gives 786,432 / 128.794 = **6,106.13**, 1.8% over the stop and far
under the 13,000 green band. Removing only the warmup's cold excess leaves wall
150.27 s and **5,233/s**. To reach 6,000 with the recipe intact, the timed
windows must fall to 131.072 − 23.257 − 0.007 = **107.81 s**, that is 17.97 s per
update, **16.3% faster than the measured 21.466**. Every honest route to the gate
is a steady-state speedup; the untimed region contributes 1.2% of wall at most.

## The unattributed term inside the timed region

The record contains a 1.95× disagreement about the same work:

- The micro-batch **screen** timed two full all-block updates at micro 2 in
  22.033 s — **11.02 s per update** — and two at micro 4 in 19.993 s (10.00 s per
  update). The screen builds its 32 staged micro-batches **outside** its timer.
- The **throughput** phase timed two updates per window at micro 2 in 43.28,
  42.74 and 42.78 s — **21.47 s per update** — for the same 131,072 processed
  tokens, the same global batch 64, accumulation 32, `chunk-tc`, fused AdamW, fp16
  autocast and all-block supervision, and the same measured peak allocation
  (8.13 GB both times, which rules out a different micro-batch).

**10.45 s per timed update — 49% of an update — is named by no number in the
record.** Two mechanisms could produce it, both pure overhead and neither one a
change to what the model computes:

- **H1 — host staging inside the timed region.** The throughput phase loads,
  masks, and reads a masked count for each of 32 micro-steps inside the timer;
  the screen does that once, outside it. Signature: the stage segment of an
  update carries ≈ 10 s, the compute segment ≈ 11 s, and the profiler's summed
  device time ≈ 11 s/update.
- **H2 — allocator growth and retries.** Signature: the first update of each
  window slower than the second, `num_alloc_retries` above zero in
  `torch.cuda.memory_stats`, and device time close to wall time.

One bounded session separates them: per-update and per-segment seconds on every
window row, and one Torch profiler pass after the windows (so the profile never
warms or times the record).

The screen's per-update seconds are compute-only and are not a throughput
measurement; nothing about the record's micro-batch selection, which rests on
measured peak allocation, depends on this.

## Measured on one T4, 2026-12-04: the term is compute, not staging

One Colab T4 (torch 2.14.1+cu130, CUDA 13.0), synthetic fixture, the record's own
configuration (`chunk-tc`, fused AdamW, fp16 autocast, global batch 64, micro 2,
accumulation 32, all-blocks, context 1024, block 32). Selection reproduced: micro 8
OOMed, micro 4 passed at 14,134,778,368 B against the 13,291,523,276 B (85%) margin
and was rejected, micro 2 passed at 8,136,921,088 B and was selected. Windows
44.590 + 43.630 + 43.998 s, warmup 23.762 s. All MEASURED, retained at
[2026-12-04-truncated-attribution](../.verify/d1-two-t4-dense/kit/2026-12-04-truncated-attribution/).

| Segment of one timed update | Mean seconds | Share | Label |
| --- | ---: | ---: | --- |
| stage — ids 0.007, mask 0.018, count 0.001 | **0.0263** | 0.12% | MEASURED |
| compute — 32 micro-steps, forward and backward | **21.959** | 99.66% | MEASURED |
| step — clip, fused AdamW, scheduler, scaler | **0.0449** | 0.20% | MEASURED |
| total | 22.030 | | MEASURED |

Per-update totals were 22.461, 22.118, 21.709, 21.906, 21.999, 21.989. First versus
second inside a window: +0.343, −0.197, +0.011 s, so mean first 22.056 against mean
second 22.004 — a 0.052 s spread with no consistent sign, not the ~10 s first-update
penalty H2 would need. Warmup was 23.762 s (compute 23.412, mask 0.216 of which is
the cold first mask draw, count 0.001), a 1.731 s cold excess over the mean update. Aggregate over the
timed windows: 786,432 / 132.218 = **5,947.98 processed/s**. Peak allocation stayed
at 8,129,464,320–8,151,225,344 B allocated and 8,394,899,456–8,701,083,648 B
reserved, the record's own figures.

**H1 is refuted, and H2 has no signature.** Host staging is 0.026 s per update, not
10.45, and the first-update-of-window penalty is 0.05 s on average with no consistent
sign where H2 needs about ten seconds. The `fast` candidate
is therefore priced down by measurement before it runs: the entire stage segment it
can touch is 0.026 s/update = 0.16 s of a 152 s wall = **0.1%**, against a 16.3%
requirement. It should not be promoted on the strength of that.

**The 1.94× is inside compute, and it reproduces inside one session.** The
micro-batch screen measured 11.368 s per update in this same run, while the
throughput phase measured 22.030 s per update for the same 131,072 processed tokens,
the same peak, the same code path and the same process family. Only 0.026 s of that
update is staging. So the difference is a *state* of the run, not a line of the
update: the screen builds its 32 staged micro-batches once, outside the timer, and
reuses them across both timed updates, while the throughput phase builds each
update's micro-batches inside it.

That is the next thing to attribute and it is one bounded session, not a sweep: the
`guard` windows as measured here, the same staging built once outside the timer under
the same frozen recipe, and one profiler pass of one micro-step per condition, with
the result JSON written before the profile pass so a provider that takes the VM
mid-profile cannot cost the record its numbers. If the prebuilt condition reproduces
~11.4 s/update under the frozen recipe, the kernel table names what the inline
condition pays for; if it does not, the screen's 11.368 s was itself an artifact and
the gate needs a real compute speedup, which is a different conversation.

This session also cost the record something worth stating: it died at ~12 minutes of
its 1,200 s provider cap, mid-run, and took `wall_seconds`, the resume report, the
profiler table and the `fast` and `alloc` candidates with it. Those are **UNMEASURED**,
not "not tried by choice", and the controller could not record `NOT_TRIED_BUDGET`
because it died with the VM.

## Measured on one T4, 2026-12-04: the compile batch (second session)

Merged master `604215d`, one Colab T4 through the CLI, the record's configuration, the
frozen recipe per condition in its own process. Every row below is MEASURED on the
synthetic fixture; retained at
[2026-12-04-compile-batch](../.verify/d1-two-t4-dense/kit/2026-12-04-compile-batch/).

| Condition | Wall s | Wall processed/s | Steady processed/s | stage s | compute s | Peak allocated B | Numerics |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `guard` (baseline) | 152.293 | **5,163.92** | 6,099.95 | 0.0259 | 21.409 | 8,151,225,344 | the record's own rows |
| `prefetch` | 151.751 | **5,182.40** | 6,102.24 | 0.0584 | 21.429 | 8,153,453,568 | bit-identical to `guard` |
| `compiled` | — | — | — | — | — | — | **UNMEASURED** |
| `prebuilt-repeated` | — | — | — | — | — | — | **UNMEASURED** |

**The instrument check passes.** `guard` reproduces the record's `masked_ce` sequence to
four decimals (10.5035, 10.4883, 10.4699, 10.4623, 10.4624, 10.4532) and its rate within
0.15% (5,163.92 against 5,171.93 wall).

**`prefetch` does not clear the gate, and its mechanism costs rather than saves.** Its
`masked_ce` and `grad_norm` rows are identical to `guard`'s, so it is the same arithmetic
— but it gains **+18.48 processed/s = +0.36% of wall**, against the 16.3% the stop
requires, and its stage segment is **0.0584 s against `guard`'s 0.0259 s**: the worker
thread and its hand-off cost more than the staging it moves off the timed path. Reported
as a measured zero for this configuration, not as a candidate that needs tuning.

**`compiled` is UNMEASURED because the compile does not fit the phase budget.** The phase
died at its 300 s cap with one Inductor line in its log — "Not enough SMs to use
max_autotune_gemm mode" — and no update row: compilation on the first forward consumed the
whole phase. The tolerance below the run was never exercised, because no `compiled` number
exists to test it against. This is a harness fact, not a verdict on the lever: the compute
is 99.66% of the update and nothing in the tree had ever compiled it.

**`prebuilt-repeated` never ran:** `SKIP_BUDGET`, 222 s remaining against a 300 s phase cap.
The control is UNMEASURED, and with it the question of whether the screen's 11.368 s per
update is the staging structure or the repeated data. The record's own 1.94× therefore still
stands unexplained, and this session did not close it.

**Harness defects this run exposed, both mine, both to fix before the next run:**

1. A phase whose *diagnostic* fails after its numbers land is recorded `FAIL` and the
   controller then refuses to read the default candidate's verdict — so `guard` measured
   5,163.92 and `qualification.json` still says `FAIL`. A failed profile must not void a
   landed measurement; the phase status has to reflect the measurement, with the profile
   reported beside it.
2. A candidate that compiles needs its own phase budget. `throughput` is one 300 s cap for
   load, compile, warmup and three windows at ~22 s per update; a compile phase cannot live
   inside it.

**Session cost:** 10:38:05–10:52:58 UTC, **893 s held = 0.248 h** of the 1,200 s provider
cap (0.333 h by the declared cap). Phases: hardware 4.18, screen-micro08 15.88 (OOM),
screen-micro04 47.13 (PASS, rejected on memory: 14,134,778,368 B over the 13,291,523,276 B
margin), screen-micro02 50.81, resume 110.16 (PASS), throughput-guard 175.07 (numbers
landed, status FAIL), throughput-compiled 300.00 (cap, no numbers), throughput-prefetch
157.89 (PASS), throughput-prebuilt-repeated `SKIP_BUDGET`.

## Two arithmetic slips in the prose, not in the numbers

The issue brief and the README summarise the record as "127.53 s of measured
windows at 6,106.14 … 24.53 s of wall outside the windows". The record's own
JSON holds timed 128.794 s and wall − timed = 23.264 s, and 786,432 / 128.794 =
6,106.13. The numbers 127.53 and 24.53 differ by 1.27 s that is already inside
the windows: 786,432 / 127.53 = 6,166.86, not 6,106.14. The recorded files are
untouched here; this document states the arithmetic they contain.

## Candidates, priced before they run

Each is pure overhead: the same ids, the same masks, the same counts, the same
arithmetic. None changes the model, objective, corpus, tokenizer, global batch or
micro-batch, so none is a new configuration.

| Candidate | Change | Term it should move | Predicted delta | Numerics |
| --- | --- | --- | ---: | --- |
| `guard` | none — today's shipped path | none (instrument check) | reproduces 5,171.93 ± 2% | bit-identical |
| `fast` | one host synchronize per update instead of 64 (a masked count and an empty-mask guard per micro-step); reserved ids by elementwise comparison instead of the sort-based `torch.isin` | the host-stall part of the stage segment | 0.05–0.4 s/update (0.2–1.9% of wall) if the stall is per-micro-step synchronization; ≈ 0 if H1 is the loader or H2 holds | bit-identical |
| `alloc` | the guarded path under `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` | the allocator term | 0–20% (0–4 s/update), only if H2 holds; ≈ 0 otherwise | bit-identical arithmetic |

Predictions are **ESTIMATE**, from the per-micro-step host work this
implementation performs, not measurements. They are deliberately small: if the
10.45 s per update is not staging, no candidate in this table closes 16%, and
the next batch must attack whatever the profile names.

## What the next session measures

One Colab T4 through the Colab CLI, one private notebook, the frozen recipe (one
untimed warmup, three timed windows of two successful updates) per candidate in
its own process, the existing phase accounting, both poolings, and the existing
85% device-memory margin. In order: hardware, micro-batch screen, resume
continuity, then `guard` (with the profiler pass), `fast` and `alloc`.

Per candidate the evidence records the gate rate and its pooling, the steady and
wall rates and their bands, warmup / timed / untimed seconds, peak allocated and
reserved bytes per device, and **per update** the stage, compute and step
seconds. A candidate that does not fit the 1,100-second internal budget is
recorded `NOT_TRIED_BUDGET`, never inferred.

## What stays UNMEASURED

Real-token throughput and scored-target rates (the bundle is an explicitly
synthetic fixture), paired-T4 scaling, trained-model quality and coherent
conversation, long-run AMP stability beyond six resume updates, full-corpus
validation latency, checkpoint upload and retention, production P0 confidence
intervals, and cross-stack bitwise determinism. A pass on the stop threshold
here is a short screen on one configuration, not a production result.
