# Reviewer pass — `learning-comparison-v2`

Reviewed on 2026-12-04 by one reviewer in this bound worktree, before any v2 run. No
training, no GPU, no Colab session: the only command the pass ran was
`python3 scripts/flop_accounting_v2.py --verify` (pure stdlib, sub-second), which
exited 0 with **15 checks** and the two recorded parameter counts. Nothing was
edited by the reviewer; this file is the disposition.

The pass reviewed `docs/LEARNING_COMPARISON_V2.md` (the frozen contract),
`scripts/flop_accounting_v2.py`, `scripts/learning_comparison.py`,
`tests/test_flop_accounting_v2.py`, the v2 tests in
`tests/test_learning_comparison.py`, and `git diff HEAD`.

## 1. Verdict

**Block the run as it stood; the document's arithmetic passes.** Every claim §0–§13
makes reproduced from its own stated model. `scripts/learning_comparison.py` did not
implement the frozen decision rule or the frozen training cell: it trained an extra
step-matched AR arm, spent the verdict on that arm, and would have overrun the
1,200 s cap with no record written. Four blocking findings, all in the harness, all
fixed here before the session; the doc's numbers changed in three places, each
corrected with its old value named.

## 2. Blocking findings and disposition

**1 — The verdict was computed on the step-matched AR arm, not the FLOP-matched one
(fixed).** `summarize` selected `r['match'] == 'consumed'` for the AR row, and under
`--protocol v2 --match flops` the harness trained AR twice — at 380 and at 598 —
tagging them `consumed` and `estimated-flops`. The report would have compared D1 at
305.66 TFLOP against AR at 194.25 TFLOP, i.e. D1 getting 1.574× the compute: the v1
confound with the sign of the bias reversed. `summarize` now takes `ar_match` and
selects the row the protocol actually compares; `run` passes `estimated-flops` for
v2 and `consumed` for v1, and the record names what it compared in
`summary.ar_match`. Tests: `test_summarize_reads_the_v2_rule_not_the_v1_one`,
`test_v2_summary_reads_the_flop_matched_ar_cell`.

**2 — `--match flops` trained 18 cells, not the doc's 12 (fixed).** The first loop
always trained D1 at 380 and AR at 380; the FLOP arm was added on top. Six seeds ×
three cells is ≈1,495 s against a 1,200 s hard cap, and §8 explicitly rejects the
380-update AR cell ("at 380 the AR arm would have spent only 64 % of its FLOP
budget"). v2 now trains exactly two cells per seed and refuses any other `--match`
before it builds a model or touches the bundle. Test:
`test_v2_refuses_a_step_matched_arm_before_it_trains`.

**3 — No wall-cap enforcement, no incremental record (partly fixed; resume stays
FAAF-3's).** `frozen['wall_cap_seconds']` was read and used nowhere, and the record
was written only after all seeds finished, so an overrun or a Colab death produced
no record at all. `run` now writes the record after every seed's pair and, for v2,
projects the full session from seed 17's measured wall; a projection above the
pre-registered 1,150 s stop writes the record with `stopped` naming the projection
and returns with no verdict. It does **not** halve and continue: seed 17 would then
hold a full-budget pair beside five halved ones, and §7's "never extended after
seeing a partial result" forbids that. The halved budget is revision `v2.1`, a new
frozen revision that `check_v2_arms` accepts (190 / 299) and labels. Full
checkpoint/resume — exact step, `tokens_seen`, shard cursor, scheduler position,
scaler state, RNG — is not implemented here and is stated as FAAF-3's dependency in
§8 rather than claimed. A session that dies still writes what it measured.

**4 — The decision rule was not §7's rule (fixed).** The code required
`(deltas > 0).all()` (6 of 6 positive) and gated on a per-seed bootstrap CI, where
§7 says *at least 5 of 6* seeds positive and *the two-sided 95 % t interval on the
mean of the six per-seed deltas*. No t interval was computed anywhere in the
harness, so the 0.0176 half-width §6 sells the run on was never checked or
recorded. `summarize` now takes `protocol`, computes `t_interval` (t₅ · sd / √6 over
the six deltas), requires 5 of 6 signs and the interval's lower bound above 0 for
`screen-favours-D1`, and records `t_interval`, `seed_signs` and the three §11 stops.
v1's rule is preserved unchanged and the two protocols cannot borrow each other's
bar. Re-running `rescore` on `results_learning_comparison_cpu.json` returns the same
`screen-favours-D1`, the same Δ = +0.284070 and sd = 0.016738.

## 3. Non-blocking findings and disposition

| Finding | Disposition |
|---|---|
| §0 "303 GFLOP per arm per seed" | Corrected to 303 **TFLOP** (3.03e14 FLOP). The 223k tokens and 13.6 updates derived from it were already right. |
| §0 "the 4.043 TFLOP/s rate this repository already measured" | Corrected: 2,970.78 consumed tokens/s is MEASURED, 4.043 TFLOP/s is DERIVED from it through an ESTIMATE FLOP/token. |
| §3.4 "the AR arm gets 1/6.3 of the D1 arm's tokens" | Corrected: 1/4.0. The token ratio is the *training-cost* ratio 196.95 / 49.094 = 4.01, not the inference ratio; D1's per-consumed cost carries the ×2 stream factor. |
| §3.4 "≈6.3× the width (≈22.9M parameters)" and the solver that produced it | Corrected: 4.58× the width (880), 25,640,560 parameters (7.06×), 1.54M tokens/seed, 0.060 tokens per parameter. The solver sized parameters from a per-token cost evaluated at the narrow 192 width and returned an arm 18 % cheaper than the match it claimed; `inference_matched_arm` now scans width, solves the FFN width at each candidate, and accepts only the arm whose *own* inference cost equals D1's — 0.99998×, asserted by `--verify` to 0.01 %. The refusal direction is unchanged: 0.060 is 28× below D1's 1.71. |
| §3.4 "roughly 6× the training budget (≈2 sessions)" | Corrected: giving the wide arm D1's own 1.71 tokens per parameter costs 8.64 PFLOP against D1's 305.7 TFLOP — 28× the FLOPs, ≈1.8 sessions of this size, so the pair is ≈2 sessions. The original "≈2 sessions" was right; the "6×" was not. |
| §0 "15.1 min training + 2 min validation + 2 min overhead" vs §9's 1,200 s | Corrected to 15.0 min training + 3 min validation + 2 min overhead = 20.0 min. |
| §9 validation basis ("≈5.4 TFLOP each, scaled from 353.09 s for 960 contexts at 109.1M") | Corrected: 14 × 240-context evaluations ≈ 56 TFLOP ≈ 14 s at 4.043 TFLOP/s on the 3.6M arm. The 180 s entry is the budget carried, not the estimate; at the 109.1M anchor the same slice would cost 1,236 s. |
| §10 invariant 4 ("scored counters equal across seeds within an arm") | Not corrected in this change; it cannot hold for D1, whose mask generator is seeded per run (`seed + 1000`), and §3.1's "≈0.496" already concedes it. Named here so the session reads invariant 4 as "counters equal across the two arms", not across seeds. |
| §10 invariant 9 ("every record carries a `resumable` field") | `run` never wrote one. The record now carries `stopped` and `unmeasured`; a `resumable` field waits on FAAF-3's checkpoint path, and the doc does not claim it here. |
| `match_ar_width` / `ar_parameter_count` exist twice, with different signatures, in `flop_accounting_v2.py` and `scripts/learning_comparison.py` | Left as it is. The "one implementation" claim in §9 covers the cost terms, which are shared; the width solver is duplicated and should be unified when either side is next touched, not inside this change. |
| `rescore` rebuilt a v2 record's bytes with no `limit` and without `scope_prefix`, and lost its protocol | Fixed: it now reads `protocol` and `validation_contexts` from the record and passes `ar_match` and `scope_prefix` through. |
| `flop_tolerance` is checked against the cost terms but not in the threshold-drift list | It has no top-level counterpart to drift from; it is pinned in `FROZEN['v2']` alone, which is the pin. |

## 4. Numbers recomputed

By hand from the doc's own model, and by `python3 scripts/flop_accounting_v2.py
--verify` (15 checks, exit 0):

| Quantity | Doc | Recomputed |
|---|---:|---:|
| D1 / AR parameters | 3,630,360 / 3,629,760 | identical (AR ffw 499, residual −600) |
| parameter gap | 0.0165 % | 0.01653 % |
| leading / attention / recurrence, D1 | 21.782 / 2.433 / 0.332 | identical (MFLOP) |
| per processed / consumed, D1 | 24.547 / 49.094 | identical |
| leading / attention, AR | 21.779 / 9.446 | identical |
| per processed / consumed, AR | 31.225 / 31.194 | identical |
| ratio, AR updates | 1.5738, 598 | 1.573802, 598.04 → 598 |
| consumed tokens, both arms | 6,225,920 / 9,797,632 | identical |
| training FLOPs per seed | 305.655 / 305.632 TFLOP | identical |
| realised mismatch | 0.00750 % (AR short) | 7.52e-5 |
| tokens per parameter | 1.71 / 2.70 | 1.715 / 2.699 |
| t half-widths, 3 / 6 / 12 seeds | 0.0416 / 0.0176 / 0.0106 | 0.04159 / 0.01757 / 0.01063 |
| inference/generated token, D1 S=8 / S=16 / AR | 65.71 / 131.17 / 10.41 MFLOP | identical |
| inference ratios | 6.31× / 12.60× | 6.3136 / 12.6027 |
| inference-matched arm | *corrected, see §3* | 25,640,560 params, 0.99998×, 0.060 tokens/param |
| v1 record FLOPs (corrected 2026-12-04) | 339,672,268,800 / 174,839,132,160 | matches the stored record |
| 6.91 % / 2.00 % attention share of AR / D1 per processed (v1 config) | — | 0.06909 / 0.02000 |

## 5. What this pass could not check

- **No training.** `train_d1`, `train_ar`, `evaluate`, `unit_nll_d1` and
  `all_blocks_diffusion_mask` were not executed by the reviewer. The claim that
  `unit_nll_d1` computes D1's exact conditional factorisation under full-block
  masking is a reading of the call (`logits_mask=mask, clean_inputs=ids`), not a run.
  The suite that does execute them is green at this head (421 passed, 3 skipped),
  but a CPU suite is not a T4 number and certifies no arm.
- **The T4 anchors.** The reviewer read the two counts through `--verify`; the
  2,970.78 consumed tokens/s and 5,941.56 processed tokens/s were taken as MEASURED
  on the doc's word, and 4.043 TFLOP/s is DERIVED from them, not measured.
- **The v2 seed sd.** 0.0167 is three v1 seeds at 30 updates. Whether it holds at
  380/598 updates is a prior; §6 says so, and a 0.04 or larger v2 sd makes the
  verdict `unmeasured` by construction (§11.2, now computed and recorded).
- **Cost-model realism.** Every FLOP number is an ESTIMATE by construction. The pass
  checked the arithmetic, not that `6N + 12·d·L_a·L̄ + 6·H·d_k·d_v` tracks a real T4
  step at 3.6M parameters.
- **The run-level stop path.** The wall projection, the incremental write and the
  `stopped` record are covered by reading and by unit-level tests, not by a v2 run:
  the training-v1 bundle is not on this device, so `run --protocol v2` can only be
  exercised as far as `resolve_frozen`'s refusal. A session is the first thing that
  reaches the projection code, and if it stops there, that stop is the evidence.
