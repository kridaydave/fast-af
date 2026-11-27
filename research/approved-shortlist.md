# Approved shortlist (2026-11-27)

Design-only triage. The user reviewed all 36 ideas from the three research waves
([issue4-verification-and-t4-designs.md](issue4-verification-and-t4-designs.md),
[crazy-ideas-roundup.md](crazy-ideas-roundup.md),
[wave3-designs.md](wave3-designs.md)) and gave verdicts. Nothing here has been run.

**Score: 21 kept, 2 dropped, 3 reclassified, 10 blocked on a trained model.**

## Dropped

| # | Idea | Why |
|---|---|---|
| 9 | Python-only corpus | "Fuck no" — risks general intelligence for speed |
| 21 | Small RL finishing step | "nah" — risky, low odds |
| 15 | Problem statements only | "Hmm" — small win, makes benchmarks less trustworthy |
| 31 | Learned optimizer | Reviewer-forbidden; its qualification job already exceeds the 20-min cap |
| 32 | Ternary-from-scratch / low-precision training | No clear win without a custom CUDA kernel |

## Reclassified

- **#12 deliberate contamination** — not a model improvement; it is an *eval audit*: feed the model exam answers on purpose and check whether the evals notice. If they don't, the evals are broken. One small run, done early.
- **#24 weight grafting** — optional at best. Headline remains a from-scratch model ("my own model"); grafting only as a later comparison arm.
- **#35 MoE routing variants** — folded into #23 (MoE + Muon).
- **#34 pipeline two-GPU** — blocked behind two-GPU qualification; it is the reward for that test, not a separate idea.
- **#36 hostile reviewers** — not an experiment; a standing process. Reuse before any real run.

## Track A — no training needed at all

| # | Idea | Est. cost | FAIL bar (from design) |
|---|---|---|---|
| 3 | Attention KV eviction parity probe (128-window + 4 sinks) | ~1 min | <90% top-1 parity on random weights |
| 1 | Cached-mask skip (bit-identical variant, lossless on greedy) | ~15 min | any token mismatch in 8,192, or <15% fewer forwards |
| 7 | Retrieval / search-table floor | small | the bar to beat, not an experiment |

## Track B — inside the first training runs

| # | Idea | Est. cost | Notes |
|---|---|---|---|
| 17 | Broad data mix | — | This is the main P1 plan itself |
| 18 | Noise-level loss weighting | ~60 min | Reviewer pick #2 |
| 19 | Hard-first batch-coherent corruption | 19.3 h; 1.87 h screen first | Reviewer pick #3; distinct from the existing mask twin |
| 10 | Hard-tokens-only variant | 1 arm | Watch forgetting on easy text |
| 11 | Repeat 10M tokens ×10 variant | 1 arm | Watch val-vs-real divergence (overfit) |
| 22 | Block-type LR multipliers (GDN vs attention) | ~3.7 h | ≥0.005 nats bar |
| 16 | Retrain tokenizer (64k, FFN 1728→1061) | 11.1–12.0 h | Must win in nats per raw byte, not per token |
| 23 | MoE + Muon | large | Needs two-GPU qualification first |
| 12 | Cheat-on-purpose eval audit | 1 small run | Early; if evals don't catch it, fix evals |

## Track C — blocked until a trained D1 checkpoint exists

#2 learned early exit (641-param probe, ~11 min job) · #4 zero-training layer looping ·
#6 state quantization · #8 pipeline two-GPU (also needs qualification) ·
#25 model soup · #26 prefix tuning · #27 shared-body LoRAs · #28 architecture RNG search ·
#29 ternary weights (maybe) · #30 denoiser filter · #33 GDN mechanism ablations.

## Standing rules

- Every run reports ESTIMATE vs MEASURED; paper/vendor numbers never count as fast-af results.
- HumanEval stays sealed until final eval; anything touching benchmark data needs the contamination gate first.
- Config anchors: 2,970.78 consumed tok/s / 1,473.20 scored / 7.58 GiB (dense all-block, micro 2);
  15,308 consumed / 8,436 processed (frontier). State the config with every number.
- Resolve the scored-target-ratio conflict (0.496 vs 0.015 of consumed) before trusting any budget
  that mixes scoring styles.
- Reviewer pass before any Track B/C run.
