# Matched-compute learning comparison: D1 hybrid vs a causal AR baseline

**Protocol version `learning-comparison-v1`, frozen 2026-12-04, before any
three-seed screen result exists.** The revision history is part of the record:

1. The protocol was committed at a 60-step budget while no held-out number from
   either arm existed. The numbers available then are still the only pre-result
   numbers: the fixture's statistics, both arms' parameter counts (MEASURED by
   instantiating the models on CPU), and one arm's step time from a five-step
   correctness probe that crashed before any evaluation.
2. The first arm pair at 60 steps then measured 188 s wall, which projected the
   three-seed screen to about 564 s and fired this document's own budget clause.
   That pair's held-out numbers exist and are disclosed in full in §5 and in
   `results_learning_comparison_cpu.json`; by the clause they contribute **no
   verdict**.
3. This revision records the 30-step budget that clause mandates, **before** any
   three-seed result. No margin, seed, sample size or metric changed — only the
   step count, which the clause pre-authorised.

The question PROJECT_PLAN leaves open is whether the D1 forward-GDN/block-attention
hybrid is the right seed for the agreed general-purpose base. This document
specifies the bounded, matched-compute learning comparison that PROJECT_PLAN
demands before that choice, including the conventional autoregressive baseline it
requires. It is a **screen**: it can reject an arm and it cannot certify one.

## 1. The claim under test

**Claim:** at matched parameter count and matched consumed corpus tokens, the D1
all-block hybrid learns a better model of held-out text than a conventional causal
AR transformer.

"Better model of held-out text" is operationalised in §4. The claim is *not* that
D1 generates better code, follows instructions better, or decodes faster; those
are separate measurements with separate gates. A screen result here cannot be
promoted into a statement about the general base beyond the scale and fixture it
was measured on.

Prior evidence, for context only: D1's dense all-block supervision measured
**1,473.20 scored targets/s** against the frontier baseline's **246** on one T4
(a **6.0×** supervision-throughput result), and the two-T4 dense path is still
**UNMEASURED**. None of that is learning evidence, and nothing in this document
re-reads it as such.

## 2. The two arms

**Scale, before anything else: this is a synthetic `smoke_only` fixture at 0.89M
parameters, 30 steps and 3 seeds.** It is a screen, not a learning result, and
every verdict below is scoped to exactly those four facts.

| | Arm A — D1 hybrid | Arm B — causal AR baseline |
|---|---|---|
| Mixer | 4 layers, attention at every 4th (GQA), forward GDN elsewhere | 4 layers, all causal multi-head attention |
| Positions | none (NoPE), block-causal | rotary (RoPE), strictly causal |
| FFN | SwiGLU, hidden 352 | SwiGLU, hidden 344 |
| Embeddings | tied 768 × 128 | tied 768 × 128 |
| Norm | pre-norm RMSNorm ε=1e-5 | pre-norm RMSNorm ε=1e-5 |
| Parameters | **890,700** | **889,984** |
| Objective | all-block blockwise masked CE, mask ratio U(0.10, 0.90) per row | shifted next-token CE |
| Context / block | 128 tokens / block 16 | 128 tokens |
| Backend | `chunk` (plain-PyTorch CUDA/CPU chunked GDN, version 2) | plain PyTorch |

The AR arm's hidden width is **solved** from the D1 parameter count, not tuned:
with width, depth, vocabulary and tied embeddings held equal, the count is linear
in the FFN hidden width, so 344 is the nearest integer width. The resulting gap is
**0.081%**, inside the frozen 1% tolerance; the harness refuses any pairing above
that tolerance.

`chunk` is chosen over the `torch` reference recurrence because it is the
implementation the T4 path uses and it passes the same parity contract; it is not
a claim of CUDA execution. This device has no GPU, and both arms run FP32 on CPU.

## 3. What is matched, and what cannot be

**Matched exactly:**

- Tokenizer: one 768-entry byte-level BPE, one `tokenizer.json` (`sha256` recorded
  in the run record); no arm gets a different tokenization.
- Data order: a single materialised list of batches, hashed (`data_order_sha256`)
  and fed byte-for-byte to both arms; `compare` refuses two records whose
  tokenizer or data-order hashes differ.
- Consumed corpus tokens: identical per run (steps × micro-batch × context).
- Seeds: the same seed list initialises both arms in the same order.
- Optimizer: the repo's AdamW grouping (weight decay on matrices only, not norms,
  biases, embeddings or positions), `betas=(0.9, 0.95)`, `eps=1e-8`.
- LR schedule shape: the repo's linear warmup then cosine decay to 10% of peak,
  warmup 6% of steps, peak 3e-4.
- Gradient clipping: 1.0, both arms, same position in the step.

**Cannot be matched, and is reported rather than hidden:**

- **FLOPs per consumed token.** D1 all-block processes two streams (processed =
  2 × consumed) and pays for a chunked recurrent scan; AR processes each token
  once with quadratic attention. Matching consumed tokens therefore gives D1
  about twice the model passes per step, so any D1 win on the primary pair is
  confounded with about twice the compute and is not a sample-efficiency result.
  A secondary arm pair matches the estimated training FLOPs instead; at v1 it is
  reported without a decision rule, because one seed list at this scale cannot
  separate the arms at matched FLOPs and pretending otherwise would turn an
  ESTIMATE into a verdict.
  Every FLOP number here is an **ESTIMATE**.

  **Corrected 2026-12-04 — the conditioning estimate, not a measured number.**
  This paragraph said the secondary pair matched "the leading-term FLOP estimate
  `6 · parameters · processed tokens`". That estimate was wrong and is no longer
  what `scripts/learning_comparison.py` computes: it counts only the leading term,
  and at this configuration the term it omits is 6.91 % of AR's per-processed cost
  against 2.00 % of D1's, so it biases a matched-FLOP pairing against the arm with
  more attention layers. The harness now
  calls the three-term model in
  `scripts/flop_accounting_v2.py::training_flops_per_processed_token` — the same
  function `docs/LEARNING_COMPARISON_V2.md` §3.2 is built on — and the two
  `estimated_train_flops` values in `results_learning_comparison_cpu.json` were
  re-derived with it: D1 328,347,648,000 → 339,672,268,800 (+3.45 %) and AR
  162,760,273,920 → 174,839,132,160 (+7.42 %). No held-out number, margin, seed,
  bar or verdict in this document changes; the record carries a `corrections` entry
  naming both old and new values.
- **Wall time and memory.** CPU wall time is MEASURED per arm and per seed and
  reported; it is not a T4 number and not a throughput result.
- **Objective.** Masked block CE and causal CE are different losses; §4 is the
  only legitimate bridge between them.
- **Within-block conditioning at evaluation.** See §4's stated limitation.
- **Supervised tokens per consumed token.** All-block D1 scores ≈ 0.496 of
  consumed; AR scores 1 − 1/L of consumed. At matched consumed tokens the arms do
  different amounts of supervised work; both counts are logged.

## 4. The common measure: bits per byte on identical held-out bytes

A masked CE and a causal CE are not comparable numbers. The common measure is
**bits per byte of held-out UTF-8 text**:

```
BPB(model) = (Σ NLL in nats over scored positions) / (ln 2 · Σ UTF-8 bytes at those positions)
```

Both arms score **exactly the same positions and therefore the same bytes**:

- Scored positions are whole blocks after the first: positions `16 … 127` of every
  held-out sequence. Block 0 has no clean prefix, so D1 cannot predict it; the AR
  arm drops the identical positions.
- EOS (`id 1`) is excluded from both the NLL and the byte count: a document
  boundary is not a text byte, and counting its probability against zero bytes
  would make the denominator depend on document length rather than on text.
- Bytes per token come from the bundle tokenizer's own decoder, so the denominator
  is the true UTF-8 byte length, not a token count.

D1's likelihood is its **exact** conditional factorisation under full-block
masking: with every position of block *b* masked, it predicts each token from the
clean blocks strictly before *b*, and the block's positions are conditionally
independent given that prefix. AR's is its exact causal factorisation. Both are
normalised likelihoods of the same bytes, which is what makes BPB a valid
comparison; a *partially* masked D1 evaluation would instead be a pseudo-likelihood
and is **not** used anywhere in this protocol.

**What this measure misses.** Behaviour is not likelihood. A lower BPB does not
imply better instruction following, better code, honest uncertainty or usable
sampling, and the frozen decode policy is not exercised. The measure also
handicaps D1 in one direction and flatters it in another:

- *Limitation (against D1 at eval).* Full-block masking is the most extreme point
  of D1's training mask distribution (which tops out at 0.90), and the
  independence assumption discards within-block dependencies that a proper joint
  model could use. A D1 **loss** is therefore not conclusive evidence that the
  architecture is worse at generation; a D1 **win** is the conservative direction.
- *Limitation (for D1 at eval).* Nothing here credits D1's inference protocol
  (block-parallel decoding, prefix caches). That is a separate speed question.

**Behavioural pairing.** The behavioural leg exists: the frozen base feasibility
suite in [`docs/FEASIBILITY_SUITE.md`](FEASIBILITY_SUITE.md), cases and gates as
data in [`feasibility/v1/`](../feasibility/v1/), protocol id
`feasibility-eval-v1` (cases version `feasibility-v1`, extraction policy
`feasibility-extract-v1`, scoring policy `feasibility-score-v1`, manifest
fingerprint `1cfe72c84af2b7bff50fec89f109cf5dbc93573641eac64d34ad0ed369898ed7`,
gates 9 coherence / 5 retention / 8 uncertainty). The packing and audit paths
refuse any prepared corpus carrying a case from that directory, so a feasibility
score is never graded on text the arms trained on.

Each arm's checkpoint is scored by that suite's own criteria and reported **beside**
BPB, and behaves the same way in the decision: it **never** enters or overrides
§5's rule. The suite is greedy-decoded at 1024 context under `feasibility-eval-v1`;
at this screen's 0.89M parameters and 128-token context those settings are outside
what this fixture trains, so the pairing is reported as its own
`feasibility-eval-v1` verdict and the scale mismatch is stated in the row rather
than averaged away. No case is tuned against either arm, and no case text is
changed by this thread — the manifest is immutable and a changed case file is a
new version directory.

## 5. Decision rule, sample size, falsification

**Fixed in advance.** These are the only outcomes this screen can return. Every
verdict row names its conditions: **synthetic `smoke_only` fixture, 0.89M
parameters, 30 steps, 3 seeds.**

First a gate that has nothing to do with the comparison. 0.89M parameters and 30
steps may not move either arm past low-order statistics, and a difference between
two barely-moved arms measures their initialisations, not their architectures.

**Learning floor (pre-registered).** A byte-level unigram fitted on the training
split only, evaluated on the identical scored held-out bytes, gives
`floor_bpb`, the bits per byte obtainable from byte frequency alone (add-0.5
smoothing over 256 byte values, fixed). Each arm must land at least **0.10
bits/byte below `floor_bpb`**. If either arm does not, the verdict is
`unmeasured` — recorded as "no learning at this budget", **not** `inconclusive` —
and no architecture statement of any kind is made.

Only if both arms clear the floor do the comparison rows apply:

| Outcome | Condition |
|---|---|
| `unmeasured` | either arm is not at least 0.10 bits/byte below the byte-unigram floor: "no learning at this budget", no architecture statement |
| `screen-favours-D1` | mean paired Δ ≥ **+0.02 bits/byte**, every seed Δ > 0, and every within-run 95% bootstrap CI excludes 0 |
| `screen-rejects-D1` | mean paired Δ ≤ **−0.02 bits/byte**, every seed Δ < 0, and every within-run 95% bootstrap CI excludes 0 |
| `inconclusive` | anything else |

**What `screen-favours-D1` does and does not mean — read this before quoting it.**
At matched *consumed* tokens, all-block D1 passes two streams through the model
and so processes ≈2× the tokens per step that the AR arm does. A D1 win on the
primary pair is therefore **confounded with about twice the training compute**,
and is **not evidence of sample efficiency** — it is one architecture given
roughly twice the work winning by less than one might hope. `screen-rejects-D1` is
the stronger result for exactly that reason: the AR baseline wins *while* D1 is
spending ≈2× compute. A D1 win on the primary matched-consumed pair may not be
quoted as evidence that D1 is the better seed; only the FLOP-matched pair could
support that, and at v1 it carries **no decision rule** — it is reported beside
the primary result and interpreted at v2 or not at all.

Δ is defined as **BPB(AR) − BPB(D1)**, so positive favours D1. The margin is
0.02 bits/byte, which is ≈0.08 bits/token at the fixture's measured 4.07
bytes/token. It is a screening bar chosen to make a rejection meaningful, not a
claim that 0.02 is the smallest effect worth having.

**`screen-favours-D1` is not a certification.** Even that outcome may only say
"the CPU screen did not reject D1"; the architecture choice needs the GPU-scale
matched run. Only `screen-rejects-D1` carries decision weight, and only for the
scale and fixture measured. By the shortlist's standing rule a comparison run is a
Track B/C experiment and needs a reviewer pass before it executes.

**Sample size (frozen):** 3 seeds `{17, 23, 29}`; **30** optimizer steps per arm
per seed (reduced from 60 by the budget clause below, before any three-seed
result); micro-batch 8; context 128; 800 held-out sequences = 102,400 held-out
tokens; 89,007 scored tokens (EOS-excluded, MEASURED) ≈ 362,000 scored bytes
(DERIVED). Within-run uncertainty is a paired bootstrap over the 800 units
(2,000 resamples, fixed seed); across seeds the spread is reported and the rule
requires sign agreement in all three.

**What would falsify "D1 is a better seed"?** `screen-rejects-D1`: the AR arm
reaches at least 0.02 bits/byte lower held-out BPB at matched parameters and
matched consumed tokens, in every seed, with every CI excluding zero. Symmetrically,
the claim is *not* supported — though not falsified — whenever the effect is inside
±0.02 or the seeds disagree.

**Budget clause (pre-registered).** The full two-arm, three-seed screen must finish
inside **360 s wall** on this device. If the first arm pair projects past that, the
run is killed, `steps` is halved and the reduced budget is recorded as a new frozen
revision before any rerun. No result from an over-budget run is reported.

**Executed as written.** The first arm pair at 60 steps measured **188 s wall**
(D1 train 96.66 s, AR train 23.86 s, remainder fixture load and evaluation), so the
three-seed screen projected to about 564 s and the clause fired. `steps` is halved
to **30**, and the 30-step budget is this revision's frozen sample size: 3 seeds ×
30 steps × micro-batch 8 × context 128 = **30,720 consumed tokens per arm per
seed**, 184,320 consumed tokens across the screen. The scored counts are then
reported from the run, not derived: D1 scored 15,118–15,432 tokens per seed
(MEASURED, 0.4921–0.5023 of consumed) and AR scored 30,480 per seed (MEASURED,
consumed minus one token per row). The 60-step run is retained in the record as an over-budget probe and
contributes no verdict. The FLOP-matched secondary pair is **skipped at v1** for the
same budget: at 30 steps it would roughly double the session, and it carries no
decision rule. Its skip is reported, not silently dropped.

### Result, from the record

`results_learning_comparison_cpu.json`, `match: consumed`. BPB in bits/byte on the
identical 89,007 held-out tokens / 361,378 bytes; Δ is the difference of the arms'
aggregate BPB and the bootstrap resamples that same quantity (per-unit bytes and
NLL reconstructed from the pinned bundle, checked against each row's aggregate to
1e-9). All numbers MEASURED on CPU.

| seed | D1 BPB | AR BPB | paired Δ = BPB(AR) − BPB(D1) | 95% bootstrap CI |
|---|---:|---:|---:|---|
| 17 | 1.6980 | 1.9959 | **+0.2979** | [0.2904, 0.3052] |
| 23 | 1.6981 | 1.9869 | **+0.2888** | [0.2802, 0.2973] |
| 29 | 1.7167 | 1.9822 | **+0.2655** | [0.2594, 0.2713] |

Mean Δ = **+0.2841 bits/byte**, seed sd 0.0167. Every seed positive, every CI
excluding zero, mean above the +0.02 margin, and both arms more than 2.5 bits below
the byte-unigram floor of 4.5671 (margins 2.87 and 2.58 against 0.10). The rule
therefore returns **`screen-favours-D1`** at this scope: synthetic `smoke_only`
fixture, 0.89M parameters, 30 steps, 3 seeds.

**What this does not mean.** D1 processed 61,440 tokens per step against AR's
30,480 — about twice the compute — so this win is confounded with compute and is
**not evidence of sample efficiency**, and it **does not authorise the architecture
choice**. The symmetry the document fixed in advance is the one that binds: at
matched consumed tokens D1 spends ≈2×, so only the rejects case could have carried
decision weight, and it did not occur. The FLOP-matched pair is skipped at v1 and
is explicitly non-arbitrating: it has no decision rule here.

**Why the gap is this large at 30 steps — not established.** Both arms sit far
above any converged BPB for this fixture, so most of a 0.284 difference is early
training speed rather than a settled capability gap. The record cannot separate
that from a real architectural effect, and the synthetic fixture's strong local
structure is a plausible contributor. That attribution is **UNMEASURED**; the
number is a screen result at one fixture and 0.89M parameters and must not be
extrapolated to the ~109.1M class or to natural text.

**One correction, on the record.** The first summary of this run inverted the
sign: it bootstrapped per-unit `AR − D1` deltas while reporting `D1 − AR`, and
thresholded the second, so the verdict read `screen-rejects-D1` while every CI was
positive. `rescore` recomputed the verdict from the stored per-arm evaluations with
no training; the corrected record carries a `corrections` entry naming both
decisions. Margins, seeds, sample size, floor and step budget are unchanged.

## 6. The fixture, and why it is not the corpus

`fixtures/learning-comparison/v1/` is generated by
`scripts/build_learning_fixture.py` from a seeded RNG: web-like prose, Python-like
code and worked arithmetic, packed into the real `training-mixture/v1` layout with
a seeded 20-sequence mixture cycle (10 code / 7 web / 3 math), and marked
`smoke_only: true`. The repo's own `load_manifest`/`ShardLoader` validate it
exactly as they validate training-v1; the training bundle is never touched.

- 768-entry byte-level BPE, trained on the fixture only; **4.07 bytes/token**
  (MEASURED on 2,048 held-out tokens).
- 409,600 training tokens (3,200 sequences), 102,400 held-out tokens (800
  sequences). This is **fixture** scale: a screen, not a pretraining budget.
- Exact hashes are pinned in `scripts/learning_comparison.py::FROZEN` and checked
  on every run; a different bundle is refused unless explicitly labelled
  exploratory.

Limits stated plainly: the text is synthetic, so its BPB floor is not natural-text
BPB and neither arm's absolute number transfers; the mixture is not the
project's agreed mixture; no contamination analysis is meaningful or claimed here.
Sun et al.-style transfer is not claimed in either direction.

## 7. Token accounting, and the 0.496 vs 0.015 conflict

The shortlist flags a scored-target-ratio conflict "0.496 vs 0.015 of consumed"
and forbids trusting a budget that mixes scoring styles. Resolved from this
repository's own recorded runs:

| Supervision | Source | scored / consumed | scored / processed |
|---|---|---:|---:|
| Dense all-block, micro 2, T4 | `.verify/d1-dense/budget-scenarios.json` | **0.4959** | 0.2480 |
| Frontier, micro 8, T4 (three windows) | `.verify/d1-t4-speed/p0.json` | **0.0157** (0.01567–0.01578) | 0.0302–0.0308 |

**Verdict: both figures are correct, and neither is a project constant.** They
are properties of the objective. All-block supervision scores every noisy block
from a shared clean prefix, so under U(0.10, 0.90) masking it scores ≈ half of
consumed tokens and its processed count is exactly 2× consumed. Frontier
supervision selects one 32-token block per 1,024-token context and masks ≈half of
it, so it scores ≈1/64 of consumed tokens — about 32× less. Mixing them changes a
100M-consumed-token budget by a factor of ~32 in scored targets; the arithmetic
must name which denominator it means. `scripts/learning_comparison.py accounting`
re-derives both ratios from the logs and re-measures the all-block ratio on the
fixture, and the test suite pins the two modes' invariants.

Counters, as this repo defines them: **consumed** = tokens drawn from the loader
(including hidden future tokens); **processed** = tokens passed through the model
(both streams, for all-block); **scored** = masked targets contributing to the
loss. Parameters, unique corpus tokens and consumed tokens are separate again and
are never collapsed into one number.

## 8. Running it

```bash
# CPU-scale screen (no GPU, one process, one torch thread)
. .venv/bin/activate
OMP_NUM_THREADS=1 python -m scripts.learning_comparison run \
  --bundle fixtures/learning-comparison/v1 --out results_learning_comparison_cpu.json \
  --threads 1 --match both

# Ratio reconciliation only, no training
OMP_NUM_THREADS=1 python -m scripts.learning_comparison accounting \
  --bundle fixtures/learning-comparison/v1

# Refuse two records that are not comparable before differencing them
python -m scripts.learning_comparison compare --a A.json --b B.json
```

Every record carries the exact config beside every number, the fixture and
tokenizer hashes, the data-order hash, library versions and the CPU/thread
setting, and an `unmeasured` list.

## 9. The GPU comparison that comes later

This CPU screen cannot decide the architecture. The GPU-scale matched run is a
**separate protocol revision** (`learning-comparison-v2`): it needs the real
training-v1 or agreed broad-base bundle, a matched parameter count in the
documented ~109.1M class, a matched consumed-token budget chosen from measured T4
rates, and its own frozen file. It is **not authorized** by this document, it
requires the reviewer pass and a Kaggle quota reservation, and its scale is the
person's decision. The command it will run, once frozen, is:

```bash
colab run --gpu T4 python -m scripts.learning_comparison run \
  --bundle <verified-bundle> --out results_learning_comparison_gpu.json \
  --threads 1 --match both --allow-unfrozen-fixture --protocol v2
```

Nothing about its outcome is claimed here. Dense two-T4 throughput, resume and
quality remain **UNMEASURED**.

## 10. Open decisions this document does not make

- Corpus, mixture and tokenizer for the general base (PROJECT_PLAN's open item).
- The consumed-token budget for any real comparison, which depends on measured T4
  rates under the selected supervision.
- Whether a behavioural suite result may ever enter the architecture decision, and
  with what margin.
- Model size: this screen is deliberately at 0.89M parameters and says nothing
  about the 109.1M class.
