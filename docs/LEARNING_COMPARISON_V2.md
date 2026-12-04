# Learning comparison v2 — D1 vs a causal AR baseline at matched total training FLOPs

**Protocol `learning-comparison-v2`, frozen 2026-12-04, before any v2 result exists.**
This document is a **design, not an authorisation**. Nothing in it has been run: no
v2 training, no GPU session, no v2 held-out number. It is the artifact the reviewer
pass reviews and the person approves as one reserved Colab session. Every number is
labelled **MEASURED**, **DERIVED** or **ESTIMATE** with its source; where a number is
not measured the sentence says so and names what would have to be measured.

It exists because v1 could not answer its own question. The v1 CPU screen returned
`screen-favours-D1` at Δ = +0.2841 bits/byte, but D1 processed 61,440 tokens per step
against AR's 30,480 — about twice the compute — so the result is confounded with
compute and carries **no decision weight**
([`docs/LEARNING_COMPARISON.md`](LEARNING_COMPARISON.md) §5, `results_learning_comparison_cpu.json`).
v2 removes that confound by matching total training FLOPs instead of steps, at a
scale one 20-minute T4 session can reach.

## 0. What the person is being asked to approve

**One Colab T4 session of about 20 minutes, six seeds, both arms, 3,630,360
parameters each, context 1024, block 32, 380 D1 updates and 598 AR updates per
seed.** ESTIMATE: 15.1 minutes of training plus 2 minutes of validation and 2
minutes of overhead at the 4.043 TFLOP/s rate this repository already measured on
a T4 (`scripts/flop_accounting_v2.py`; anchor MEASURED below). The twelve runs
*sum* 96.1M consumed tokens, but that is six passes over the same prefix, not six
passes over the corpus: the six seeds share one hashed batch list, so the unique
corpus each seed reads is its own arm's prefix — 9,797,632 tokens for the AR arm,
**21,417,871 bytes, 6.64 % of the training-v1 corpus by bytes** (DERIVED, §8.1). The
earlier 12.57 % counted the same text with the 32k v1 tokenizer, which reads these
bytes as 77,941,965 tokens; the 768-entry vocabulary the arms are built for reads
them as 147,538,922 (§8.1). The corpus itself is read once, with no repetition and
no epoch.
The data *order* is shared across the six seeds by design — v1's convention, one
fixed hashed batch list — so the six seeds measure initialisation spread, not data
spread, and that is what §6's seed sd is a spread over.

**The ~109.1M class does not fit and is not proposed.** One 20-minute session of
training at the measured dense all-block T4 rate of 2,970.78 consumed tokens/s buys
a FLOP-matched pair at 109.1M parameters 303 TFLOP per arm per seed at six seeds —
D1 223k consumed tokens, **13.6 updates** — and the 380-update budget this document
specifies would need **about 28 sessions**, or 14 at three seeds (ESTIMATE,
`scripts/flop_accounting_v2.py`, `anchor_scale_cell`). A 13-update run at 109.1M is
not a learning result, so this document does not spend a session producing one.

What the session buys is a **decision about the base seed at 3.6M parameters**: the
largest scale at which six seeds still give the slower arm 1.71 tokens per parameter
inside the wall cap. What it costs in resolving power is stated in §6 and §7, and
the scale limits are stated in §1 rather than implied.

## 1. The question, stated so a loss is informative

**Claim under test.** At matched parameter count and matched **total training
FLOPs**, on this repository's own corpus, the D1 forward-GDN / block-attention
hybrid reaches better held-out bits/byte than a conventional causal AR transformer
of the same size.

The claim is not about generation quality, instruction following, HumanEval, decode
speed or wall-clock throughput. It is one quantity: held-out text likelihood per
training FLOP.

**Why a loss is informative.** At matched FLOPs the two arms do *not* see the same
number of tokens: D1 costs 49.094 MFLOP per consumed token against AR's 31.194, a
ratio of **1.574**, because all-block supervision passes clean and noisy streams
through the model on every step (DERIVED, §3). So the AR arm consumes 1.574× as many
unique tokens for the same training compute. That fixes the reading of both outcomes
in advance:

- **A D1 win** happens *despite* a 1.574× data deficit. That is a strong statement
  about quality per training FLOP and the direction the architecture is betting on.
- **A D1 loss** says the per-token advantage D1 shows at matched tokens (v1's
  +0.2841, confounded, at 0.89M parameters) does not survive the 1.574× token
  multiplier at this scale. It is evidence about the *objective's* FLOP allocation at
  3.6M, not proof that the architecture is worse at every scale, and the document
  says so in the verdict itself rather than in a footnote. It is still a loss for the
  claim as written: the claim is *per FLOP*, and a per-FLOP screen that loses loses.

**What this scale can see.** Both arms are at 1.71 and 2.70 tokens per parameter, so
both are early in training and far from any converged bits/byte. The comparison is
therefore about early-training compute efficiency at one width, one depth, one
context and one data mixture. It can see a difference in the *slope* of learning per
FLOP at this scale, and it can see a failure to learn at all.

**What it cannot see.** It cannot see: quality at 109.1M parameters or at
pretraining token budgets; behaviour of any kind — HumanEval stays sealed
(`research/approved-shortlist.md`), and the frozen feasibility suite's gates are
reported separately and never arbitrate (§7); decode speed, where D1's structural
cost is stated as a ratio in §3 and no wall-clock claim is made; converged quality,
since neither arm converges; other contexts, other mixtures, other masking
objectives; and long-context behaviour, because context 1024 is the pilot's context
and the block-causal attention at block 32 is exactly the regime where D1's
inference tax lives. Any of those is a separate frozen revision, not a widened v2.

## 2. The two arms

| | Arm A — D1 hybrid | Arm B — causal AR baseline |
|---|---|---|
| Depth / width | 8 blocks, d_model 192 | 8 blocks, d_model 192 |
| Mixers | forward GDN at 6 blocks; attention at blocks 4 and 8 | causal multi-head attention at all 8 |
| Attention | 4 query heads, 2 KV heads, head_dim 48 | 4 heads, head_dim 48 |
| GDN | 2 heads; key dim 48, value dim 96 | — |
| Convolution | causal depthwise, width 4, on projected q/k/v | — |
| Positions | none (NoPE), block-causal | rotary (RoPE), strictly causal |
| FFN | SwiGLU, hidden 512 | SwiGLU, hidden **499** |
| Embeddings | tied 768 × 192 | tied 768 × 192 |
| Norm | pre-norm RMSNorm ε=1e-5 | pre-norm RMSNorm ε=1e-5 |
| Parameters | **3,630,360** | **3,629,760** |
| Objective | all-block blockwise masked CE, mask ratio U(0.10, 0.90) per row | shifted next-token CE |
| Context / block | 1024 / 32 | 1024 |
| Backend | `chunk` (plain-PyTorch chunked GDN, version 2) | plain PyTorch |

Every structural choice of `configs/d1.json` is preserved at 1/3.33 the width and
half the depth: same 4-block attention cadence, same FFN ratio (2.67 against 2.70),
same tied embeddings, same NoPE, same GQA shape. GDN key and value widths are
rounded to multiples of 16 (48 and 96 against the default's ratios of 0.20 and 0.40),
which is a rounding, not a tuning choice. The AR arm's FFN width is **solved**, not
tuned — the harness's own `match_ar_width` scans widths and returns the closest
count, giving 499 with a residual of **−600 parameters (0.0165 %)**, far inside the
frozen 1 % tolerance that `scripts/learning_comparison.py` enforces and refuses
beyond.

Both parameter counts are closed-form DERIVED and the formula is pinned to two
counts this repository already measured: 109,137,632 for `configs/d1.json`
(`.verify/d1-implementation/full-model-cpu.json`) and 890,700 for the v1 screen
(`results_learning_comparison_cpu.json`). `scripts/flop_accounting_v2.py` asserts
both before printing anything.

`chunk` is the backend the T4 path uses and the one that passed the 200-attempt P0
gate; choosing it is not a CUDA execution claim. This document does not run
anything, and no arm here is claimed to have executed.

## 3. The FLOP accounting, closed form and shown

### 3.1 Counters, as this repository defines them

- **consumed** — tokens drawn from the loader, including hidden future tokens.
- **processed** — tokens passed through the model. All-block passes two streams
  (clean prefix, noisy block), so D1's processed = 2 × consumed exactly. The AR arm
  shifts targets by one, so its processed = consumed − one per row.
- **scored** — masked active-block targets contributing to the loss. Under
  all-block *training* supervision D1 scores ≈0.496 of consumed (MEASURED 0.4959 on
  the T4); the AR arm scores every shifted target, 1023/1024 of consumed. Those two
  ratios are properties of the two objectives and are never mixed in one budget. The
  shortlist's 0.0157 figure is a third objective — D1's *frontier* supervision, one
  32-token block per 1,024-token context — which v2 does not run and does not quote
  as the AR arm's density.

### 3.2 Training FLOPs per processed token

Three terms, each from the arm's own config:

```
leading      = 6 · N                                  forward 2N + backward 4N
attention    = 12 · d_model · L_attn · L̄               (QK + AV) × 3 phases, per attention layer
recurrence   = 6 · H_gdn · d_k · d_v · L_gdn           delta-rule state update, GDN blocks summed
```

with `L̄` the mean number of keys a query mixes over. Strictly causal attention
mixes `t + 1` keys at position `t`, so `L̄ = (context + 1) / 2`; D1's attention
layers admit every key block at or before the query's block, so `L̄ = (context +
block) / 2`. At context 1024, block 32 those are 512.5 and 528.

| | D1 | AR |
|---|---:|---:|
| N (parameters) | 3,630,360 | 3,629,760 |
| leading term | 21.782 MFLOP | 21.779 MFLOP |
| attention term | 2.433 MFLOP | 9.446 MFLOP |
| recurrence term | 0.332 MFLOP | 0 |
| **per processed token** | **24.547 MFLOP** | **31.225 MFLOP** |
| × stream factor | 2 (clean + noisy) | 1023/1024 |
| **per consumed token** | **49.094 MFLOP** | **31.194 MFLOP** |

All cells DERIVED from the configs above by `scripts/flop_accounting_v2.py`; the
FLOP model itself is an ESTIMATE. The residual is named rather than hidden: layer-norm
elementwise work, SDPA softmax, the chunked triangular-solve constant and the
depthwise convolutions are not in any term. The attention term is 9.91 % of D1's
per-processed cost and 30.25 % of AR's, which is the number that matters — a
leading-term-only estimate (`6 · N`, the v1 secondary pair's formula) understates AR
by 30 % and D1 by 10 %, so it biases any matched-FLOP pairing against the arm with
more attention layers. That is why v2 does not reuse the v1 formula.

**Corrected 2026-12-04.** The AR attention and per-processed cells first read
9.732 MFLOP and 31.511 MFLOP. Those two are the block-causal attended length
`Lbar = (context + block) / 2 = 528` applied to the AR arm, which is D1's cadence,
not AR's `Lbar = (context + 1) / 2 = 512.5`; the pair also contradicted this table's
own per-consumed row and the 1.5738 ratio (§3.3, §8), both of which are computed at
512.5. The corrected cells are what `scripts/flop_accounting_v2.py` prints, and
`--verify` now asserts them. Per-consumed cost, the ratio, the update counts and the
realised mismatch are unchanged: the error sat in two cells that no other number
used.

### 3.3 The equality being matched, its tolerance and its residual

**Matched quantity: total training FLOPs per arm per seed**, computed as
`steps × micro_batch × accumulation × context × FLOPs_per_consumed_token`. The
repo's frozen tolerance is **±10 %**, with the realized ratio recorded
(`docs/TRAINING_RECIPE_T4_PILOT.md` §5). v2 targets **≤0.01 %** and will report
whatever it gets.

Steps are integers and updates are atomic, so the match is exact only to one update
of granularity. With the §8 budgets the realized mismatch is **0.0075 %** (DERIVED):
D1 305.655 TFLOP against AR 305.632 TFLOP per seed, so the AR arm is short by
0.0075 % of compute and the residual flatters D1 by that much. It is recorded in the
run record rather than argued away: it is not zero, its sign is known, and it is two
orders of magnitude below the 0.02 bits/byte margin.

Both arms' budgets are set from the *same* closed-form cost model, so a systematic
error in the model (say, D1's recurrence costing twice what the term says) moves the
true ratio but not the reported one. The record therefore carries the measured
processed-tokens/s and wall seconds per arm beside the estimate, and the session
reports the **effective FLOPs/s per arm** from those measurements — the first real
check of the cost model. If the measured effective rate differs from the estimate by
more than 10 % in either direction, the FLOP match is reported as
`estimate-dependent` and no verdict is claimed.

### 3.4 Inference FLOPs per generated token

Forward-only, same terms without the backward factor, at the frozen decode policy
(block 32, 8 greedy confidence rounds):

| | FLOPs per generated token | vs AR |
|---|---:|---:|
| AR, one pass per token | 10.41 MFLOP | 1.00× |
| D1, 8 rounds + clean commit | 65.71 MFLOP | **6.31×** |
| D1, 16 rounds + clean commit | 131.17 MFLOP | 12.60× |

DERIVED, using the full-context attended length in both terms; early rounds have a
shorter cache, so both arms' true cost is lower and the ratio is what the table
reports. This is a structural fact of the architecture, not a tuning outcome: a
block-parallel denoiser passes a whole block through the model on every round, so it
spends `S` forward passes per generated token where AR spends one, and the commit
pass adds `1/32` more. **No arm configuration with matched parameters can match
inference FLOPs here**, and this document says so instead of writing a band it
cannot satisfy.

**What matching inference FLOPs would require.** An inference-matched pair needs the
AR arm at 4.58× D1's width — 880 against 192, which lands at 25,640,560 parameters
against D1's 3,630,360, 7.06× the parameters, because depth and vocabulary are held
and the width buys the rest. Under a matched training-FLOP budget that arm gets 1/4.0
of the D1 arm's tokens: at this session's budget, 1.54M consumed tokens for 25.6M
parameters, 0.060 tokens per parameter against D1's 1.71. That run cannot learn, so
the cell would return "AR undertrained", not "AR worse", and v2 **refuses to run
it**. Giving that arm D1's own 1.71 tokens per parameter costs 8.64 PFLOP against
D1's cell at 305.7 TFLOP — 28× the FLOPs, ≈1.8 sessions of this size (ESTIMATE), so
the pair is ≈2 sessions — which is the real
reason it is a separate revision with its own budget, not an extension of this one.
It belongs to its own frozen revision with its own question — *at equal inference
budget, which architecture gives better likelihood?* — which is a deployment
question, not the architecture question PROJECT_PLAN leaves open.

**Corrected 2026-12-04.** This paragraph first read "≈6.3× the width (≈22.9M
parameters) ... about 1.0M consumed tokens ... 0.04 tokens per parameter", and a
first correction pass put 22.9M / 1.82M / 0.079 there. All three figures were wrong
for the same reason: 6.31× is the *inference-FLOP* ratio per generated token, not a
width, and sizing parameters from a per-token cost evaluated at the narrow 192 width
returns an arm 18 % cheaper than the match it claims. The width that actually
matches D1's 65.71 MFLOP per generated token at S=8 is 880, and the token ratio is
the *training-cost* ratio 196.95 / 49.094 = 4.01, not the inference ratio — D1's
per-consumed cost carries the ×2 stream factor.
`scripts/flop_accounting_v2.py::inference_matched_arm` now solves for that width,
reports the match it achieved (0.99998×, asserted by `--verify` to 0.01 %), and the
refusal is unchanged in direction: 0.060 tokens per parameter is 28× below D1's
1.71.

**Consequence for the verdict, frozen here.** A v2 result is a statement about
training compute. It may not be phrased as "better at matched inference FLOPs", and
the verdict string carries the 6.31× ratio beside it. That is the honest form of the
rule "match inference FLOPs, never equal TPS": when a match is impossible, the
number that would have been matched is reported instead of silently assumed.

## 4. What is matched, and what cannot be

**Matched exactly:**

- **Parameters**, 3,630,360 against 3,629,760 (0.0165 %), inside the frozen 1 %
  tolerance; the harness recomputes both counts and refuses to start otherwise.
- **Total training FLOPs**, §3.3, target ≤0.01 %, tolerance ±10 %, realized ratio
  recorded.
- **Tokenizer**: one 768-entry byte-level BPE, `tokenizer.json` `sha256` recorded;
  one tokenization for both arms.
- **Data order**: one materialised, hashed batch order; both arms consume the same
  *prefix* of it, byte for byte; the AR arm additionally consumes the continuation
  the D1 arm never sees, and both order hashes are recorded. `compare` refuses two
  records whose tokenizer or shared-prefix order hash differ.
- **Seeds**: one list `{17, 23, 29, 41, 43, 47}`; the same seed initialises both
  arms in the same order.
- **Optimizer**: AdamW with weight decay on matrices only, `betas=(0.9, 0.95)`,
  `eps=1e-8`, global grad clip 1.0 at the same position in the step.
- **LR schedule shape**: linear warmup (6 % of updates) then cosine to 10 % of peak,
  peak 3e-4, **each arm over its own update count** — D1's cosine completes at 380,
  AR's at 598. This is the deployment-realistic choice (each run is a complete run),
  and its confound is stated: the AR arm's LR is at the same *relative* position over
  1.574× the tokens, so a loss cannot be blamed on a truncated schedule.
- **Objective definition**: the repo's masked CE for D1 and shifted CE for AR, as
  implemented in `scripts/train_diffusion.py` and `scripts/learning_comparison.py`.

**Cannot be matched, and is reported rather than hidden:**

- **Tokens per arm.** 6,225,920 consumed for D1 against 9,797,632 for AR, per seed
  (1.71 vs 2.70 tokens per parameter). Inherent to matching FLOPs, and it is the
  quantity that makes both outcomes readable (§1).
- **Inference FLOPs per generated token.** 6.31×, §3.4.
- **Scored tokens per consumed token.** 0.496 against 1.000 — a property of the
  objectives. Both arms score the *same held-out positions* and therefore the same
  bytes (§5), so the metric's denominator is matched even though the supervision
  density is not.
- **Evaluation compute per scored token.** D1's masked-block evaluation passes clean
  prefix plus noisy block, AR's a single stream; D1 pays ≈2× forward FLOPs per scored
  token. Recorded; the scored *bytes* are identical.
- **Wall time and memory.** Measured per arm per seed on the session, reported, and
  not a throughput result.
- **The 109.1M class.** Not reached here, by arithmetic (§0).

## 5. The common measure: bits per byte on identical held-out bytes

```
BPB(model) = Σ NLL in nats over scored positions / (ln 2 · Σ UTF-8 bytes at those positions)
```

**Per scored target token, denominated in bytes, not per processed or per consumed
token.** The reasons, in the order they bind:

1. *Processed tokens include work that produces no loss.* The clean prefix and the
   clean stream are processed but never scored; D1 processes 2× per consumed token.
   A per-processed denominator would reward the arm that does more work per scored
   target, which is exactly the confound this document is removing.
2. *Consumed tokens include hidden future tokens* — drawn, never scored, cropped
   from the model's view. Budgeting on consumed tokens is correct for corpus
   accounting and wrong for a loss.
3. *Bytes, not tokens*, because both arms score identical positions under one
   tokenizer, and because a byte denominator is comparable across tokenizers and to
   the model-free floor. The bytes come from the bundle tokenizer's own decoder, not
   from a byte-per-token average.

**Identical scoring, enforced.** Both arms score positions `32 … 1023` of every
validation context — whole blocks after the first; block 0 has no clean prefix, so
D1 cannot predict it and AR drops the identical positions. EOS (`id 1`) is excluded
from both the numerator and the byte count. The evaluation mask is fixed by a frozen
RNG seed, and both arms are scored on that same mask, so the scored token count and
the byte count are equal by construction and are asserted equal in the record.

D1's number is its **exact** conditional factorisation under full-block masking; a
partially masked evaluation would be a pseudo-likelihood and is not used anywhere in
this protocol. AR's is its exact causal factorisation. Both are normalised
likelihoods of the same bytes.

**What the measure misses.** Likelihood is not behaviour: a lower BPB does not imply
better code, better instruction following, honest uncertainty or usable sampling, and
the frozen decode policy is not exercised by the training metric. The masking
limitation is against D1 in one direction — full-block masking is the extreme point
of its training distribution, so a D1 *loss* is not conclusive evidence about
generation. The behavioural leg exists (`docs/FEASIBILITY_SUITE.md`, protocol
`feasibility-eval-v1`) and is reported beside BPB as its own verdict; it **never
enters or overrides the rule below**.

## 6. Seeds, margin, and what v1's seed sd can actually resolve

Six seeds `{17, 23, 29, 41, 43, 47}`. The sample size is set by the margin, and the
margin is v1's frozen bar:

| seeds | 95 % t half-width on the mean paired Δ | resolvable margin |
|---:|---:|---|
| 3 | 0.0416 bits/byte | 0.042 |
| 4 | 0.0266 | 0.027 |
| 5 | 0.0208 | 0.021 |
| **6** | **0.0176** | **0.020** |
| 12 | 0.0106 | 0.011 |

DERIVED from the only seed spread this project has measured: **sd 0.0167 bits/byte**
across the three v1 seeds (`results_learning_comparison_cpu.json`,
`seed_sd_bpb`), two-sided 95 % t interval with `n − 1` degrees of freedom. **Three
seeds cannot resolve 0.02** — the interval is 2.1× the margin, so a 3-seed session
would return `inconclusive` for any true effect below ≈0.042 bits/byte no matter how
clean the run. Six seeds is what keeping v1's 0.02 margin costs. Twelve would resolve
0.011, but only by halving the token budget again — 0.85 tokens per parameter for D1
inside the same wall cap — which buys precision in the margin while risking the
learning floor that makes the comparison exist. It is not proposed.

**The risk this table carries, stated in advance.** The v1 sd was measured at 0.89M
parameters and 30 updates; v2 runs 4× wider for 12–20× the updates, where seed spread
usually *shrinks* — but that is a prior, not a measurement, and if the v2 sd comes out
at 0.03 or above the session will return `inconclusive` by construction. §11 makes
that outcome a stop rather than a reason to widen.

## 7. The frozen decision rule

Let `d_s = BPB_AR(s) − BPB_D1(s)` for seed `s` on the matched-FLOP pair, so positive
favours D1. Let `d̄` be the mean over the six seeds and `CI` the two-sided 95 % t
interval on that mean from the six per-seed deltas. All of the following must hold
for a band to fire; anything else is `inconclusive` or `unmeasured`.

| Verdict | Condition |
|---|---|
| **`screen-favours-D1`** | `d̄ ≥ +0.02`, CI lower bound > 0, at least 5 of 6 seeds positive, both arms clear the learning floor by the 0.10 margin, and every §10 invariant holds. |
| **`screen-rejects-D1`** | `d̄ ≤ −0.02`, CI upper bound < 0, at least 5 of 6 seeds negative, both arms clear the floor, and every §10 invariant holds. |
| **`inconclusive`** | `|d̄| < 0.02`, or the CI brackets 0, or the seed signs split worse than 5/1, or a §10 invariant fails. No architecture statement is made. |
| **`unmeasured`** | Either arm sits within 0.10 bits/byte of the model-free byte-unigram floor measured on the v2 validation slice: the session shows no learning at this budget, and the verdict is `unmeasured`, not `inconclusive` — the arms were not trained enough for the comparison to exist. |

**The learning floor** is the add-0.5 byte-unigram BPB over 256 byte values on the
*training split only*, re-measured on the v2 validation slice at session start and
recorded. v1's floor was **4.5671 bits/byte** on the synthetic fixture; the v2 number
will differ because the data differs, and it is measured, never inherited.

**What happens inside the band.** `inconclusive` is not a soft win for D1. The
architecture choice stays open, D1 remains an experiment rather than the base seed,
and the base defaults to the conventional AR arm — the arm this project can build,
train and resume with tooling that already passes its gates. The follow-up is
**not** more seeds or a longer run inside this protocol: it is a *matched-consumed-
token* cell at the same scale in a later session, which is the diagnostic that
separates "D1 has no per-token advantage here" from "D1's token deficit ate its
per-token advantage". That cell is specified by v1's design and is the only
pre-registered successor.

**What a win licenses, and does not.** `screen-favours-D1` licenses proceeding to
the P2 twin comparison at 100M with D1 as the base seed. It does not license a
generation, HumanEval, throughput or deployment claim, does not speak for the
109.1M class, and does not override v1's own confound statement.

**No widening.** The sample size, seeds, margin, floor margin, metric, arms, data
order and token budgets are frozen by this document. The session runs once. A rerun
requires a new frozen revision that names its own reason before it runs; a run
stopped by the wall cap (§9) either resumes to the same budget or is void — it is
never extended after seeing a partial result.

## 8. Token budgets, and the checkpoint each arm must be

The budget is set from FLOPs, not from steps, and this is the whole point of v2:

```
steps_AR = round( steps_D1 × FLOPs_per_consumed_token(D1) / FLOPs_per_consumed_token(AR) )
steps_AR = round( 380 × 1.5738 ) = 598
```

| | D1 | AR |
|---|---:|---:|
| updates per seed | 380 | 598 |
| consumed tokens per seed | 6,225,920 | 9,797,632 |
| processed tokens per seed | 12,451,840 | 9,788,064 |
| scored tokens per seed | ≈3.09M (≈0.496 of consumed) | 9,788,064 |
| tokens per parameter | 1.71 | 2.70 |
| training FLOPs per seed | 305.655 TFLOP | 305.632 TFLOP |
| realized FLOP ratio | — | 0.99993 (0.0075 % mismatch, AR short) |

DERIVED. Micro-batch 8 × accumulation 2 × context 1024 = 16,384 consumed tokens per
update, both arms.

### 8.1 The corpus these budgets are spent against, its vocabulary, and the mixture

The budget table above was written against "a 100M-token training-v1 bundle". The
corpus that exists is smaller, has no code bucket, and is read through a 768-entry
vocabulary, and this subsection is the correction to all three.

**The vocabulary, and what it does to the token counts.** `FROZEN['v2']['vocab_size']`
is 768, because a tied embedding is what the 3.63M arm can afford; the corpus was
first measured with the v1 32k tokenizer, and `resolve_frozen` refuses that bundle at
the first step — at 32,000 entries the tied embedding alone is 32,000 × 192 = 6.144M
parameters, so the arm would instantiate at 3,630,360 − 147,456 + 6,144,000 =
**9,626,904** instead of 3,630,360. The design stays at 768 and the corpus
was re-tokenized, not redesigned: at 32k, 9.63M parameters and a 6.23M-token D1 seed
is 0.65 tokens per parameter against the 1.71 §1 needs to say anything. **Identical
documents, identical bytes, two token counts** (FAAF-13; `.verify/training-v1-corpus`
at 32k, `.verify/training-v1-v2-bundle` at 768):

| | 32k (earlier record) | **768 (the bundle the arms read)** |
|---|---:|---:|
| train tokens | 77,941,965 | **147,538,922** (web 93,868,936 / math 53,669,986) |
| validation tokens | 1,671,225 | **3,174,853** (web 2,187,055 / math 987,798) |
| train UTF-8 bytes | 322,523,817 | 322,523,817 unchanged |
| validation UTF-8 bytes | 6,963,370 | 6,963,370 unchanged |
| bytes per token, train | 4.1380 | **2.1860** |
| bytes per token, validation | 4.1666 | 2.1933 |
| text in one 1024-token context | 4,237 bytes | **2,238 bytes (52.8 %)** |

`code` is recorded `absent` because `bigcode/the-stack-dedup` is gated and the build
device holds no Hugging Face read token, and the v1 mixture of 50/35/15 could not be
built at all: the builder refused with `code` short 49,991,680 tokens
(`docs/TRAINING_DATA.md` §0). The 32k token counts are kept above because the corpus
document of record still holds them; they describe the same bytes, and only the
tokenizer differs.

**Two buckets, 7:3.** The v1 weights renormalise over the buckets that survive:
`{'code': 10, 'web': 7, 'math': 3}` → `{'web': 7, 'math': 3}`, 70 % web and 30 %
math by tokens, interleaved in seeded 10-sequence cycles (7 web, 3 math). This is
the same ratio the surviving v1 buckets already had; nothing was tuned. The cycle
size is the sum of the weights in `scripts/build_training_mix.py`, not a literal
20, so the cycle cannot drift from the weights. `FROZEN['v2']['mixture']` pins the
weights, and `check_v2_corpus` compares them against the builder's own `WEIGHTS`
before any step is taken. The v1 weights are not deleted: they remain buildable and
auditable as `V1_WEIGHTS` so the v1 bundle's frozen record stays reproducible, and
the audit refuses any mixture that is not one of the two recorded ones.

| Requirement | Value | Label |
|---|---:|---|
| consumed tokens per update (both arms) | 16,384 | DERIVED, §8 |
| D1 prefix per seed, 380 updates | 6,225,920 tokens = 13,610,019 bytes | DERIVED |
| AR prefix per seed, 598 updates | **9,797,632 tokens = 21,417,871 bytes** | DERIVED |
| unique train tokens the run needs (the larger arm binds) | **9,797,632** | DERIVED |
| as a fraction of the corpus, 768 tokens | **6.64 %** of 147,538,922 | DERIVED |
| as a fraction of the corpus, bytes | **6.64 %** of 322,523,817 | DERIVED |
| whole 10-sequence cycles the builder needs (train) | 957 → 9,799,680 tokens = 21,422,348 bytes | DERIVED |
| validation contexts × context | 240 × 1024 = 245,760 tokens (7.74 % of validation) | DERIVED |
| whole cycles for validation | 24 → 245,760 tokens | DERIVED |
| whole cycles the 7:3 mixture can build from this corpus | 13,095 → 134,092,800 tokens (web is the binding bucket) | DERIVED |
| epochs | 0 | frozen |

**Read the fraction carefully.** 6.64 % is the same text the earlier paragraph
called 12.57 %: the 32k tokenizer counts 77,941,965 tokens for it and the 768
tokenizer counts 147,538,922, and a fraction computed in tokens moves with the
tokenizer even though the corpus does not. In bytes the requirement is 21,417,871 of
322,523,817, and that is the number that means "how much of the corpus one seed
reads". The bundle was built to exactly 957 and 24 cycles with no rounding, and its
audit passes over 67,580 candidate documents with zero benchmark overlaps and zero
duplicates (`.verify/training-v1-v2-bundle`, fingerprint `e8f64506334b4184`).

The read is therefore **not** corpus-bound: one seed reads 6.64 % of the corpus by
bytes and the mixture can build 13,095 cycles against the 957 the cell needs, so a
13.7× larger token budget would still fit inside one pass. Nothing here repeats a
token, and no data order changes mid-session — a builder that cannot satisfy a quota
refuses (`insufficient unique source tokens (no repetition allowed)`) rather than
oversampling. `scripts/learning_comparison.py::check_v2_corpus` recomputes every
number in this table from the pinned updates, the pinned corpus totals and the pinned
bytes per token, and refuses a drift, so a document, a pin and a builder cannot
disagree.

**What the corpus costs in resolving power: nothing in updates, 47.2 % of the
visible text, and two ways the margin can weaken.** No update is given up to fit the
corpus — the requirement is 6.64 % of what is available — so 380 and 598 stand, the
1.5738 ratio stands and the 0.0075 % residual stands. What the 768 vocabulary costs
is text: a 1,024-token context covers 2,238 bytes instead of 4,237, and a seed's
9,799,680 tokens are 21.4 MB rather than 40.5 MB. Two separate things follow, and
they are not the same thing:

- **The seed sd** (0.0167 bits/byte, §6's prior) is a spread over *initialisation*,
  because the six seeds share one hashed batch list; it is not a text-sampling term
  and cutting bytes per seed does not mechanically move it. I expect it to move
  little, and that expectation is registered here before the run rather than after.
- **The shared text-sampling error** does grow, roughly with the inverse square root
  of the bytes scored per seed — and it cancels in a paired delta on identical
  held-out bytes, which is the design's protection, not the seed count's.

**The pre-registered bound.** With six seeds, t(0.975, 5) = 2.5706 and a half-width
of `2.5706 · sd / √6`:

| seed sd (bits/byte) | 95 % half-width on the mean | what the rule returns for a true effect at the 0.02 margin |
|---:|---:|---|
| 0.0167 (§6's prior) | 0.01757 | decided |
| 0.0180 | 0.01889 | decided |
| **0.0191** | **0.02000** | **the margin itself is at the interval's edge** |
| 0.0200 | 0.02099 | inconclusive — the bar has silently risen to 0.021 |
| 0.0220 | 0.02309 | inconclusive — bar 0.023 |

So the 0.02 margin stays decidable only while the seed sd remains under **0.0191**,
which is **14.3 % of headroom** above the prior. Past it the rule does not become
wrong; it returns `inconclusive` for an effect exactly at the margin it declares,
and the honest remedy is a larger budget — a data decision, not mine and not this
document's — rather than a wider margin.

Two mixture caveats survive from the earlier revision and are carried, not
resolved: §6's prior was measured on a fixture that was 50 % code, so it is an
ESTIMATE carried across a mixture change; and nothing in this document claims
anything about code on this corpus, because there is none in it.

**The checkpoint the AR arm must be: the one at update 598.** Not 380 — at 380 the
AR arm would have spent only 64 % of its FLOP budget and "matched compute" would
silently have become "matched steps", which is the v1 failure in the other
direction. Not a longer run either: the AR arm's schedule *ends* at 598 and its
cosine completes there. Each arm is checkpointed at start, midpoint and its own
matched-FLOP end, and the compared checkpoint is the end one.

**Resume contract — dependency, not harness behaviour.** The contract is: session
death resumes each arm from its last checkpoint with exact step, `tokens_seen`,
`tokens_processed`, `tokens_scored`, shard cursor, scheduler position, scaler state
and Torch/CUDA RNG; a resume that cannot restore those counters is void, because it
becomes a deliberate warm start with reset counters, which is a new run and is never
labelled a continuation (`docs/TRAINING_RECIPE_T4_PILOT.md` §6).

**Corrected 2026-12-04.** `scripts/learning_comparison.py` implements none of that
resume path and no longer implies it does. Checkpoint retention, upload and resume
belong to FAAF-3's controls kit (`docs/TRAINING_LOOP.md`); this harness writes its
record after every seed's pair, so a session that dies still leaves the rows it
measured, and a session that dies between seeds is void for the unmeasured seeds —
never silently resumed with reset counters under this revision's name. AMP overflow skips are logged; because a
skipped update consumes FLOPs without advancing the schedule, a run whose applied
updates differ from its planned updates by more than 2 % is void.

## 9. One session: the wall plan and what it costs

| Phase | Budget | Basis |
|---|---:|---|
| startup, imports, bundle hash verification, 12 model builds, checkpoint writes, teardown | 120 s | ESTIMATE from the P0 run's 23.26 s warmup and one Colab CLI round trip of 19.7 s (MEASURED) |
| training, 12 runs (6 seeds × 2 arms) | 900 s | ESTIMATE at 4.043 TFLOP/s |
| validation, 14 evaluations (12 final + start/mid for seed 17) | 180 s | ESTIMATE: 14 × 240-context evaluations ≈ 56 TFLOP ≈ 14 s at 4.043 TFLOP/s. The 180 s is the budget carried, not the estimate: at the 109.1M anchor 960 contexts took a measured 353.09 s, so this slice at that scale would cost 1,236 s, and the padding covers the unknown 3.6M efficiency |
| **total** | **1,200 s** | hard cap |

**The rate this estimate stands on.** 2,970.78 consumed tokens/s is MEASURED for the
dense all-block 109.1M model on one T4 at micro 2, context 1024, block 32
(`.verify/d1-dense/budget-scenarios.json`). Multiplying by the §3.2 closed-form cost
gives **4.043 TFLOP/s** achieved (DERIVED). That rate is used for a 3.6M model at
context 1024, micro 8 × accumulation 2, an extrapolation the session has not measured:
small models usually achieve *less* FLOPS utilisation, so **the estimate is a floor on
wall time, not a ceiling**. The direction of the error is against us and is stated.

**Budget clause, pre-registered** (v1's clause, unchanged in spirit). After seed 17's
arm pair, project the full session from its measured wall. If the projection exceeds
1,150 s, halve every arm's update count (380 → 190, 598 → 299) and keep the ratio and
the seeds. The seed count is never cut: seeds are what carry the margin. A halved
budget is 0.86 tokens per parameter for D1 and may return `unmeasured` — that risk is
accepted here rather than discovered later.

**Corrected 2026-12-04.** This clause said to halve "before continuing", which would
have left seed 17 holding a full-budget pair beside five halved ones — five seeds
inside one arm at a different token count than the sixth, while §5's matched-bytes
equality between arms still held and invariant 4's "counters equal across seeds" no
longer did. The harness therefore stops instead: a projection above 1,150 s writes the
record with `stopped` naming the projection and returns with no verdict, and the
halved cell is revision `v2.1` — a fresh run of all six seeds at 190/299, which
`check_v2_arms` accepts and labels. A run stopped by the cap is void; it is never
extended, and never continued at two budgets under one revision name.

**Cost.** One Colab T4 session of about 20 minutes wall. Colab's usage line read 0.00
compute units before and after a successful session in the earlier probe
(`reports/FAAF-5.md`), so the *quota* cost is not established by measurement; the
metered quantity this document assumes is **one reservation, ~20 minutes**, and the
session script prints its own wall clock. Kaggle quota: 0 hours. Local device: none
beyond the arithmetic script, which is pure Python with no torch.

**Nothing here runs until the reviewer pass and the person's reservation.** The
command shape, once the frozen block is materialised, is:

```bash
colab run --gpu T4 python -m scripts.learning_comparison run \
  --protocol v2 --bundle <training-v1 bundle> --out results_learning_comparison_v2.json \
  --match flops --seeds 17 23 29 41 43 47 --steps 380 --threads 1
```

**Materialised 2026-12-04 — code only, still no run.** `--match flops`, `--seeds`,
`--steps` and `--threads` existed; this revision adds `--protocol v2`, which selects
the two arms and the seed list pinned in `FROZEN['v2']` instead of the v1
synthetic-fixture cell. Without the flag the harness runs v1 exactly as before, so
`results_learning_comparison_cpu.json` stays reproducible.

- **The cost model.** `scripts/learning_comparison.py` no longer estimates training
  FLOPs as `6 · N · processed`. It calls
  `scripts/flop_accounting_v2.py::training_flops_per_processed_token`, so the harness
  and this accounting share one implementation rather than two copies of the terms.
  Every run record now carries `flops_per_processed_token`,
  `flops_per_consumed_token`, `estimated_train_flops` and
  `effective_flops_per_second` beside its measured wall seconds, which is what §3.3's
  ±10 % estimate-dependent check needs to read.
- **The FLOP match.** `--match flops` sizes the AR arm's steps with the three-term
  ratio `1.5738`, not with the stream factor alone. A stream-factor-only multiplier
  would give 761 AR updates to D1's 380, and the AR arm would spend 27 % *more*
  training FLOPs than D1 — the v1 confound in the other direction.
- **The pins.** `check_v2_arms` recomputes both parameter counts, the AR FFN width,
  the 1.5738 ratio, the 49.094 / 31.194 MFLOP per consumed token and the 598-update
  budget from the instantiated models, compares them to `FROZEN['v2']`, and refuses
  the run on any drift. A config the harness reads but `FROZEN` does not pin is a
  config that can drift between this document and the run.
- **The hashes.** `FROZEN['v2']`'s three hash fields are **filled at review time**,
  from the packed bundle recorded at `.verify/training-v1-v2-bundle` — tokenizer
  `c0e723b6…`, bundle manifest `ce05d6e0…`, and both packed shard `sha256`s — so
  `check_protocol` refuses a different bundle rather than freezing hashes at the
  session. This replaces the earlier plan's "filled at freeze time, at the session"
  (§9) because a bundle now exists and no result exists to move a pin; the runtime
  abort is unchanged. A rebuild with no record still gets `frozen-at-session`, which
  is now reachable only by emptying the pins deliberately.
- **The update budget.** 16,384 consumed tokens per update is passed to the loader as
  16 sequences, not as two accumulated micro-batches of 8. For equal-length
  sequences and a mean-token loss those are the same gradient; the record states
  `batch_size` 16 with `micro_batch` 8 and `accumulation` 2 so the equivalence is
  visible. `check_v2_arms` also accepts exactly the halved pair (190 / 299) and
  labels it revision `v2.1`, which is §9's pre-registered budget clause and not a
  reason to edit `FROZEN` mid-session.
- **The validation slice.** `FROZEN['v2']['validation_contexts']` is 240: the
  held-out units are a fixed prefix of the validation split, a shorter split is
  refused rather than silently shortened, and both arms score that same slice
  (§10 invariant 6).
- **The mid-run evaluation.** Seed 17's pair is evaluated at its midpoint as well as
  its end, and the record carries `eval_midpoint` for those two runs and no others.
  Without it §11's third stop — "no monotone separation in the last quarter" — could
  not be checked from the record. Checkpoint *retention* is still FAAF-3's, not this
  harness's.

**Data precondition.** The bundle is `training-mixture/v1` over this repository's
own corpus (`docs/TRAINING_DATA.md`), packed at the 768-entry tokenizer to 957 train
and 24 validation cycles (§8.1), and recorded at `.verify/training-v1-v2-bundle`.
**This is a change from the earlier plan, and it is stronger, not weaker.** The three
hash fields (`manifest_sha256`, `tokenizer_sha256`, shard `sha256`s) were empty in the
previous revision because no bundle existed, and were to be filled *at the session,
before any optimisation step*; they are now filled here, from the recorded bundle, so
the frozen block is complete and checkable at review time instead of three weeks
later. The session's job changes from filling to **verifying** — the runtime abort on
a mismatch is unchanged and stays, because a pin nobody checks at the session is a
constant, not a guard: a bundle that does not match aborts before the first
optimisation step. A run on any other bundle is labelled `exploratory` and carries no
verdict — v1's `--allow-unfrozen-fixture` discipline, unchanged. No feasibility case text enters the
bundle, and the packer refuses any prepared corpus carrying a case from
`feasibility/v1/`.

## 10. Invariants the harness must verify before any verdict

Every row is a check in code, not a note in prose; a failed check downgrades the run
to `inconclusive` and names itself in the record.

1. Tokenizer `sha256` equal across arms and to the frozen value; data-order `sha256`
   equal on the shared prefix.
2. Parameter counts recomputed from the instantiated models, gap ≤ 1 %, both counted.
3. Total training FLOPs per arm per seed within 10 % (target ≤ 0.01 %), ratio
   recorded; if the measured effective FLOPs/s per arm disagrees with the estimate by
   more than 10 %, the match is labelled `estimate-dependent` (§3.3).
4. Consumed, processed and scored counters equal across seeds within an arm; steps
   equal across seeds; the planned update counts applied within 2 %.
5. No NaN, no loss explosion, both LR schedules completed.
6. Both arms score the same positions, the same token count and the same byte count;
   EOS excluded from both numerator and denominator; the check is an equality
   assertion, not a report.
7. The byte-unigram floor computed on the training split and scored on the v2
   validation slice, recorded with its smoothing and byte count.
8. Bootstrap seeds fixed (`bootstrap_seed` 1234, 2,000 resamples over the 240
   validation contexts; the per-seed seed is 1234 + seed and the record carries it) so
   the CI is reproducible from the stored per-unit NLL and bytes. The t interval is
   closed-form over the six deltas and needs no seed.
9. The verdict is formed by code from the stored per-arm evaluations — the v1 sign
   inversion is the precedent — and every record carries a `stopped` entry (null
   when the wall projection holds), the per-seed `bootstrap_seeds` it actually used,
   an `unmeasured` list and its corrections. `resumable` is FAAF-3's field and this
   revision does not claim it.
10. The mixture and the corpus are pinned and checked, not assumed: the builder's
    `WEIGHTS` equal `FROZEN['v2']['mixture']['weights']`, the per-seed requirement
    computed from the pinned updates equals the pinned `required_unique_tokens`,
    that requirement is below the corpus's unique train tokens (no repetition), the
    whole-cycle budgets match, and `epochs` is 0 (§8.1, `check_v2_corpus`).

## 11. What would make us abandon the comparison rather than widen it

Three numeric stops, all checked against the session's own record. Each says the
number cannot answer the question at any scale this project can afford, so widening
is not the response.

1. **The learning floor fails at the largest budget a session allows.** If either arm
   lands within 0.10 bits/byte of the byte-unigram floor at 380/598 updates, the
   session's compute is too small for a learning comparison on real text at 3.6M.
   Going down in scale buys tokens but loses capacity; going up loses tokens. Both
   directions are already at their limit inside one session, so the screen is
   abandoned and the comparison moves to the P1 pretrain budget (≈2.5 GPU-hours,
   ESTIMATE, `docs/TRAINING_RECIPE_T4_PILOT.md` §8) where it is a pretraining
   decision rather than a screen.
2. **The seed spread is too large for the margin at any affordable seed count.** If
   the measured v2 seed sd is ≥ 0.04 bits/byte, holding the 0.02 margin needs ≥18
   seeds, and 18 seeds inside the same wall cap leave the D1 arm 0.57 tokens per
   parameter — the comparison stops existing before the margin does. Abandon; do not
   run an 18-seed sweep.
3. **The arms have not separated and the slope says they will not.** If the mid-run
   evaluation (seed 17, midpoint) and the final evaluations place the arms within
   ±0.02 with no monotone separation in the last quarter of the schedule, more steps
   at this scale is the only remaining lever and doubling steps needs two sessions
   for a margin the design already cannot afford. Abandon the screen; the honest
   statement is "not resolved at 3.6M parameters in one session", recorded as such.

In all three cases the session still writes its record: the floor, the seed spread,
the two curves, and the failing check. A screen that ends `unmeasured` has still
measured something.

## 12. Open decisions this document does not make

- Whether the corpus, mixture and tokenizer for the general base change before P2
  (PROJECT_PLAN's open item).
- Whether a behavioural suite result may ever enter the architecture decision, and
  with what margin. v2 keeps it non-arbitrating.
- Whether the inference-matched comparison (§3.4) is worth its ≈6× training budget;
  that is a separate frozen revision with a deployment question.
- The P2 twin configuration, which this screen can inform but not decide.

## 13. Provenance and how to recompute

Every arithmetic claim in this document is reproduced by one command on a machine
with no GPU and no torch:

```bash
python3 scripts/flop_accounting_v2.py          # the table this document quotes
python3 scripts/flop_accounting_v2.py --json   # the same as a record
```

It asserts the two recorded parameter counts (109,137,632 and 890,700) before it
prints, so the parameter formula is pinned to measurement.

| Number | Label | Source |
|---|---|---|
| 109,137,632 D1 parameters | MEASURED | `.verify/d1-implementation/full-model-cpu.json` |
| 890,700 v1 D1 parameters | MEASURED | `results_learning_comparison_cpu.json` |
| 2,970.78 consumed tokens/s, 5,941.56 processed tokens/s | MEASURED | `.verify/d1-dense/budget-scenarios.json` |
| 4.043 TFLOP/s achieved | DERIVED | 2,970.78 × 1.361 GFLOP/consumed, §3.2 |
| 0.0167 bits/byte seed sd, +0.2841 mean Δ | MEASURED | `results_learning_comparison_cpu.json` |
| 0.496 / 1.000 scored per consumed | MEASURED | `docs/LEARNING_COMPARISON.md` §7, T4 logs |
| 3,630,360 / 3,629,760 parameters | DERIVED | §2, asserted by the script |
| 49.094 / 31.194 MFLOP per consumed token | DERIVED (ESTIMATE model) | §3.2 |
| 65.71 MFLOP/generated token at S=8 | DERIVED (ESTIMATE model) | §3.4 |
| 380 / 598 updates, 6.23M / 9.80M tokens | DERIVED | §8 |
| ≈15.1 min training, ≈20 min session | ESTIMATE | §9 |
| 353.09 s for 960 validation contexts at 109.1M | MEASURED | `docs/TRAINING_RECIPE_T4_PILOT.md` §8 |
| 4.5671 bits/byte v1 learning floor | MEASURED | `results_learning_comparison_cpu.json` |
| 9.446 / 31.225 MFLOP AR attention and per processed (corrected from 9.732 / 31.511) | DERIVED (ESTIMATE model) | §3.2, `python3 scripts/flop_accounting_v2.py --verify` |
| 4.58× width, 25,640,560 inference-matched AR parameters, 1.54M tokens/seed, 0.060 tokens per parameter (corrected from 22,918,099 / 1.82M / 0.079) | DERIVED (ESTIMATE model) | `inference_matched_arm`, asserted by `--verify` |
| v2 arm pins: 3,630,360 / 3,629,760 parameters, 380 / 598 updates, ratio 1.5738, six seeds | DERIVED, asserted against the instantiated models | `scripts/learning_comparison.py::check_v2_arms` |
| 147,538,922 unique train and 3,174,853 validation tokens at 768; 2.1860 bytes/token; `code` absent | MEASURED | `.verify/training-v1-v2-bundle/manifest.json`, `.verify/training-v1-corpus/README.md` |
| 77,941,965 / 1,671,225 tokens and 4.1380 bytes/token at 32k (same bytes) | MEASURED | `.verify/training-v1-corpus/manifest.json` |
| mixture `{'web': 7, 'math': 3}`, renormalised from `{'code': 10, 'web': 7, 'math': 3}` | DERIVED | §8.1, `scripts/build_training_mix.py::WEIGHTS`, pinned in `FROZEN['v2']['mixture']` |
| 9,797,632 unique tokens per seed = 21,417,871 bytes = 6.64 % of the corpus; 957 + 24 whole cycles; 13,095 mixable; 2,238 bytes per context | DERIVED | §8.1, asserted by `check_v2_corpus` |

Nothing in this document changes a recorded number, a frozen bar or a threshold from
v1: the 0.02 margin, the 0.10 floor margin, the 1 % parameter tolerance and the 10 %
FLOP tolerance are v1's and the recipe's, carried forward unchanged.
