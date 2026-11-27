# Wave 3: 14 more T4 designs (2026-11-27)

Design-only. Nothing executed, no repo files changed, no data downloaded, no benchmarks run. All agents used `opencode/beam-free`. Earlier rounds are in [issue4-verification-and-t4-designs.md](issue4-verification-and-t4-designs.md) and [crazy-ideas-roundup.md](crazy-ideas-roundup.md).

## The 14 ideas

| Idea | Hypothesis | Key numbers | FAIL / invalidation |
|---|---|---|---|
| Tokenizer over model | 64k code-aware BPE raises bytes/token enough to lower CE **per raw byte** at equal params | Reduce FFN 1728→1061 to hold ~109.13M params; 100M consumed ≈9.35 h baseline, 11.1–12.0 h treatment; peak ≈7.66 GiB | <1.10× bytes/token, or CE/byte not strictly lower; fertility gains can be accounting artifacts |
| Learned early exit | 641-param linear probe on pre-LM-head hidden predicts final argmax; cut 8 denoise steps to ≤4 | 819k labels from actual rollouts, 99% precision threshold, ~11 min T4 job | >4 passes avg, <99% token agreement, >1.01× CE, or calibration precision <99%; per-token probe cannot see neighbor-induced revisions |
| Hard-first corruption | Batch-coherent noise annealed 0.90→0.10 beats per-sequence uniform sampling | 2 arms ×99.98M consumed, ~19.3 h total, needs resume; cheap 1.87 h screen first | <0.5% CE win (or <1% single-seed band), rising CE late, or T=8/16 regression; invalid if only the multiset of rates matters, not order |
| Execution traces | Source + line-coverage + variable-state tokens teach semantics source alone cannot | 99.98M consumed/arm, ~25.2 h with overhead, <10% keep or <20M trace tokens aborts | Trace arm loses val CE or pass@1; traces may be deterministic restatements |
| Self-play tasks | Generate tasks+tests, keep only reference-pass and mutant-kill ones, train 20M tokens on them | 200k candidates, 10% keep, ~1.87 h training but ~6.7 h filtering + 2.2–14.2 h generation | <3 MBPP points gain, <5k clusters, or mutant kill <60%; agent-owned tests are not independent |
| Shared-body LoRAs | Three rank-8 domain adapters on one frozen body beat three independent branches | 1.86M params/adapter (~1.7%), ~3.9 h lifecycle vs ~5.6 h, 3×3 interference matrix | Any adapter loses to its branch, off-domain CE +2%, or delta cosine >0.3; math gets only ~229 steps |
| Micro-1 / ctx-2048 | Longer clean prefixes + recompute beat micro-2 / ctx-1024 at matched tokens | ~4–5× FLOPs/token, 600–900 consumed tok/s, 25M tokens/arm, 10–14 h total | B CE ≥ A, <400 tok/s, or val CE rising; GDN state may already compress the prefix |
| Attention KV eviction | 4 attention layers need only 128-token window + 4 sinks because GDN carries long-range state | Attention KV 2.0→0.25 MiB/seq (87.5%), total cache 8.0→6.25 MiB; parity probe ~1 min | <95% greedy agreement, >0.02 nats CE, <90% top-1 parity, or copying from deep history breaks |
| Noise-level weighting | Weight blocks by (1−mask ratio); low-noise blocks carry the learnable gradient | 3 arms ×20 min, 3.56M consumed each, 7.58 GiB | <0.05 nats gain, or high-noise arm within 0.02; uniform is MLE-optimal, so win may be LR artifact |
| Ternary weights | 1.58-bit STE from scratch loses ≤0.10 nats for ~10× smaller checkpoint | ~9.3 GiB, ~20 h for two 100M arms, no native sm75 ternary GEMM | ≥+0.10 nats, >5% overflow skips, >95% zeros, or no decode speedup without custom kernel |
| Problem statements only | 0.15% dose of HE/MBPP statements (no solutions/tests) teaches task format | ~60k tokens, 1,138 statements, 40M consumed/arm, ~10.3 h total | <2 MBPP points, <1% val-NLL gain, any solution/test overlap, or gains vanish on paraphrases |
| Learned optimizer | 10k-param coordinate LSTM via ES beats AdamW in steps-to-loss | 40 inner runs ≈74 min; qualification 20.2 min **exceeds the 20-min cap** | <10% step savings, >15% throughput loss, or ES flat for 3 iters; 20-step proxy may not transfer |
| Cached masks | Skip a denoise pass when confidence drift <0.01; exact version skips when predicted tokens are bit-identical | 8 prompts ×1024 tokens, ≥15% fewer forwards, ≥10% lower latency, ~2 MB cache | Any token mismatch in 8,192, <15% forwards cut, or >5% per-forward overhead |
| Hostile review (+ own idea) | Adds block-type-specific LR multipliers (GDN vs attention) | 4 arms ×10M consumed, ~3.7 h, ≥0.005 nats bar | No arm beats baseline, divergence, or >5% throughput loss |

## Reviewer ranking (best → worst)

cached masks → noise weighting → micro-1/2048 → hard-first corruption → KV eviction → shared-body LoRAs → problem-statements-only → execution traces → tokenizer → early exit → self-play → ternary → learned optimizer.

**Run this week:** cached masks, noise-level loss weighting.
**Forbid:** learned optimizer (needs 3-seed LR sweep + per-layer grad norms + failure taxonomy), ternary weights (needs int4 QAT baseline + sensitivity + calibration), self-play (needs deterministic verifier + held-out tasks + contamination check).
**Most likely surprising positive despite looking stupid:** reversed corruption curriculum.

## Conflicts to resolve before use

1. **Scored-target ratios disagree.** 1,473.20/2,970.78 ≈ 0.496 is the dense all-block ratio used by most agents; the ternary agent's ~1.5M scored /100M consumed implies ~0.015 (frontier-style one-block scoring). Never mix them in one comparison.
2. **Throughput anchors differ by configuration:** 2,970.78 consumed (dense all-block, micro 2), 15,308 consumed / 8,436 processed (frontier single-T4), 7,827 processed (P0). State the config with every number.
3. **Session-cap blind spots:** hard-first (19.3 h), tokenizer treatment (11.1–12.0 h), micro-1/2048 (10–14 h) and ternary arms (~10 h each) require explicit checkpoint/resume sharding. The learned optimizer's qualification job is already over the 20-min cap.
4. **Checkpoint prerequisites:** early exit, KV-eviction quality probes and the shared-body LoRA base need a trained D1 checkpoint that does not exist yet. Their parity-only parts can run now; the quality parts cannot.
5. **Benchmark-proximity ethics:** problem-statements-only is explicitly distinguished from deliberate contamination (no solutions/tests, paraphrase check); HumanEval stays sealed until final eval. Keep that distinction if either is ever run.

## Curated shortlist

1. Cached-mask skip (exact bit-identical variant) — CPU-cheap, lossless by construction on greedy decode.
2. Noise-level loss weighting — 60 min, isolates a real objective choice.
3. Hard-first batch-coherent corruption — distinct from the existing mask twin because it changes *batch coherence*, not just the rate distribution.
4. Attention KV eviction parity probe — ~1 min, no checkpoint needed for the parity half.

Everything needing a trained base or >20 h of quota stays parked until G0–G3 and two-T4 qualification.
