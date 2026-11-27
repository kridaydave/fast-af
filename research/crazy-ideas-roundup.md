# Crazy-ideas roundup: 14 T4 designs (2026-11-27)

Design-only. Nothing was executed, no repo files were changed, no data was downloaded, and no benchmark was run. All agents used `opencode/beam-free`; `hy4-flash-free` is disabled for child runs. Every proposal carries a FAIL condition by construction. Paper/vendor numbers remain PAPER/VENDOR, never fast-af MEASURED results.

See [issue4-verification-and-t4-designs.md](issue4-verification-and-t4-designs.md) for the verified sourcing behind the leads these agents used.

## The 14 hypotheses

| # | Idea | One-sentence heresy | Key numbers (ESTIMATE unless MEASURED) | FAIL / invalidation |
|---|---|---|---|---|
| 1 | Python-only training | At <1 token/param, domain density beats domain breadth | Two arms, 99.98M consumed each, 1,526 steps, ~3.3 h | No ≥3 pp holdout Python win, or >10% relative loss on any general probe; invalid if smoke corpus isn't diverse within Python |
| 2 | Weight grafting | A lossy 2T-token prior from SmolLM2-135M beats random init in 2 h | 30→16 layer subsample, 576→640 padding, two-tokenizer embedding map, ~2 h | Parity error >1e-3 / embedding cosine <0.25, or <0.05 nats CE win; invalid if tokenizers share no lexical units |
| 3 | Zero-training looping | Residual layers are already an iterative map; re-running them at decode is free quality | Blocks 4–11, S∈{1,2,3,4,6,8}, 4 readouts, 96 seqs, ~17 min | No ≥0.01 nats NLL win, or >98% iteration-1 top-1 agreement; invalid if untrained loop map diverges |
| 4 | Retrieval baseline | A zero-FLOP TF-IDF retriever is the real bar for MBPP-sized tasks | ~200k functions, <0.5 GiB, 0 GPU-hours; model must win by ≥2 pp on all 3 seeds | Publish the negative result; invalid if residual paraphrase contamination inflates retrieval |
| 5 | Deliberate contamination | Benchmark gains at this scale are mostly memorization | 12M-param probe, 5M processed/run, ~10 min each, contained in `/tmp/opencode/leak-audit/` | Δpass@1 <2 pp; kill switch on manifest mismatch or any write outside containment. Design-only, never run |
| 6 | Repeat 10M×10 | Fresh mask draws make each repetition a new supervision task | 100M consumed both arms, ~4.6 h incl. eval | Repeated arm >0.5% worse val CE, or train CE down / val CE up |
| 7 | Quantize recurrent state | GDN state precision, not weight precision, is the cache lever | 6.00→1.50 MiB/seq; 4.72 MiB saved; 3.75% of T4 bandwidth; ~2× concurrent decode capacity | Parity breach, tok/s regression, <4.0 MiB saving, >10/1024 greedy mismatches |
| 8 | Pipeline over DDP | Move 5.24 MiB activations, not 436 MB gradients | 2×8 blocks, M=32, S=2, 1.88× single-T4 predicted, ≤6.0 GiB/GPU, 1,200 s cap | >2.93 s/update, >5% bubble, >1e-2 gradient mismatch, failed resume; invalid if PCIe/P2P latency eats the margin |
| 9 | Model soup | Averaging three 20M-run seeds beats the best member at iso-compute | 2,970.78 consumed tok/s, ~11.7 h total, excludes `A_log`/`dt_bias`/norm tensors | Soup ≥ best member CE, or worse than single 60M run; invalid if seeds aren't in one basin |
| 10 | Hardest-10% tokens | Easy tokens have near-zero gradients and waste capacity | 90/5/5 split, 500-step scorer, ~6.8 h incl. two arms | Hard arm val CE not strictly lower, or degeneration >5 pp worse |
| 11 | Prefix tuning | Most small-scale SFT gain is format alignment, steerable by ≤128 soft tokens | 5 arms × 100M consumed, ~10.9 h, 0.075% params | No ≥2 pp MBPP + ≥5% gPPL gain, or gain vanishes on 50 paraphrases |
| 12 | D1 as code-cleanup filter | A frozen denoiser is a cheaper correctness signal than another generator sample | 0.273 s/candidate vs ~2 s, 4,000 passes ~18 min, MBPP-only selection | <5 pp parse gain, ≥2% semantic regressions, or <1 pp pass@1 gain |
| 13 | Autowired architecture RNG | 12-GDN/4-attention placement is an untested accident | 1,820 placements × 4 loop counts, 409k-token proxy, ρ≥0.6 reliability check | Proxy winner loses confirmation, or ρ<0.5; invalid if structural effects need >10M tokens |
| 14 | Hostile review + its own heresy | Causal LM may beat the project's core diffusion premise | Same arch/data/compute, 2 arms × ~1.8 h, ≥1.5× throughput target | Causal PPL >10% worse, or <1.5× speedup; invalid if GDN encodes denoising trajectories specifically |

## Hostile reviewer's ranking (best → worst by info-value/T4-hour)

1. Retrieval baseline — no training, clean floor, zero self-deception
2. Loss-based token filtering — fits inside the first training run
3. Repeated tokens — cheap, clear metric
4. Python-only training — low marginal info (corpus already Python-heavy)
5. State quantization — needs a trained model first
6. Prefix tuning — marginal at 109M
7. Zero-training looping — likely null
8. Model soup — needs multiple checkpoints
9. Denoising as filter — unclear success metric
10. Deliberate contamination — high self-deception risk
11. Pipeline parallelism — P1 blocked, two-T4 unqualified
12. Weight grafting — donor/protocol risk
13. Architecture search — too expensive for T4

**Run this week:** retrieval baseline and loss-based token filtering.
**Forbid:** weight grafting (needs mappable donor + ≥2× PPL reduction in first 1,000 steps), deliberate contamination (needs ≥10M-token clean held-out set, FPR <1%, written contamination definition), architecture search (needs ≥1 completed P1 run, ≤50 configs, ≥100 T4-hours).

## Contradictions to resolve before using any of these numbers

1. **Three different throughput baselines are legitimate but not interchangeable:** 15,308 consumed tok/s (frontier/single-T4 pilot), 2,970.78 consumed tok/s and 1,473.20 scored targets/s (dense all-block, micro 2), 8,436 processed tok/s and 7,827 processed tok/s (different P0 configurations). Every budget must state its configuration and denominator.
2. **Two memory baselines:** 7.58 GiB dense all-block at micro 2, versus 12.84/13.15 GiB at micro 4 or frontier micro 8. The 13.6 GiB "85% margin" bar only applies to the first. Do not mix them in one feasibility claim.
3. **Session-cap violations:** architecture search's two 12 h confirmation runs and soup's 11.7 h session sit right at the 12 h cap; both need explicit sharding/checkpoint resume.
4. **P1 sequencing:** pipeline parallelism and several other designs assume a checkpoint or a qualified two-T4 path that does not exist. Their runtime math is not authorization.
5. **Contamination idea:** contained design only. Its kill switch requires hash verification, a single numbers-only output, and deletion of all weights/shards/log files.

## Curated shortlist (my read, not the agents' consensus)

1. **Retrieval floor** — CPU-only, decisive, and it invalidates future quality claims if the model can't clear it.
2. **Causal-vs-diffusion objective test** — ~3.6 h, attacks the project's foundational assumption before more infrastructure work is sunk.
3. **Dense two-T4 qualification + G0** — the unglamorous blockers from the previous round still gate everything else.
4. **Hardest-10% tokens / repeated tokens** — cheap ablations that can be folded into the first real training run rather than costing separate runs.

Everything else is a good idea waiting for a base checkpoint, a qualified two-GPU path, or more quota.
