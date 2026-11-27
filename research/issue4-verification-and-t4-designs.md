# Issue #4 verification and T4-constrained design roundup

Recorded 2026-11-27. Source: [issue #4](https://github.com/kridaydave/fast-af/issues/4), "Research roundup: small models + RL (Nov 2026)".

This note has two parts: (1) verification of every claim in the issue against primary sources, and (2) eight design proposals produced by parallel research agents under fast-af's actual T4/Kaggle constraints. **None of the proposals is authorized work**; they are hypotheses and experiment designs, not results. Paper and vendor numbers below are labeled PAPER/VENDOR and must not be reported as fast-af MEASURED results.

Delegation note: the first verification wave and eight native subagents were blocked because `opencode/hy4-flash-free` access is disabled for child runs in this workspace. Verification was completed by direct HTTP fetch of the primary sources; the eight design agents ran on `opencode/beam-free`.

## 1. Verification

All 17 distinct URLs in the issue body and comments resolve. No fabricated papers, links or model cards were found.

| Claim | Verdict | Primary-source detail |
|---|---|---|
| NanoI1-155M | VERIFIED (VENDOR) | HF card: 155M decoder-only, ~998B train tokens, 2048 ctx, Apache-2.0, custom code (`auto_map` to `modeling_nanoi1_hf`). MLA latent dim 256 in `config.json` (`kv_latent_dim: 256`); card claims 6× smaller KV cache than MHA at same width and ~1.45M tok/s on 8× H100 NVL. No T4 number. |
| Kernel Ridge Attention | VERIFIED (PAPER) | arXiv 2611.23896. 31M params / 100M tokens: PPL 88.00, −9.47% vs Transformer++, −20.68% vs Gated DeltaNet; 1.03M pred tok/s, 31.77 ms eight-GPU step, 1.165 MiB state at 4K/8K; 8× RTX 5090. |
| Factorial ablation | VERIFIED (PAPER) | arXiv 2611.24540. 51.5M active params, 1024 ctx, nominal 300M-token budget. MoE, Muon and GDN hybrid give the largest gains; matched-parameter attention gate adds little; two seeds. Paper explicitly says training time, energy and inference speed are **not** matched. |
| LoCoJAX | VERIFIED (PAPER) | arXiv 2611.16301v3. 1.3–3.6× faster Qwen3-0.6B GRPO steps vs tuned Pathways on 8–64 TPU v7x; host orchestration 36% of step time at 0.6B. TPU-specific systems result. |
| Simpler Tiny Recursive Models | VERIFIED (PAPER) | arXiv 2611.23677. Single EMA state with jittered rates; +3.8 Sudoku-Extreme, +8.4 PPBench, +5.4/+0.5 ARC-AGI-1/2 points vs TRM. Code "upon acceptance" — issue's "no code yet" is correct. Not an LM result. |
| InfuseLoop | VERIFIED (PAPER) | arXiv 2611.22426. ~0.6B, 28-layer shared backbone, 1B train tokens, GB200. At 8 loops: −3.4–17.1% PPL vs vanilla PLT, 0.3% extra decode time vs PLT (23.3% vs non-looped). |
| LoopRes | VERIFIED (PAPER) | arXiv 2611.31094v2. +29.1% over SFT for Qwen3-1.7B-Base at 2× compute, 6 LLMs / 9 benchmarks, up to 30B. Code public at `NUS-HPC-AI-Lab/LoopRes` (MIT). |
| VOPD | VERIFIED, ISSUE OVERSTATES CODE | arXiv 2611.30325. Qwen3-4B teacher → Qwen3-1.7B student, A100 GPUs, eight math benchmarks. The linked `juntongshi48/VOPD` repo contains only a README (1 commit), so "code available" is not usable code. |
| Integral DeltaNet | VERIFIED (PAPER) | arXiv 2611.32063. 340M/15B and 1.3B/100B FineWeb-Edu tokens; efficiency and decoding latency measured on B300. |
| ELGO | VERIFIED (PAPER) | arXiv 2611.31939. Ouro-1.4B-Thinking: avg@8 64.20 vs 62.32 GRPO across five math benchmarks; frozen anchor teacher, anchor refresh by KL threshold. |
| Stable Gated DeltaNet-2 | VERIFIED (PAPER) | arXiv 2611.34051. Symmetric erasure + decay-regulated residual writing; 1.55–1.6B models, 16 H800, +6.80 128K RULER (recurrent), +0.62 hybrid accuracy. |
| Sliding-Window Gated DeltaNet | VERIFIED (PAPER) | arXiv 2611.33257. 340M/15B tokens; RTX 6000D 4K prefill + equal decode: 80.888 s vs 92.005 s for GDN2 (12.1%); FP32 weights, BF16 autocast. |
| Rumble-2-Flash | VERIFIED (VENDOR) | HF blog, 2026-11-18. 0.5B ASR, 40+ languages, Apache-2.0, Transformers/vLLM; >7,000 RTFx on full batches. ASR, not LM decode speed. |
| Unsloth v0.1.923-beta | VERIFIED (VENDOR) | GitHub release. "Inkling 2 Mini runs up to 1.9x faster on all GPUs for decoding"; AsyncGRPO 29–40% less time per step and 2× faster GRPO rollouts on Strix Halo. Device-specific vendor claims. |
| llama.cpp v1.1.0 | VERIFIED | GitHub release. Adds `target-bpw`/`target-size` per-tensor quantization with resumable state file and splits DFlash into separate draft methods. No speedup claim. |

Conclusion: issue #4 is a reliable reading list. Its own caveats (vendor-reported, no T4 numbers, single model/domain) are accurate; the only correction needed is that VOPD has no usable public code.

## 2. Eight T4-constrained designs (ESTIMATE, not results)

### 2.1 Quantization and serving
Common protocol: one Colab T4 (16 GiB, sm75, fp16), prompt 512 + 512 generated tokens, greedy, batch 1, 1 warmup + 5 runs; log `tokens_emitted`, `passes`, `wall_ms`, `tok_s`, `peak_vram_gib`, `model_bytes`, `kv_bytes`, `output_sha256`.
- **Exp 1:** llama.cpp v1.1.0 per-tensor bpw/size sweep on a SmolLM2-135M GGUF proxy (F16, Q4_K_M, target-bpw 4.0/4.5/5.0). FAIL if no ≥1.10× tok/s win over same-run fp16; INCONCLUSIVE if quality unmeasured.
- **Exp 2:** latent KV benchmark — **likely negative for D1**: attention KV is 2 heads × 64 dims = 128 dims/layer ([d1_model.py:28](/home/kriday/fast-af/scripts/d1_model.py:28)), below the proposed 256-d latent; GDN state is 128×256 per head and needs separate math. FAIL if <2× memory reduction or >5% added latency.
- **Exp 3:** draft-free n-gram fallback as a replacement for the unavailable DFlash2 path; FAIL if accepted rate <0.1 or no ≥1.10× win.

### 2.2 Looped models (L1v2.1)
Four arms × 2 seeds (42, 123): A unlooped, B plain looped, R1 = B + LoopRes-lite loop-aware keys and residual window W=2, R2 = R1 + STRM-lite jittered EMA state + ELGO-lite extrapolated-teacher distillation; InfuseLoop cross-block injection only as a gated sub-ablation. 100M consumed tokens per arm/seed (ESTIMATE 3–4 T4-h each). Keep existing `F_train`/`F_infer` ±10% compute-matched rules; TPS is reported, never a pass bar. PASS requires ≥1.0% val-NLL win in both seeds at matched `F_train`, S>1 actually contributing, no loss spikes, and exact resume. All paper loop counts, windows and rates are sweep variables, never defaults.

### 2.3 MoE + Muon matched-compute pilot
Control dense D1 vs A1 (Muon on 2D weights), B0 (4 experts, top-2, FFN split into hidden 432, total params still ~109M, active ~82.6M), B1 (MoE + Muon). Primary: Control vs B1 at 150M **consumed** tokens; secondaries at 75M. FAIL if B1 val masked CE is not ≥0.01 nats lower, if peak >13.6 GiB, or on expert collapse. **Denominator warning:** 300M consumed ≈ 7.1 h, but 300M *scored targets* ≈ 3.12B consumed ≈ 73.8 h. DDP numbers are ESTIMATE until two-T4 qualification passes.

### 2.4 Tiny RL / on-policy distillation
Prerequisites: a D1 checkpoint with ≥10% parseable completions (none exists), approved non-smoke tasks from the unmerged `origin/t3/tasks-and-feedback` branch, and sealed splits. Single-T4 GRPO-lite: K=4 completions/task, frozen decode policy and reward template, group-advantage weighted masked CE with clipped negative advantages, LR 1e-5, matched-compute SFT/RFT baseline. ESTIMATE ~8 wall-hours, ~6,000 rollouts. PASS: ≥5 absolute points dev solve rate with CI excluding 0 and ≤5% val-CE regression. Deferred: true GRPO/PPO, 4B-teacher distillation, scaled code RL.

### 2.5 GDN mechanisms
Three independent flags on `chunk-tc`: symmetric erasure, window-32 local mixing, dual integral state. Order: CPU parity → chunked parity → layer/full parity → T4 parity → resume → 100-step throughput probe. Tolerances unchanged; FP32 residuals/norms/state/solve mandatory. Architectural kill: if a mechanism is not expressible as a unit-triangular chunk solve, reject it. PASS needs peak ≤10.0 GiB and ≥6,750 processed tok/s (80% of the 8,436 baseline). ESTIMATE 2–2.5 h T4 total.

### 2.6 Closing G0–G3
G0: frozen `humaneval_n: 164`, completion protocol, greedy, SmolLM2-1.7B, ±6 points of 22.6; ESTIMATE ≤1 T4-h. G1: `bench/token_baseline.py` capture/comparison; <0.1 T4-h. G2: author decoder vs our loop on MBPP-500 with τ=0.9/0.7/0 and multiple step counts, teacher-forced likelihood check; ~10 × ≤20-min shards. World A (no code signal) switches the endpoint to NLL/gPPL. G3: 200-step all-block `chunk-tc` probe plus 100–200M-token smoke pretrain, freeze manifest/tokenizer/decode hashes. Any failed gate keeps P1 blocked. HumanEval is never tuned.

### 2.7 Broad-base data recipe
One 100M-token candidate: FineWeb-Edu 30%, permissive Stack v2 20%, FineMath/OpenWebMath 15%, Wikipedia 15%, Gutenberg 10%, technical docs 10%; document-hash splits, 13-gram + MinHash-LSH decontamination, frozen tokenizer. **Arithmetic correction:** the agent's runtime used 1,473 scored targets/s as if it were consumed tokens; 100M *consumed* tokens is ~1.8 h pure compute (~2.5 h with 35% overhead), while its 25.5 h figure corresponds to 100M *scored targets* (~1.04B consumed). Also, the current [project plan](/home/kriday/fast-af/docs/PROJECT_PLAN.md) authorizes no new dataset download, so this recipe needs an explicit decision before any acquisition.

### 2.8 Adversarial feasibility review
Ranked do-not-do-yet: MoE/siblings, RL, mixer swaps, loop retrofits, quantization claims, speculative decode, broad-base training on the smoke corpus, long two-T4 pretraining, paper/vendor numbers as local results, and architecture choice from the Factorial study. Preconditions are a qualified base, G0/G1/G2, two-T4 resume, matched FLOPs, and frozen protocols. Testable this week: G0 calibration, dense two-T4 qualification, and a CPU-only data/tokenizer provenance audit. Protocol violations are INCONCLUSIVE, never PASS.

## 3. Cross-cutting conclusions

1. **Denominators first.** Every budget must say consumed, processed or scored tokens; mixing them changes runtime estimates by ~6×.
2. **Ordering holds.** These are designs, not authorizations. P1 stays blocked until G0–G3 and dense two-T4 resume/throughput qualify.
3. **Paper transfer is the main risk.** sm75/no-bf16, 109M vs 0.6–30B models, AR vs block diffusion, and different data make all vendor/paper numbers hypotheses only.
4. **Cheapest real progress:** G0 calibration, the ≤20-min dense two-T4 qualification job, and the CPU-only provenance/decontamination audit.
