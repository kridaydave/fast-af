# 2026-12-04 compile batch

One Colab T4 through the Colab CLI from merged master `604215d`, torch 2.14.1+cu130,
CUDA 13.0, synthetic fixture, the record's configuration (`chunk-tc`, fused AdamW,
fp16 autocast, global batch 64, micro 2, accumulation 32, all-blocks, context 1024,
block 32). Four conditions by the frozen recipe, each in its own process.

| Phase | Status | Seconds | What it measured |
| --- | --- | ---: | --- |
| hardware | PASS | 4.18 | Tesla T4 / SM75, one device |
| screen-micro08 | FAIL | 15.88 | OOM |
| screen-micro04 | PASS | 47.13 | 2 updates, peak 14,134,778,368 B — rejected on the 85% margin |
| screen-micro02 | PASS | 50.81 | 2 updates, selected |
| resume | PASS | 110.16 | continuity |
| throughput-guard | FAIL | 175.07 | **numbers landed**: wall 152.293 s, 5,163.92 wall, 6,099.95 steady, peak 8,151,225,344 B. The status is FAIL and the controller then refused the default candidate's verdict. **The cause is not retained in this session's artifacts** — the phase exit code is 1 and no traceback survives; `profile-guard.txt` is a *completed* table, so it does not itself show a profiler exception. The profiler pass is the consistent explanation and it was **confirmed on a later run**: the 16:04Z session on the same torch (2.15) recorded `profile_status: AttributeError: 'FunctionEventAvg' object has no attribute 'cuda_time_total'` while `guard` kept its PASS. In *this* session the cause is inference, not observation, and the record says so. |
| throughput-compiled | FAIL | 300.00 | **UNMEASURED**: phase cap hit during Inductor compilation; one warning line and no update row |
| throughput-prefetch | PASS | 157.89 | wall 151.751 s, **5,182.40 wall**, 6,102.24 steady, bit-identical rows, stage 0.0584 s against guard's 0.0259 s |
| throughput-prebuilt-repeated | SKIP_BUDGET | — | never ran, 222 s remaining against a 300 s cap |

Session held 10:38:05–10:52:58 UTC = **893 s = 0.248 h** of the 1,200 s provider cap.
The gate is not cleared: the best measured wall rate today is 5,182.40 against 6,000, and
the compile lever is unmeasured for a phase-budget reason rather than a numeric one.
