# 2026-12-04 truncated attribution run

One Colab T4 through the Colab CLI, torch 2.14.1+cu130 / CUDA 13.0, synthetic
fixture (`train-00000.bin`…, 128 train / 32 validation sequences, context 1024,
block 32, vocab 32000). **The session died at ~12 minutes of its 1,200 s provider
cap, mid-run, and took the VM with it.** Everything here was downloaded before it
died; nothing here is reconstructed.

What survived, and its label:

| File | Content | Status |
| --- | --- | --- |
| `screens.json` | micro-batch screen: micro 8 OOM, micro 4 PASS 20.716 s / 2 updates at 14,134,778,368 B, micro 2 PASS 22.736 s / 2 updates at 8,136,921,088 B | MEASURED |
| `screen-micro02.json`, `screen-micro04.json` | those two rows in full | MEASURED |
| `throughput-guard.json` | the `guard` candidate's warmup plus all three timed windows with per-update `stage_seconds`, `compute_seconds`, `step_seconds` and staging sub-segments | MEASURED, but `status: RUNNING` — this is the mid-run copy written inside the window loop; the final write never landed |
| `throughput-guard.log` | the same three window rows as newline-delimited JSON, plus the profiler's `profiler_start` / `profiler_stop` | MEASURED |
| `session.log` | the `colab exec` stream, including the 30 s kernel-silence `TimeoutError` that ended the stream while the kernel kept working | MEASURED |

What did not survive, and is therefore **UNMEASURED** in this run: `wall_seconds`
and the wall pooling, `hardware.json` and its provenance block, `resume/` and its
continuity counters, `candidates.json`, `qualification.json`, `profile-guard.txt`
(the profiler ran — `profiler_stop` is logged — and its table was lost), and the
`fast` and `alloc` candidates, which never started. The controller could not
record `NOT_TRIED_BUDGET` for them because the controller died with the VM.

Selection is unchanged from the record: micro 4 exceeds the 13,291,523,276 B
(85%) margin and micro 2 is selected. Windows 44.590 + 43.630 + 43.998 =
132.218 s timed; warmup 23.762 s.
