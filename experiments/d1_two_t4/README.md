# Dense D1 GPU qualification kit

One bounded session measures dense all-block D1 throughput and process-resume
parity on the hardware it actually gets. The primary runtime is a single Colab
T4 through the Colab CLI; `--world-size 2` is the documented paired-T4 option.

- `qualify.py` — controller, hardware and micro-batch screen phases, resume
  runner, continuity checker, one evidence JSON with a flat `metrics` block.
- `package.py` — builds a self-contained Colab notebook (sources and a verified
  probe bundle embedded). Add `--owner` for Kaggle `kernel-metadata.json`.
- `dry_run.py` — CPU logic check: buffered log parsing, selection from measured
  peak allocation, kill-tree, and checkpoint comparison on a tiny real model.

Exact steps, thresholds, session cost and the JSON schema are in
[docs/T4_QUALIFICATION.md](../../docs/T4_QUALIFICATION.md).
