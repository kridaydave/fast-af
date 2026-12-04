# Running the dense D1 qualification on a Kaggle kernel

The Colab account that produced every number in `docs/T4_QUALIFICATION.md` and
`docs/T4_OVERHEAD_ATTRIBUTION.md` stopped serving T4 acceleration on 2026-12-04 at
16:37:10Z: `ColabRequestError ... variant=GPU&accelerator=T4: Service Unavailable`,
with zero sessions and zero active assignments on the account. This kit moves the
*same* measurement to a Kaggle kernel, which provides a free T4 on most GPU kernels.

Build it with the probe bundle embedded, so the kernel needs no dataset and no
internet:

```bash
python -m experiments.d1_two_t4.kaggle \
  --bundle probe-bundle --out d1-dense-kaggle
```

or point the same notebook at a Kaggle dataset when the bundle is too large to embed:

```bash
python -m experiments.d1_two_t4.kaggle \
  --dataset /kaggle/input/d1-probe-bundle --out d1-dense-kaggle
```

Then import `d1-dense-qualification-kaggle.ipynb` as a Kaggle notebook, set the
accelerator to **GPU T4 x2**, and run all cells. Kaggle keeps `/kaggle/working` as
the kernel's output, so `d1-dense-evidence.zip` comes back with the kernel.

## What does not change

- **The batch.** `THROUGHPUT_BATCH = ('compiled',)`, `guard` measured first as the
  instrument check and baseline, then `compiled`.
- **The caps.** `compile` 420 s, `throughput` 300 s, `JOB_CAP` 1100 s. A Kaggle
  kernel's own timeout is not extended either.
- **The tolerance.** 1e-3 relative on `masked_ce` and 5e-3 on `grad_norm` against
  `guard`; outside it `compiled` is a changed configuration that requalifies and is
  never an improvement to `guarded`.
- **The stop and the bands.** 6,000 processed input tokens/s stop, 13,000 green band.
- **The guard.** `nvidia-smi` is the first thing the `hardware` phase reads and it is
  still required. A failed diagnostic still never voids a landed measurement, and a
  phase that cannot finish inside its cap records `COMPILE_FAILED` or
  `NOT_TRIED_BUDGET` with its reason rather than a number.

## What changes

- **The host.** Kaggle's kernel image, its CUDA build and its driver, not Colab's.
  Rates from the two are not interchangeable, so every evidence file names the
  device and the provider it was measured on.
- **The bundle arrives one of two ways**, stated by the notebook rather than assumed:
  embedded as a base64 zip inside the extract cell (default, needs no dataset and no
  internet), or mounted from `/kaggle/input` and copied into the working directory.
  Either way `load_manifest(verify_hashes=True)` runs before any update, and the
  controller refuses a bundle whose hashes, context or vocabulary do not match.
- **`/kaggle/working` replaces `/content`** as the writable root. Nothing is
  installed, nothing needs root, and no credential is used.
- **The hardware gate can be asked to step aside, but the verdict cannot.** On a card
  that is not a Tesla T4 the notebook stops in the guard cell unless `REFERENCE = True`
  is set on purpose. With it set, every rate is labelled with the card it came from
  and the verdict is `REFERENCE_ONLY_DEVICE` with `clears_t4_stop: false`: **a P100
  number is a separate measured configuration and never clears the T4 bar.** That is
  what `--reference-device` does in the controller and in the benchmark, and it is why
  the flag exists at all rather than a silent relaxation of the guard.

## What the evidence carries

`qualification.json` records `device` (names and capabilities) beside the verdict,
and `hardware.json` keeps the `nvidia-smi` text and topology. A reader can tell from
the evidence alone which card a rate belongs to, whether the frozen T4 stop was
cleared, and — when it was not — whether the shortfall was the batch, the budget or
the hardware.
