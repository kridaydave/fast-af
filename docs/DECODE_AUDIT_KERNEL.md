# Running the decode-policy audit on a Kaggle kernel

This is the kernel specification for the decode-side measurement — the audit that
`#10` carries as a Colab entry and that is still UNMEASURED. Nothing here is pushed
to Kaggle: this document, the task module and the packaging are the whole deliverable,
so that when a GPU slot appears the measurement is one `--task` away.

Build the kernel:

```bash
python -m experiments.d1_two_t4.kaggle \
  --task decode-audit \
  --dataset /kaggle/input/faaf-decode-weights \
  --slug kridaydave/faaf-decode-audit \
  --out faaf-decode-audit-kernel
```

That writes `d1-dense-qualification.py` and `kernel-metadata.json` (the kit's fixed
filenames) plus `package.json` recording the task, the embedded-source hash and the
caps. Pushing it is a separate, deliberate step:

```bash
kaggle kernels push -p faaf-decode-audit-kernel   # not run from this repository
kaggle kernels output kridaydave/faaf-decode-audit -p faaf-decode-audit-evidence
```

**Do not assume a slot arrives.** The account holds 30 unused GPU hours and the free
tier was not scheduling it at all on 2026-12-05. The kernel is built and reviewable
without one; a run is a separate decision.

## The slug, the id and the caps

| | |
| --- | --- |
| slug (URL) | `kridaydave/faaf-decode-audit` |
| kernel id (metadata) | `kridaydave/faaf-decode-audit`, but a kernel's metadata id and its URL slug can differ, because the slug derives from the title — a status read on the id then fails with a permission error that looks like a private-kernel problem. Read the slug back from `kaggle kernels list` before trusting either. |
| hardware | one Tesla T4, `CUDA_VISIBLE_DEVICES=0` pinned; a Kaggle GPU kernel presents two T4s and the second is recorded as present and unused |
| internet | **off**. The weights are a read-only dataset mount. |
| caps | `hardware` 60 s; `audit` 2400 s; job budget 2400 s (`JOB_CAP`). No phase cap is extended mid-run. |
| arms | 2 models × 4 policies = 8, declared before the first starts |
| generation | 256 tokens per prompt, 12 prompts, seed 0 |

A non-T4 host is refused unless the kernel is packaged with `--reference-device`, and
then the verdict is `REFERENCE_ONLY_DEVICE` and nothing in it clears a T4 claim. A CPU
row is a substitution, recorded as one, not a T4 number.

## The prerequisite this kernel has that the others do not

The qualification kernels need no dataset because their bundle is embedded. The audit
measures two decoder weights sets (≈ 600 MB together), which is too large to embed, so
it takes a **private Kaggle dataset** mounted read-only:

```
/kaggle/input/faaf-decode-weights/
  smoldlm-144m/    config.json  modeling_smoldlm.py  *.safetensors  tokenizer.json
  smollm2-135m/    config.json  *.safetensors  tokenizer.json
```

One directory per `bench/config.yaml` model id. The kernel refuses to start when a
snapshot has no `config.json`, naming the path it expected, rather than failing later
on a Hub call that cannot happen offline. `bench/backends.py::load_smoldlm` reads a
local snapshot directory when `repo` is one, and still records the sha256 of the
`modeling_smoldlm.py` it loaded as `model_source_sha256`.

**This is the one place the port touches the instrument**, and it is a fetch change,
not a decoding change: the same files, read from a mount instead of the Hub.

## What it measures, and what it does not

Same frozen instrument as `#10`: the prompt set `bench/prompts/decode-audit-v1.json`
(8 code + 4 prose prompts, sha256 `9f05b601…`), the four policies frozen in
`bench/decode_policy.py`, and the screen in `bench/degeneration.py` (distinct-1,
distinct-2, rep4, `soup_char_frac`, delimiter scan, `ast.parse`).

It records, per arm, both poolings of the token rate — `sum(tokens)/sum(seconds)` over
the whole timed window including prefill, and the per-case median — because a single
rate with an unstated pooling has caused a number to be read as the wrong thing
before. Neither is the 1k-in/1k-out speed contract of `results_t4.yaml`.

It does **not** measure training quality, and it does not qualify a model. The only
bars in its output are the screen's own, fixed before any run and quoted with their
source. There is **no quality pass/fail** and **no policy-versus-policy bar**:
`comparison_bar` is `NOT_SET` and says why, because a paired effect size for a
policy comparison has to be chosen deliberately and stated before the measurement
that judges by it — not invented inside a task to make a verdict exist.

## What the evidence carries

`decode-audit-evidence.zip` in `/kaggle/working`:

| file | what it is |
| --- | --- |
| `decode-audit.json` | the verdict, every declared arm and its status, `by_policy`, the prompt-set hash, the provenance record |
| `decode-audit-<model>-<policy>.json` | one per measured arm: the instrument's row verbatim, with raw continuations and per-prompt metrics |
| `hardware.json` | the card, capability, total memory, torch build, CUDA version and `nvidia-smi` |
| `host.json` | the kernel's own record: source commit, embedded hash, devices present and visible, whether the second card was unused |
| `failure.txt` | only on a failed run, with the traceback |

`decode-audit.json` is the file to read, and the field that answers the thesis is
`verdict.by_policy.<policy>.models.<model>` — `rep4`, `soup_char_frac`, `distinct_1`,
the code verdict counts and the parse/delimiter rates. `runs[].provenance` carries the
same `sources_sha256` the other tasks emit, checked against the kernel's own
`BUILD.json` (`matches_build`), so a row cannot claim a tree it did not run.

## Status

**UNMEASURED.** No kernel has been pushed and no GPU has run this. The toolchain is
covered by `tests/test_decode_audit_kaggle.py` on the CPU, which is where a wiring
claim belongs; a degeneracy number is not in this document and will not be until a
T4 row exists.
