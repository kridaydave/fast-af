# training-v1 corpus: two buckets, code named absent

Built 2026-12-04 on the device (`poopmachine`, Linux x86_64, 4 CPUs, 7,725 MB, no
GPU, no Hugging Face token). Python 3.14.8 with `requirements-data.txt` installed
exactly: `datasets 5.1.0`, `huggingface_hub 2.2.0`, `pyarrow 26.0.0`,
`tokenizers 0.23.3`, `numpy 2.5.4`, `ahocorasick-rs 1.0.3`.

This directory records what the run wrote, as hashes recomputed from those files
(`record.py` regenerates `manifest.json`). The corpus and tokenizer themselves
stay on the device under `artifacts/training-v1/` and are ignored by Git.

## What the corpus is

| bucket | dataset_repo | revision | licence | documents |
| --- | --- | --- | --- | --- |
| web | `HuggingFaceFW/fineweb-edu`, `sample/10BT/` | `87f09149ef4734204d70ed1d046ddc9ca3f2b8f9` | odc-by | 45,661 selected of 45,666 read |
| math | `HuggingFaceTB/finemath`, `finemath-4plus/` | `e92b25a616738fe95dc186b64dfb19f9c8525594` | odc-by | 21,919 selected of 21,952 read |
| code | `bigcode/the-stack-dedup`, `data/python/` | `17cad72c886a2858e08d4c349a00d6466f54df63` | other; per-file permissive | **absent** |

Prepared at `--limit 200000 --seed 17 --validation-fraction 0.02`: 67,580
selected of 67,618 read — 66,187 train documents (44,693 web, 21,494 math) and
1,393 validation (968 web, 425 math). Removals: 3 exact duplicates, 3 near
duplicates, 32 documents matching a 13-word n-gram of a benchmark suite.
Prepared manifest fingerprint `d2cb1ed75c1aa891`, `smoke_only: false`,
`token_mix_enforced: false`.

Token counts, **MEASURED** by encoding every written document with the saved
tokenizer, one EOS per document, no truncation or padding:

| split | bucket | documents | UTF-8 bytes | tokens |
| --- | --- | --- | --- | --- |
| train | web | 44,693 | 215,019,949 | 47,246,220 |
| train | math | 21,494 | 107,503,868 | 30,695,745 |
| train | **total** | 66,187 | 322,523,817 | **77,941,965** |
| validation | web | 968 | 4,949,884 | 1,106,871 |
| validation | math | 425 | 2,013,486 | 564,354 |
| validation | **total** | 1,393 | 6,963,370 | **1,671,225** |

Zero unknown tokens in either split, zero roundtrip failures on the tokenizer's
own sample. So the corpus is 77,941,965 unique training tokens against the
~100M target (78% of it) and 1,671,225 validation tokens against 1M — larger, not
short. It is **two buckets, not three**, and no number measured on it describes
the corpus earlier runs used.

## Why code is absent, and what was not substituted

The Stack Dedup Python is `gated: auto` on the Hub: it needs a read token for an
account that has accepted its terms, and this device has none. Kriday confirmed
that plainly, so no fetch was attempted against it and no bytes were read.

Alternatives were checked before settling for two buckets. Each fails the shape
the lock pins, visibly rather than by preference:

- `bigcode/the-stack`, `bigcode/the-stack-v2`, `bigcode/starcoderdata` — all
  `gated: auto`.
- `HuggingFaceTB/smollm-corpus` `python-edu` — ungated, but it is The Stack v2
  (`stack-v2-train-full-ids`) filtered for educational score, and carries only
  `blob_id`/`repo_name`: no per-record licence. That is the attribution-stripping
  mirror the rules forbid.
- `codeparrot/github-code` — ungated, licence `other`, 115M files across 1,126
  mixed-language shards (1 TB), no bounded Python prefix to pin.
- `codeparrot/codeparrot-clean` — ungated, keeps a per-file `license` column, but
  the repository declares no licence at all, so there is nothing to read.

The code bucket is therefore recorded as `absent` in the source config — bucket,
`dataset_repo`, the locked revision, the locked licence and the reason — and
`prepare_corpus.py` carries that into the prepared manifest as `absent_buckets`,
so a two-bucket corpus cannot be read as a three-bucket one whose third source
was empty.

## The mixture does not build, and that is the finding

The recorded packed build was run twice (before and after the absent declaration),
with `--train-tokens 100000000 --validation-tokens 1000000 --seq-len 1024`, and
refuses both times, exit 2:

```
error: insufficient unique source tokens (no repetition allowed): {'code': {'available': 0, 'required': 49991680}}
```

The weights are enforced by quota (10/7/3 sequences per cycle, no oversampling),
the code pool is empty, so no 100M training bundle can be built from this corpus.
Producing one requires changing the token weights — a data decision, not a patch.
Nothing in the guards was relaxed to make a command start.

## Rebuild

```bash
python scripts/export_benchmarks.py --output artifacts/training-v1/benchmarks
python scripts/fetch_training_sources.py --bucket web  --output artifacts/training-v1/raw-web
python scripts/fetch_training_sources.py --bucket math --output artifacts/training-v1/raw-math
# sources.json is embedded verbatim in manifest.json under source_config.document
python scripts/prepare_corpus.py prepare --manifest artifacts/training-v1/sources.json \
  --output artifacts/training-v1/prepared --limit 200000 --seed 17 --validation-fraction 0.02
python scripts/train_tokenizer.py --train artifacts/training-v1/prepared/train.jsonl \
  --prepared-manifest artifacts/training-v1/prepared/manifest.json \
  --output artifacts/training-v1/tokenizer --vocab-size 32000 --seed 42 --report
for split in train validation; do python .verify/training-v1-corpus/measure_tokens.py \
  --tokenizer artifacts/training-v1/tokenizer/tokenizer.json --prepared artifacts/training-v1/prepared \
  --split $split --output artifacts/training-v1/$split-tokens.json; done
```

## Pinned lineage

- lock `configs/training_sources.lock.json` — `06a5035461e8627b1a4147dd7922ad3dbebf9271e5e01f47c7ed6c8f6d457abc`
- source config `artifacts/training-v1/sources.json` — `1410fd610b8e…`, embedded verbatim under `source_config.document`
- exports: web `d00e66784213…` / card `a0cc8998a204…`; math `c722855211cd…` / card `77b9162c…`
- prepared manifest `7ceee7cb8efe…`, fingerprint `d2cb1ed75c1aa891`
- prepared train `cb1258ed3a06…`, validation `7e8df07f4220…`
- tokenizer `8f4a9ed1c594…`, tokenizer manifest `dd43e9566f12…`
- benchmarks: HumanEval `9a1a4ebe90b4…` (164 tasks), MBPP `5e4fd112d2fc…` (974 tasks, all of
  full/prompt/train/validation/test)

Full hashes, per-source upstream parquet hashes, package versions and both splits'
counts are in `manifest.json`.

## Verified, and not

Verified on this device: the pinned revisions equal the locked commits and each
export manifest resolves to its source; the benchmark suites are complete (164
distinct HumanEval and 974 distinct MBPP task IDs, validated before any training
text was read); the decontamination and filtering counters above come from the
pipeline's own manifest rather than being restated; the tokenizer contract holds
(MASK0 EOS1 PAD2 UNK3 BOS4, vocab 32000, no truncation/padding); and the token
counts are stable — two independent passes over the written files, under a
byte-identical tokenizer (`8f4a9ed1c594…`), produced identical totals per bucket
and split. `pytest tests/test_prepare_corpus.py tests/test_build_training_mix.py
tests/test_data_prep.py` passes 24 tests in the Python 3.14.8 venv built from
`requirements-data.txt` plus `requirements-test.txt` (`pytest 9.2.0`).

Not verified: no packed bundle exists, so no packed-manifest audit
(`audit_training_data.py`) has run; the 50/35/15 mixture is unenforced for this
corpus; decontamination is scoped to 13-word n-grams and normalized 32-character
substrings and does not catch paraphrased or structurally altered benchmark text;
near deduplication is conservative SimHash at Hamming distance 3. No GPU, no
training, no Colab session was used.
