# training-v1 v2 bundle: packed at the 768-entry tokenizer

Built 2026-12-04 on the same device from the prepared corpus recorded in
`../training-v1-corpus/`, which stays the corpus artifact of record. This bundle
is the one `FROZEN['v2']` can run on: the v2 cell is a 3.63M-parameter design at
vocabulary 768, and `resolve_frozen(bundle, 'v2')` refuses any other vocabulary,
so the 32k corpus cannot be packed for it. Nothing in §8.1 or the arms is changed
here; FAAF-12 owns those numbers and this record is their input.

## MEASURED: what the 768 tokenizer costs

The tokenizer is a 768-entry byte-level BPE (`vocab_size` 768, seed 42, trained
on `prepared/train.jsonl` only, same special IDs MASK0 EOS1 PAD2 UNK3 BOS4, no
truncation or padding, zero unknown tokens and zero roundtrip failures on its
100 MB sample). Both tokenizers were run over the identical written files, so the
UTF-8 byte totals are the same and only the token counts differ:

| split | UTF-8 bytes | tokens at 768 | tokens at 32k | **bytes/token at 768** | bytes/token at 32k |
| --- | ---: | ---: | ---: | ---: | ---: |
| train | 322,523,817 | 147,538,922 | 77,941,965 | **2.1860** | 4.1380 |
| validation | 6,963,370 | 3,174,853 | 1,671,225 | **2.1933** | 4.1666 |

Per bucket at 768: train web 93,868,936 (44,693 documents), math 53,669,986
(21,494); validation web 2,187,055 (968), math 987,798 (425).

**What that means for the comparison, stated as a measurement rather than a
note:** a 1,024-token context covers 2,238 UTF-8 bytes at 768 against 4,237 at
32k, so the same context reaches 52.8 % of the text. One seed's 9,799,680 tokens
is 21,422,348 bytes — **6.64 % of the corpus by bytes** (it is 12.57 % of it
counted in 32k tokens, which is the same physical text twice counted differently).
The run is not corpus-bound either way: the 7:3 mixture can build 6,591 cycles
against the 957 it needs.

## What was packed

`build_training_mix.py` at the pinned 7:3 web:math weights, default
`WEIGHTS = {'web': 7, 'math': 3}`, 10-sequence cycles, no repetition:

| split | cycles | tokens | sequences | web tokens (sequences) | math tokens (sequences) |
| --- | ---: | ---: | ---: | ---: | ---: |
| train | 957 | 9,799,680 | 9,570 | 6,859,776 (6,699) | 2,939,904 (2,871) |
| validation | 24 | 245,760 | 240 | 172,032 (168) | 73,728 (72) |

The budgets in the pin are hit exactly — 957 and 24 whole cycles, no rounding —
so no pinned number disagreed with the corpus by even one cycle. Documents after
packing: train 3,176 web and 1,188 math, with one partially used document at each
bucket's quota boundary; validation 55 web and 42 math, one partial each. Unused
candidate tokens are recorded in `manifest.json` (train: web 87,009,160, math
50,730,082).

Audit, MEASURED by `audit_training_data.py` over the full 67,580-document
candidate corpus with the source config supplied: `passed: true`, 0 detected
benchmark overlaps, 0 detected exact or near duplicates, shard hashes verified on
both splits, 0 unknown tokens, 0 roundtrip failures. The scope is the recorded
one — 13-word n-grams, normalized substrings of at least 32 characters,
conservative 64-bit SimHash — and does not cover paraphrases.

## Pinned lineage

- tokenizer `artifacts/training-v1/tokenizer-768/tokenizer.json` — `c0e723b6e411f39b55efeee5ea32a5101eccd5d034538e16638179c99db8cd95`
- tokenizer manifest `910f0606749fd2e81cbfdf58d809e07359b5e371a560c33fc67b1d9862cb9d4f`, prepared manifest `7ceee7cb8efe…`
- bundle manifest `ce05d6e04c876897abcc00d1ea7cc5bf1f76211ef01f45068ac56fdcf8d66434`, fingerprint `e8f64506334b4184`
- `train-00000.bin` `151e176e4b7b76f3161fe06adf76609de7a80d6e8f176e87e41d96d183af9170` (19,599,360 bytes)
- `validation-00000.bin` `b2191365d62acd630559c75d7a04199e394471125e1afbd3938860a27ab57ff1` (491,520 bytes)
- audit `3bb3fc00b01c…` at `final-v2-768/audit.json`

### Fields `FROZEN['v2']` still leaves `None`

`freeze_pins` hashes `bundle/tokenizer.json` and `bundle/manifest.json`, so the
three empty pins fill from this bundle:

```
'tokenizer_sha256':        'c0e723b6e411f39b55efeee5ea32a5101eccd5d034538e16638179c99db8cd95'
'fixture_manifest_sha256': 'ce05d6e04c876897abcc00d1ea7cc5bf1f76211ef01f45068ac56fdcf8d66434'
'shard_sha256s':           {'train/train-00000.bin': '151e176e4b7b…af9170',
                            'validation/validation-00000.bin': 'b2191365d62a…57ff1'}
```

## Rebuild

```bash
# prepared corpus from ../training-v1-corpus/README.md, then:
python scripts/train_tokenizer.py --train artifacts/training-v1/prepared/train.jsonl \
  --prepared-manifest artifacts/training-v1/prepared/manifest.json \
  --output artifacts/training-v1/tokenizer-768 --vocab-size 768 --seed 42 --report
for split in train validation; do python .verify/training-v1-corpus/measure_tokens.py \
  --tokenizer artifacts/training-v1/tokenizer-768/tokenizer.json \
  --prepared artifacts/training-v1/prepared --split $split \
  --output artifacts/training-v1/$split-tokens-768.json; done
python scripts/build_training_mix.py --prepared artifacts/training-v1/prepared \
  --tokenizer-dir artifacts/training-v1/tokenizer-768 --output artifacts/training-v1/final-v2-768 \
  --train-tokens 9799680 --validation-tokens 245760 --seq-len 1024
python scripts/audit_training_data.py --bundle artifacts/training-v1/final-v2-768 \
  --prepared artifacts/training-v1/prepared --source-config artifacts/training-v1/sources.json \
  --out artifacts/training-v1/final-v2-768/audit.json
```

## Verified, and not

Verified: the cycles, tokens, per-bucket quotas and sequence counts above come
from the bundle's own manifest with every shard hash recomputed from disk; the
audit passed over the whole candidate corpus; 27 tests pass on
`test_build_training_mix`, `test_prepare_corpus` and `test_data_prep` in the
Python 3.14.8 venv.

The build also fixed a cwd-dependent bug it hit: the builder resolved each
source's `export_manifest` against the process's working directory although the
prepared manifest records it relative to the source config beside the prepared
directory, so an identical build succeeded or failed depending on where it was
launched. It now resolves beside the prepared corpus, and
`test_source_evidence_resolves_beside_the_prepared_corpus` fails on the old line.

Not verified: no v2 comparison run exists, so nothing here says how either arm
learns; the arms, §8.1 and the decision rule are unchanged and belong to FAAF-12;
decontamination keeps the same method scope as the corpus record. No GPU, no
training, no Colab session.
