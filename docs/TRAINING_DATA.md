# Reproducible training corpus

The training-v1 build targets approximately 100M unique training tokens and a
separate 1M-token validation set. This is the first smoke-pretrain corpus in the
project plan, not the later multi-billion-token pretrain. Sources are fixed in
`configs/training_sources.lock.json`: The Stack Dedup Python, FineWeb-Edu
sample-10BT, and FineMath finemath-4plus. Each source and evaluation set has an
immutable Hugging Face commit. Source dataset cards and available per-record
attribution/license metadata are retained with the exports and document index.

## What training-v1 is: two buckets, code absent

The 2026-12-04 build ran on a device with no Hugging Face token, so the code
bucket is not in it. `bigcode/the-stack-dedup` is gated (`gated: auto`, token plus
accepted dataset terms) and no ungated substitute fits the lock's shape: the
`the-stack`, `the-stack-v2` and `starcoderdata` mirrors are gated too,
`HuggingFaceTB/smollm-corpus` `python-edu` is The Stack v2 without per-record
licence metadata, `codeparrot/github-code` is 1 TB over 1,126 mixed-language
shards with licence `other`, and `codeparrot/codeparrot-clean` declares no
licence. A source config therefore declares an unavailable bucket explicitly
rather than dropping it silently:

```json
{"absent": [{"bucket": "code", "dataset_repo": "bigcode/the-stack-dedup",
  "revision": "<40-character-locked-commit>", "license": "<locked licence>",
  "reason": "<why no bytes were read>"}]}
```

`prepare_corpus.py` validates each entry (every field a nonempty string, an
immutable revision outside smoke mode, no bucket that also has a source) and
records the list as `absent_buckets` in the hashed prepared manifest, so a
two-bucket corpus cannot be mistaken for a three-bucket one whose third source
was empty. The measured result is 67,580 selected documents — 66,187 train
(44,693 web, 21,494 math) and 1,393 validation — **77,941,965 unique training
tokens** and **1,671,225 validation tokens** under the 32k tokenizer. The v1
mixture of 50/35/15 then refuses (`insufficient unique source tokens (no repetition
allowed): {'code': {'available': 0, 'required': 49,991,680}}`), so this corpus
cannot produce a packed 100M training bundle and no run may describe itself as
using the three-bucket corpus earlier runs used.

Under the frozen two-bucket mixture (§ *The mixture the builder enforces* below,
`docs/LEARNING_COMPARISON_V2.md` §8.1) the same corpus is mixable up to **6,591
whole cycles = 67,491,840 training tokens**, web the binding bucket; 100M is out of
reach at any mixture these buckets allow. No packed bundle has been built from this
corpus: this record is a prepared corpus plus its token measurements, and the v2
cell's requirement (9,797,632 unique tokens, 12.57 % of it) sits well inside the
ceiling.

Install the versions recorded in `requirements-data.txt`. Source access to The
Stack requires an HF read token for an account with accepted dataset terms; the
export CLI accepts a local secure token file and does not log its value.

```bash
python scripts/export_benchmarks.py --output artifacts/run/benchmarks
python scripts/fetch_training_sources.py --bucket code --output artifacts/run/raw-code --token-file /path/to/secure/token
python scripts/fetch_training_sources.py --bucket web --output artifacts/run/raw-web
python scripts/fetch_training_sources.py --bucket math --output artifacts/run/raw-math
```

Each exporter streams bounded, ordered pinned parquet shards, retaining text of
200–200,000 UTF-8 bytes and recording shard paths, row indices, byte counts,
export hashes, card hash, lock hash, and package versions. `source_record` retains
upstream metadata (including URLs or repository/license fields when present).
These are deterministic source prefixes, not a random sample of the entire
upstream dataset. The code corpus uses its upstream deduplication plus our local
exact and conservative near-deduplication.

### Held-out feasibility cases

`feasibility/` holds the base feasibility suite: held-out evaluation cases and
their manifest that must never enter a training split, a distillation/SFT mix or
an audit input. `scripts/prepare_corpus.py` enforces the exclusion by directory
name, so it covers a future cases version without a code change, and refuses
before reading any bytes:

- a source file in the sources manifest,
- a benchmark entry,
- a prepared corpus passed to `build_training_mix.py` or the token packer,
- a prepared manifest, including the copy carried inside a bundle, that names a
  path under `feasibility/` (the audit path refuses it too).

A refused input raises `ValueError` naming the path and exits 2 from the CLIs.
The refusal is not a warning and has no override: if a source genuinely belongs
under that directory, the data decision comes first and the case data moves.
Grading a checkpoint on the suite and then training on the same text would make
the score circular, which is why the boundary is enforced in the pipeline rather
than promised in a note.

Build a sources JSON as documented in `DATA_PIPELINE.md`, with `export_manifest`
for each source and benchmark entries as objects containing `path`,
`dataset_repo`, and `revision`. Supply both complete evaluation suites:
HumanEval/0..163 and all 974 MBPP tasks across full/prompt, train, validation,
and test. This decontaminates all splits and is independent of which MBPP tasks
will later be scored. Benchmark text is used for exclusion, never model training.

```bash
python scripts/prepare_corpus.py prepare --manifest artifacts/run/sources.json \
  --output artifacts/run/prepared --limit 200000 --seed 17 --validation-fraction 0.02
python scripts/train_tokenizer.py --train artifacts/run/prepared/train.jsonl \
  --prepared-manifest artifacts/run/prepared/manifest.json \
  --output artifacts/run/tokenizer --vocab-size 32000 --seed 42 --report
python scripts/build_training_mix.py --prepared artifacts/run/prepared \
  --tokenizer-dir artifacts/run/tokenizer --output artifacts/run/final \
  --train-tokens 100000000 --validation-tokens 1000000 --seq-len 1024
python scripts/audit_training_data.py --bundle artifacts/run/final \
  --prepared artifacts/run/prepared --source-config artifacts/run/sources.json \
  --out artifacts/run/final/audit.json
```

Preparation validates source export hashes/revisions and benchmark completeness.
Present benchmark fields must have the expected type and each suite must produce
usable signatures. Every document is checked against 13-word n-grams and
normalized benchmark substrings of at least 32 characters. Substring search uses
Aho-Corasick when installed. Exact deduplication normalizes case and whitespace.
Near-deduplication computes 64-bit SimHash from unique normalized 5-word shingles,
with a maximum Hamming distance of 3 (documents with fewer than 20 words skip
this check). These conservative checks do not catch all semantic/paraphrased or
structural duplicates; a zero detected-overlap count is scoped to these methods.
Hash splitting prevents identical documents across training and validation.

The 32k byte-level tokenizer learns only from the cleaned training split, on a
seeded sample bounded to 100MB. It preserves whitespace/Unicode and reserves IDs
MASK=0, EOS=1, PAD=2, UNK=3, BOS=4. A small requested vocabulary fails if the
corpus cannot support it. Saved truncation/padding and literal control-token
strings are rejected at packing. The tokenizer manifest records the input hash,
prepared manifest hash, library version, sample coverage and tokenizer hash.

`build_training_mix.py` enforces exact **70% web, 30% math by tokens** for each
split — v1's `{'code': 10, 'web': 7, 'math': 3}` renormalised over the buckets that
survive, since the training-v1 corpus holds no code (§ *No code bucket* above;
`docs/LEARNING_COMPARISON_V2.md` §8.1). It builds unique token pools with EOS
between documents and interleaves full sequences in seeded **10-sequence cycles
(7 web, 3 math)**, the cycle size being the sum of the weights rather than a
literal 20. The v1 weights are still buildable and auditable by name
(`V1_WEIGHTS = {'code': 10, 'web': 7, 'math': 3}`), so the v1 bundle's frozen record
can be rebuilt and re-audited; they are not the default. A prepared record whose
bucket carries no weight in the mixture in use is refused by name, so a three-bucket
corpus is never silently mixed under the two-bucket weights. There is no
oversampling/repetition to satisfy quotas: insufficient unique tokens fail the
build. Budgets round down to whole cycles, which at the CLI defaults (100M train)
refuses on this corpus, naming web short **22,749,300** tokens
(69,995,520 required against 47,246,220 available) rather than repeating. Quota
boundaries may cut a document; partially used documents and unused candidate tokens
are explicitly counted.
Each sequence contains tokens from one bucket; EOS-marked documents may share it.

The final bundle stores little-endian uint16 `.bin` shards, a standalone tokenizer,
source/tokenizer manifests, and sequence/document provenance indices. Load a shard
with `np.memmap(path, dtype='<u2', mode='r').reshape(-1, 1024)`, then cast selected
batches to the training framework's integer dtype. Attention masks are all ones.
Diffusion masking/corruption is generated dynamically in the training loop; the
stored IDs remain original targets and contain no MASK/PAD/UNK/BOS tokens.

The audit checks fingerprints, lineage and shard hashes, vocabulary/control IDs,
exact quotas against the mixture the bundle declares — which must be one of the two
recorded mixtures, v2's 7:3 web:math or v1's 50/35/15 — and sequence offsets. With prepared data supplied, it independently
rescans the full candidate corpus for wrong split assignments, detected benchmark
overlaps, and exact/near duplicates. The audit result is a separate hashed report.
Source-export metadata and the complete source configuration remain in the run
folder alongside the bundle. Generated source text and tokens are ignored by Git;
commit the tools/configuration, not the corpus or credentials.
