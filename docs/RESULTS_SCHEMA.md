# Results-record contract

Protocol version: `results-row/v1`

A recorded result is only evidence if a person can load it and tie every
number to the prompt and configuration that produced it. Two defects in the
recorded files broke both halves of that, and this document fixes the contract
going forward. It does not repair the files: **recorded numbers are preserved
exactly as recorded, never rewritten to fit a new schema.** A row that cannot
be audited stays on the record as unauditable, and the caveat in §4 names it.

## 1. The rule

A results document is YAML that parses. A generation row — a row that carries
a `speed` block — carries `prompt`, the exact text the model decoded, and
`prompt_sha256`, the SHA-256 of that text's UTF-8 bytes, following the hashing
discipline of [EVALUATION_PROTOCOL.md](EVALUATION_PROTOCOL.md). A run refuses to
write a row without them.

Three consequences, all deliberate:

- **A failed row is not a generation row.** A row that carries only `error`
  generated nothing and needs no prompt. It is reported as an error row and
  counted separately, never as an unauditable result.
- **The hash is checked against the text, not trusted.** A row whose
  `prompt_sha256` disagrees with its `prompt` is refused, so a hand-edited row
  cannot pass as an audited one.
- **Refusal happens before the write.** `bench/run.py` validates the whole
  document in `_save()` before the atomic replace, so a run that would persist
  an unauditable row stops instead and leaves no partial file behind.

`bench/results.py` holds the loader and the checks:

```python
load_results(path)          # parse, or raise ResultsError with file:line:column
generation_rows(doc)        # [(where, row)] for every row that generated tokens
check_generation_row(row, where)   # refuses a row missing prompt/prompt_sha256
check_generation_rows(doc)         # every generation row in a document
check_file(path)            # a report: parses, rows, auditable, unauditable
```

## 2. Parse or name the line

A parser failure on a thousand-line file is not a diagnosis. `load_results()`
raises `ResultsError` naming the file, the line, the column, the construct
that opened the offending scalar, and the line's own text:

```
results_t4.yaml:133:3: while scanning a simple key: a plain scalar that
continues on an indented line after a one-line `- key: value` list item is not
valid YAML and the scanner looks for a key that never comes; the item opened as
'as plain int4 AR), llada-8b-default, llada-8b-fastdllm (Tier 3 8B, run last /
OOM' (opened at results_t4.yaml:132:3); line reads 'risk / dLLM friction), and
L1 pilot.'
```

The construct is what a person actually needs. In `results_t4.yaml` the note
`- Not run: qwen3.5-0.8b-eagle3 (…)` opens a one-line mapping, its value
continues on the next two indented lines, and the scanner then demands a key
at column 3 of line 133 that is not there. Quoting the value or folding it
onto one line makes the file parse; the recorded numbers are untouched either
way.

`python -m bench.results check results_t4*.yaml` prints one summary line per
file and exits **0** when every generation row is auditable, **1** when any row
cannot be, **2** when a path cannot be read, so the caveat below is
reproducible rather than asserted.

## 3. What the row carries

```yaml
results:
- id: smoldlm-144m
  backend: custom
  repo: HoangHa/smoldlm-144m
  seed: 0
  git_sha: <40 hex>
  prompt: "<the exact decoded text, verbatim>"
  prompt_sha256: "<64 hex over the UTF-8 bytes of prompt>"
  speed:
    median_tps: ...
    tokens_emitted: ...
    passes: ...
    sample_token_ids: [...]
```

`prompt` travels with the row rather than with the config because
`fit_prompt()` builds it at run time by cycling the speed prompts to exactly
`prompt_len` tokens; the config names neither the text nor the tokenizer that
produced it. Rows written under the decode-policy audit
([DECODE_POLICY.md](DECODE_POLICY.md)) additionally carry
`prompt_set_id` and `prompt_set_sha256`.

## 4. Caveat: which recorded rows cannot be audited

Recorded 2026-12-04 on `master` at `84081bc`, as `bench.results check_file()`
reports them. `n` counts generation rows.

| file | parses | n | auditable | why not |
| --- | --- | ---: | ---: | --- |
| `results_t4.yaml` | no | 0 | 0 | parse fails at 133:3 — a one-line `- key: value` list item whose plain scalar continues on an indented line. Its rows are unreadable by any YAML tool, so no number in it can be checked mechanically; what they say was verified by reading the text, and the sample behind the smoldlm-144m soup is a 206-character prefix of a row reporting 1,024 emitted tokens |
| `results_t4_smoldlm.yaml` | yes | 1 | 0 | no `prompt`, no `prompt_sha256`; the row stores `sample_token_ids` so a token-level comparison is possible, but the prompt that produced them is recoverable only by re-running `fit_prompt()` |
| `results_t4_corrected.yaml` | yes | 2 | 0 | no `prompt`, no `prompt_sha256`; both its rows (smoldlm-144m and smoldlm-144m-cached) do carry `config`, `git_sha`, 1,024 `sample_token_ids` and full pass/fill accounting, so the configuration leg is intact and only the prompt leg is missing |
| `results_t4_tier1.yaml` | yes | 3 | 0 | no `prompt`, no `prompt_sha256`; same gap, plus a `humaneval` block (`n`, `passed`, `pass@1`) whose protocol mode is not recorded in the row either |
| `results_track_a.yaml` | yes | 2 | 0 | no `prompt`, no `prompt_sha256`; the two Track A probe rows carry `probe`, `config`, `device` and `dtype` with `repo` null and no prompt, so the probe's inputs are named by the probe spec rather than by the row |
| `results_smoke.yaml` | yes | 0 | 0 | no generation rows: one error row from a stub run. Nothing to audit |

What this means for anyone reading those files: the TPS numbers were produced
by the harness as described, but **none of them can be re-derived from the
artifact alone.** They are reproducible as measurements by re-running the
roster at the recorded config and git sha, not as arithmetic on a row. The
smoldlm-144m quality sample in particular is a decoder artifact under a frozen
greedy policy, not a numerics artifact — see DECODE_POLICY.md §1.

## 5. Why this is forward-only

Rewriting the recorded files would be the wrong fix twice over. It would make
the record of what happened disagree with what happened, and it would put a
prompt into a row that the run at that git sha never hashed — a value nobody
can verify. A new run under `results-row/v1` costs one prompt per row and
makes every future number auditable; the old rows keep their defect on the
record, named, so the next person knows which numbers to trust as measurements
and which to re-run before quoting.
