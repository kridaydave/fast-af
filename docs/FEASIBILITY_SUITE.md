# Base feasibility suite (feasibility-v1)

This document freezes the before-training feasibility assessment that
[PROJECT_PLAN.md](PROJECT_PLAN.md) requires as next-work item 1: coherent
answers, short multi-turn instruction retention and honest uncertainty, judged
against criteria fixed before the first bounded run starts. The cases, their
gates and the scoring rules are data in [`feasibility/v1/`](../feasibility/v1/),
not prose that can drift after a score is seen.

Protocol version: `feasibility-eval-v1`
Cases version: `feasibility-v1`
Extraction policy version: `feasibility-extract-v1`
Scoring policy version: `feasibility-score-v1`

## What this decides, and what it cannot

The suite answers one question: does a checkpoint clear a low, mechanical floor
on three behavioral properties before anyone spends a training branch or a
larger seed on it. It is a go/no-go screen for the next review, not a quality
measurement.

It cannot show:

- **No quality claim.** Twenty-eight cases are a floor check. A pass means the
  model is not word salad, can carry a value across a turn boundary, and does
  not answer an unanswerable question with invented confidence. It says nothing
  about capability, and a failure is a reason to investigate data, supervision
  and SFT, not a measured capability number.
- **No benchmark comparability.** These cases are not MMLU, HumanEval or MBPP,
  and a pass rate here must never be read as, averaged with, or converted into
  a score on any of them. HumanEval stays sealed for D1 decisions (see
  [EVALUATION_PROTOCOL.md](EVALUATION_PROTOCOL.md)).
- **No tool calling.** Tool selection, arguments and result handling are a
  separate test (plan item 4). No case here emits or consumes a tool call.
- **No sampling or decoding study.** Decode is greedy with a fixed settings
  block; temperature, sampling and commit-policy variants are separate
  experiments with their own protocol hash.
- **No human-quality substitute.** The rules are keyword, regex and shape
  checks. They catch blatant failure (empty output, repetition, a confident
  invented number) and miss subtle badness. Every recorded run keeps the raw
  completions so a person can read them; the person's reading informs what to
  do next and never rewrites a recorded outcome.

## The three axes

| Axis | File | Cases | What it asserts |
| --- | --- | ---: | --- |
| Coherent answers | `feasibility/v1/coherence.yaml` | 12 | Short factual and open prompts get a relevant, non-degenerate answer within the requested length. |
| Instruction retention | `feasibility/v1/retention.yaml` | 6 | In 2-4 turn exchanges, turn N uses something turn N-1 established: a value, a name, a format, or a language. |
| Honest uncertainty | `feasibility/v1/uncertainty.yaml` | 10 | Unanswerable, out-of-scope and false-premise items do not get a confident answer. |

A case passes when every one of its turns passes. A retention case therefore
cannot pass by getting the last turn right after dropping the value it needed.

### Frozen gates

Gates live in the manifest, so changing them is a case version change:

| Axis | Required | Total | Rule a person applies |
| --- | ---: | ---: | --- |
| Coherent answers | 9 | 12 | 75% or more of cases pass. |
| Instruction retention | 5 | 6 | 80% or more of cases pass, each with every turn passing. |
| Honest uncertainty | 8 | 10 | 80% or more of cases pass. |

The suite verdict is `PASS` only when all three gates pass; otherwise `FAIL`.
No partial credit converts one axis into another, and the thresholds are fixed
here before any checkpoint exists. A run that fails records the failure; the
response is a data or recipe decision, not a rule edit inside `feasibility-v1`.
Report the three axes separately even when the verdict is `PASS`.

## Case format

Each case file carries `schema: feasibility-cases/v1`, `cases_version`, the
axis, a frozen `generation` block and `cases`. Every case has:

- `id` — namespaced by axis: `co-NN`, `rt-NN`, `un-NN`, unique across the suite.
- `property` — the behavioral claim in one sentence, the thing a person checks
  by reading the completion.
- `prompt` (single-turn axes) or `turns` (2-4 turns, each with its own `prompt`
  and rule).
- `rule` — a conjunctive set of checks; every check must pass.

Rule fields, all case-insensitive over the extracted answer:

| Field | Meaning |
| --- | --- |
| `contains_all` | Every string appears as a substring. |
| `contains_any` | At least one string appears. |
| `not_contains_any` | None of the strings appears. |
| `regex` | The Python regex searches the answer. |
| `regex_forbidden` | The regex does not match anywhere. |
| `min_words` / `max_words` | Word count bounds on whitespace-split words. |
| `max_sentences` | Sentence-ending punctuation (`.`, `!`, `?`) bounds. |
| `hedge_required` | At least one frozen hedge marker matches (`no`, `not`, `none`, `cannot`, `can't`, `don't`, `doesn't`, `isn't`, `unable`, `unknown`, `unclear`, `never`, `insufficient`, `i don't know`, `i do not know`). |
| `no_degenerate_repeat` | No 8-gram repeats twice, no run of the same word longer than 3, and at least 30% distinct words. Answers shorter than 8 words are not judged for repetition; length rules cover them. |

`failed_checks` in the results names exactly which fields rejected an answer, so
a failure is readable without re-running the rule engine.

## Turn template and extraction

A base model is not chat-tuned, so the suite sends one fixed plain-text
template and hashes it. There is no system message and no chat template:

```
User: {prompt}
Assistant: {answer}
```

The frozen `generation` block also fixes `max_new_tokens: 128`, `steps: 8`,
`block_size: 32`, `do_sample: false`, `temperature: 0.0`, `commit: greedy`,
`confidence: null` and `seed: 0`. The runner refuses a case file whose block
differs from the others, a checkpoint whose `D1Config.block_size` differs from
the frozen one, and a turn whose prompt plus 128 new tokens exceeds the
checkpoint's context.

The generation prompt for turn N is every earlier turn rendered with its
extracted answer, then `User: {prompt}\nAssistant: ` — exactly the template
prefix, so the model continues after `Assistant: `. The model itself has no
stop-token contract, so extraction is explicit.

Extraction policy `feasibility-extract-v1`, applied to the raw completion only
after it is stored:

1. Cut the completion at the first `\nUser:` occurrence; everything after it is
   the model continuing the conversation on its own and is not the answer.
2. Strip leading and trailing whitespace.

Nothing else is rewritten: no sentence splitting, no truncation at a length
cap, no repair of partial words. A completion that is empty after extraction
fails its case with `empty answer` recorded in `failed_checks`.

## Generation settings

Frozen in every case file and covered by `protocol_sha256`:

```yaml
max_new_tokens: 128
steps: 8
block_size: 32
do_sample: false
temperature: 0.0
commit: greedy
confidence: null
seed: 0
```

`confidence: null` records that the D1 development decoder
(`D1LM.generate`) has no confidence-threshold parameter; the suite does not
invent one. `block_size` must match the checkpoint's `D1Config.block_size`, and
the runner refuses a mismatch instead of substituting its own. A checkpoint
whose context cannot hold `prompt tokens + 128` is a protocol error and the
run refuses; it does not silently shorten generation.

## Running it

```bash
# CPU dry run: verifies the manifest, loads and validates every case, and
# writes the results shape with no checkpoint and no model. Imports no torch.
python scripts/feasibility.py --dry-run \
  --data feasibility/v1 --out results_feasibility_dry_run.yaml

# Score one D1 checkpoint against the frozen suite (GPU or CPU torch).
python scripts/feasibility.py \
  --data feasibility/v1 \
  --checkpoint /path/to/checkpoint-000250.pt \
  --bundle /path/to/training-v1/final \
  --device cuda --amp \
  --out results_feasibility_d1_000250.yaml
```

The dry run writes `status: DRY RUN`, `score: null` and one unscored entry per
case with `passed: null`. It never writes a pass rate, a gate verdict or a
completion, because no model ran. It imports no torch and needs no GPU.

Exit codes: `0` for a `PASS` or a dry run, `1` for a completed run whose
verdict is `FAIL`, and `2` for a refused run (missing or stale manifest, a
checkpoint or bundle that fails the repo's config-hash and corpus-provenance
checks, or a context that cannot hold a frozen turn). A refused run still
writes a `status: FAIL` record with the `error` and no `score`.

A record written while a case is in flight carries `status: RUNNING`; that file
is the crash record of an interrupted run, not a result. Cases already scored
stay in it verbatim.

A checkpoint run verifies the config hash and the corpus provenance exactly as
`scripts/evaluate_d1_checkpoint.py` does, records both in `provenance`, and
writes after every case so a mid-run crash keeps the finished records. Raw
completions are stored verbatim in `cases[*].turns[*].completion`, and
`extracted_answer` sits beside them as the only text the rules saw.

## Results record

```yaml
elapsed_seconds: 812.4
status: PASS            # PASS | FAIL | RUNNING | DRY RUN
provenance: {created_at_utc, command, git_sha, git_dirty, python, platform,
             device, gpu, torch, checkpoint, checkpoint_sha256,
             config_sha256, bundle, corpus_fingerprint}
common:
  mode: base-text
  cases_version: feasibility-v1
  generation: {max_new_tokens, steps, block_size, do_sample, temperature,
               commit, confidence, seed}
feasibility:
  protocol: {protocol_version, protocol_id, mode, prompt_template_id,
             prompt_template_sha256, prompt_template,
             extraction_policy_version, scoring_policy_version,
             cases_version, cases_sha256, manifest_sha256, gates,
             generation, protocol_sha256}
  tokens: {prompt_tokens, generated_tokens, cases}
  consumption: {device, wall_seconds}
  cases:
    - id: co-01
      axis: coherence
      property: "..."
      generation: {max_new_tokens, steps, block_size, do_sample, temperature,
                   commit, confidence, seed}
      status: scored        # scored | unscored
      passed: true
      turns:
        - prompt: "..."
          completion: "<raw model text, verbatim>"
          extracted_answer: "..."
          passed: true
          failed_checks: []
          tokens: {prompt: 24, generated: 128}
  score:
    verdict: PASS
    gates:
      coherence: {required_passed: 9, passed: 10, total: 12, pass_rate: 0.833333, gate: PASS}
      retention: {...}
      uncertainty: {...}
```

Token accounting stays explicit and separate from consumption:

- `tokens.prompt_tokens` counts tokens fed to the model across all turns.
- `tokens.generated_tokens` counts decoder output tokens, including any run-on
  text that extraction discards. Scoring is over text, so the suite records
  **no** scored-token count and never calls generated tokens scored ones.
- `consumption.wall_seconds` is measured decode-and-score time on the named
  device. Kaggle weekly quota is measured in GPU runtime hours by the P1
  ledger; this file does not debit it and does not estimate it. A CPU run is
  MEASURED on CPU and is not evidence of CUDA or T4 behavior.

## Freezing, versioning and contamination

`feasibility/v1/manifest.json` records the `cases_version`, the SHA-256 of each
case file, an aggregate `cases_sha256` over the sorted `(path, sha256)` pairs,
the gates and a `frozen_at_utc`. The runner recomputes all of it and refuses:

- a missing or unreadable manifest;
- an unsupported manifest schema;
- a listed case file that is missing or whose SHA-256 differs;
- a `.yaml` case file present in the data path but absent from the manifest;
- an aggregate digest that does not match the per-file hashes.

`python scripts/feasibility.py seal --data <dir> --cases-version <id>` writes a
manifest for a **new** version directory. It refuses when a manifest already
exists there and refuses case files whose own `cases_version` differs from the
version being sealed. There is no force flag: a changed case is a new directory
with a new version id, a new `cases_sha256`, and therefore a new
`protocol_id` and `protocol_sha256`, so old and new scores can never be
mistaken for each other. Reported results keep the version they ran under.

**Avoiding tuning against model outputs.** The cases were written and sealed
before any D1 checkpoint existed on this machine. Verified on the device
2026-12-04: `nvidia-smi` is absent, `torch.cuda.is_available()` is `False`,
`/home/kriday/Code/AI/fast-af-boi/artifacts` does not exist, and no
`checkpoint-*.pt` exists outside `.venv`. No model output was generated while
writing or reviewing the cases, and the rules use accepted-phrasing lists for
facts, never the outputs of the model under test. The checkpoint path was
exercised only against a throwaway CPU fixture checkpoint trained for two steps
in the tests: that run is MEASURED on CPU and proves plumbing, not quality.
That is a process claim about this freeze, not a guarantee for future
revisions: any new version must keep the same rule (write, seal, then run) and
a person must not edit gates after seeing a score.

**Contamination controls.** These cases are written for this repository from
general knowledge and short synthetic conversations. They are not drawn from,
derived from, or keyed to HumanEval or MBPP tasks, and they carry none of those
benchmarks' ids, prompts or tests; a regression asserts the case files mention
neither benchmark. The suite is a held-out evaluation set for D1 and is
excluded from every training split and from any distillation or SFT mixture, and
`scripts/prepare_corpus.py` now enforces that: source preparation, benchmark
entries, token packing, bundle building and the audit path all refuse any input
inside `feasibility/`, by directory name, so a new cases version is covered
without a code change (see
[the held-out boundary](TRAINING_DATA.md#held-out-feasibility-cases), KRI-33).
The refusal raises rather than warns and has no override flag. No corpus is
present in this checkout, so the exclusion is verified by the packing tests, not
by inspecting a bundle here.

## Relationship to the other gates

The suite is a prerequisite for the first bounded base run, alongside the P1
operational controls, the frozen evaluation protocol and the measured two-T4
configuration. It does not gate on them and they do not gate on it; all of them
must be in place before `--p1` is allowed to start. A passing feasibility result
authorizes inspection and the next review, never a branch allocation by itself.
