# Decode policy: is our sampler a sane generator?

This document freezes the decode policies the benchmark harness may run under
and the audit that measures what a policy does to the text. It exists because
the measured quality path had no such artifact: `results_t4.yaml` records a
smoldlm-144m continuation that is bracket soup after a handful of tokens, the
loop that produced it draws with `probs.max(dim=-1)`, and the model's own card
says greedy decoding is the one setting not to use. Before any quality number
can be believed, the decoder has to be shown to be a generator rather than a
broken instrument.

Protocol version: `decode-policy-v1`
Audit schema: `decode-audit/v1`
Prompt set: `decode-audit-v1`
Metric set: frozen in `bench/degeneration.py`, pre-registered in §4

## 1. The three claims, checked

Verified in this repository's code and recorded results on 2026-12-04, from
`master` at `84081bc`.

**Claim 1: the recorded smoldlm-144m row is bracket soup after about six
tokens.** True, with a sharper number. `results_t4.yaml:113-114` holds the
continuation `"\n    def _sift_down(self, i):\n        if =(([[]]]]\n]]]]]]\n…"`.
Tokenized with the checkpoint's own tokenizer, the first sixteen tokens are
plausible code — a function signature and an `if` whose condition never
arrives — and the seventeenth is `=`: from there the text is a bracket run to
the end of what was recorded. Recomputing the audit's metrics on that recorded
text (DERIVED from the recorded MEASURED text, 99 tokens of it):

| quantity (recorded text, 99 tokens) | value |
| --- | ---: |
| `soup_char_frac` | 0.767 |
| `rep4` | 0.594 |
| `distinct_1` | 0.242 |
| `soup_char_frac` from `if =((` to end | 0.934 |
| `rep4` from `if =((` to end | 0.704 |

Two provenance defects surfaced while checking this claim, and neither is
fixed here because a recorded result is not rewritten: `results_t4.yaml` is
not loadable by a YAML parser (`- Not run: …` followed by an indented
continuation breaks the plain scalar; PyYAML raises a `ScannerError` at line
132), and no `results_t4*.yaml` row records the prompt text or a prompt hash,
so the exact prompt behind the soup cannot be recovered from the artifact —
only reproduced by re-running `fit_prompt` with the same tokenizer and speed
prompts. The sample is also a 206-character prefix of the 1,024 emitted
tokens, not the whole generation.

**Claim 2: `CustomBackend.generate` draws with `probs.max(dim=-1)`, greedy at
temperature 0.** True. `bench/backends.py:428` is the temperature-zero branch,
`bench/backends.py:289` defaults `temperature` to 0.0, and both smoldlm rows in
`bench/config.yaml:90,103` freeze `temperature: 0.0` with `commit: confidence`.
The sampler knobs the quality fix-plan asked for (temperature, gumbel noise in
fp64, the `topk` commit schedule, pass accounting) already exist in the loop;
what never existed is a *setting* other than greedy, or a measurement of what
another setting does.

**Claim 3: the smoldlm-144m card requires temperature at or above 0.5 because
greedy causes mode collapse.** True, verbatim from the model card
(huggingface.co/HoangHa/smoldlm-144m, README as fetched 2026-12-04, PAPER):
*"Use `temperature >= 0.5` — greedy decoding causes mode collapse in diffusion
LMs (known artifact)."* The card also states the checkpoint's own default:
`steps=10`, `temperature=0.7`, and it is an early checkpoint (~26B of a 100B
token budget), not instruction tuned.

Two things checked while verifying claim 3 that change how the fix should be
read, and the second one is the sentence to carry forward.

First, the stock `_add_gumbel_noise` in `modeling_smoldlm.py` (revision
`64f1177`) is a correct temperature sampler, not a lookalike: it computes
`argmax(exp(logits) / (-log U)**τ)`, which is the min-Gumbel form of
`argmax(logits/τ - log(-log U))`, i.e. categorical sampling from
`softmax(logits/τ)`. The repo's `CustomBackend._gumbel` mirrors it exactly, so
adding temperature exercises the author's sampler rather than a new one. The
loop also already scores in fp32 (`backends.py:419`), which the fix-plan's
defect table assumed might not be the case when it was written.

**So the recorded soup is a policy artifact, not a numerics artifact.** There
is no sampler bug to find: the arithmetic is right, the fp32 guard is in place,
and the τ>0 path exists in the same file, unexercised. The defect is that every
recorded row is frozen at `temperature: 0.0` with the confidence commit rule —
the one configuration the model's own card says collapses — and nobody
measured a second setting. Anyone reading the soup who goes hunting for a
numerics fault is looking in the wrong place. Whether the card's settings
actually produce text at our scale is the one thing this document does **not**
claim: it is what §5's audit measures, and it is UNMEASURED until that session
runs.

## 2. The frozen policies

`bench/decode_policy.py` is the registry. A policy is an id, the exact
settings, and a SHA-256 over the canonical JSON of those settings
(`json.dumps(settings, sort_keys=True, separators=(",", ":"))`), following the
hashing discipline of [EVALUATION_PROTOCOL.md](EVALUATION_PROTOCOL.md). The
settings vocabulary is the one `bench/token_baseline.py` already records for
the G1 sampler regression, so an audit row and a G1 capture are directly
comparable.

| name | id | settings | sha256 |
| --- | --- | --- | --- |
| `greedy-baseline-v0` | `decode-policy-v1:greedy-baseline-v0` | block 32, steps 8, confidence 0.9, temperature 0.0, commit `confidence`, no cache, fp16 | `d64fa617bb77` |
| `card-tau0.7-topk-v1` | `decode-policy-v1:card-tau0.7-topk-v1` | block 32, steps 8, confidence 0.9 (unused by `topk`), temperature 0.7, commit `topk`, no cache, fp16 | `25517b56fe14` |
| `card-tau0.7-confidence-v1` | `decode-policy-v1:card-tau0.7-confidence-v1` | as above with commit `confidence` — the diagnostic arm for defect D3 | `18b93ae9afe1` |
| `ar-greedy-v0` | `decode-policy-v1:ar-greedy-v0` | `do_sample: false`, forced length, special tokens — the speed-generation policy the AR rows already use | `267bacfb5510` |

Full 64-hex hashes are pinned as literals in
`tests/test_decode_policy.py::PINNED`, so editing a setting fails the suite
rather than silently changing what an audit row means. A deliberate change
bumps the policy name and version and updates the pin in the same commit.

`greedy-baseline-v0` is exactly the settings `results_t4.yaml` was produced
under, which is what makes it the baseline arm rather than a new claim.

The third arm is not decorative. Under `commit: confidence` the threshold is a
max-probability cut calibrated on greedy peaks; with temperature the sampled
token's own probability falls, so passes fill fewer slots and the last pass
dumps the remainder in parallel. The quality fix-plan calls this defect D3 and
predicts fills per pass collapsing toward one fallback commit per pass. Running
both commit schedules at the same temperature separates "different sampler"
from "different number of denoising passes".

### Where config rows declare a policy

`bench/config.yaml` rows declare `decode_policy: <name>`:

- `smoldlm-144m` → `greedy-baseline-v0`
- `smollm2-135m` → `ar-greedy-v0`

`decode_policy.check_row()` resolves a row's policy and refuses a row whose
sampler knobs disagree with the frozen settings, so the config cannot drift
into an undeclared policy. Rows that carry no policy (`smoldlm-144m-cached`,
`qwen3.5-0.8b-int4`, `llada-8b-default`) are not audited: the cached path is a
different, documented approximation, and the dLLM/quantised paths have no
frozen policy yet.

Refusals, all before any model is built:

- an unknown policy id (`resolve()`), naming the declared ones;
- a policy whose backend family does not match the row (`resolve(…, backend)`);
- a model row with no runnable policy for the requested list;
- a config row that contradicts its declared policy (`check_row()`);
- a live backend whose sampler settings differ from the policy
  (`probe_settings_from_backend()` — `load_smoldlm` now records `backend.dtype`
  so the dtype is checkable, not assumed).

## 3. The prompt set

`bench/prompts/decode-audit-v1.json`, sha256
`9f05b601ff69cc8c83c1fb565e60dfab8ab422f40ef20a0cf9b38209148a16fb`, frozen
2026-12-04 before any audit output was inspected. Twelve prompts: eight own
Python prefixes that end mid-construct, four English prose openings. They are
this project's own text — no HumanEval or MBPP problem is used, and the
sealed suites stay sealed. The audit records each prompt verbatim with its own
sha256, every raw continuation, and every generated token id, so a metric can
always be recomputed from the row.

The prompt set is not the feasibility suite's cases and must not be tuned
against them: [FEASIBILITY_SUITE.md](FEASIBILITY_SUITE.md) is the behavioural
leg, this audit is the decoder leg, and neither borrows the other's cases.

## 4. Metrics and pre-registered bars

Definitions live in `bench/degeneration.py`; they were fixed before the run.
All are pure functions of the continuation, so they are tested on constructed
strings with known answers.

| metric | definition |
| --- | --- |
| `distinct_1`, `distinct_2` | unique unigrams (adjacent pairs) / total |
| `rep4` | 1 − unique 4-grams / 4-grams over token ids |
| `max_token_run`, `max_char_run` | longest run of one repeated token id / character |
| `soup_char_frac` | share of characters in `( ) [ ] { } = ;`; whitespace is in the denominator |
| `delimiter` | naive bracket scan of prompt+continuation: closer without opener, mismatched closer, unclosed opener. Strings and comments are not stripped |
| `parse_ok` | `ast.parse(prompt + continuation)` succeeds; code prompts only, prose records `null` and never counts as a pass |

Bars, taken from the quality fix-plan's anchors rather than from any result
this audit produced: a code cell is **degenerate** when `rep4 ≥ 0.90` or
`soup_char_frac ≥ 0.30`, **coherent** when `rep4 ≤ 0.10` and
`soup_char_frac ≤ 0.15`, and **between** otherwise. The bars are printed into
every results row (`metric_bars`) so a reader never has to look them up.

The decision rule fixed in advance:

| observation | conclusion |
| --- | --- |
| greedy arm degenerate, card-compliant arm coherent | World B: our decoder was the measurement, not the model. The decode policy is the lever |
| both arms degenerate | World A is plausible and the sampler is not the lever; report and do not tune prompts |
| greedy arm not degenerate | claim 1 does not reproduce in this harness; stop and investigate before anything else |

## 5. The audit run, and its cost

One Colab session runs every model and policy pair:

```bash
colab run --gpu T4 --keep -s faaf-decode-audit bench/colab_decode_audit.py \
  --ref <40-character commit of kridaydave/fast-af> \
  --models smoldlm-144m,smollm2-135m \
  --policies greedy-baseline-v0,card-tau0.7-topk-v1,card-tau0.7-confidence-v1,ar-greedy-v0 \
  --max-new-tokens 256 --out /tmp/results_decode_audit.yaml --no-print
colab download -s faaf-decode-audit /tmp/results_decode_audit.yaml .
colab stop -s faaf-decode-audit
```

The wrapper fetches that exact commit, so the code that runs is the committed
code, and it records `repo_ref`, `git_sha`, the audit source hash, package
versions, the device and the sampler settings read back off the live backend.
`--policies` may name both families in one command: a policy for the other
backend is skipped on the record (`skipped:` in the results) instead of
failing the batch.

Config behind every number in that row: `max_new_tokens 256` (8 blocks at block
32), 12 prompts, seed 0 per case (greedy arms ignore it), fp16 on a T4, no KV
cache. Tokens per second are a by-product at this prompt length and are
labelled as such in the row; they are not the 1k-in/1k-out speed contract of
`results_t4.yaml` and are not comparable to it.

### Status

**UNMEASURED as of 2026-12-04.** The instrument is written, tested on CPU and
committed; the Colab run above did not happen because a GPU allocation was
refused twice while another thread in this crew held the single active GPU
assignment (`colab sessions` showed `d1q`). No audit row exists yet, and no
degeneracy comparison between policies is claimed here. The CPU smoke was a
wiring check, not evidence: one prompt, 32 tokens, fp16 on CPU — it proves the
harness records what it says it records, and it says nothing about T4 numerics
or about quality.

## 6. What the audit can and cannot show

It can show, for these twelve prompts at 256 tokens under a frozen policy:
whether the text is degenerate by the metric set above, whether it parses as
Python, how many tokens per forward pass the loop actually buys, and how many
fallback commits the confidence threshold forced.

It cannot show:

- **No quality claim.** Degenerate is not the same as wrong, and coherent is
  not the same as correct. Twelve own prompts on a 144M base checkpoint are a
  screen, never a benchmark number.
- **No HumanEval or MBPP.** Those stay sealed; nothing here is comparable to
  them, and a pass rate here must never be converted into one.
- **No model revision.** `load_smoldlm` takes no revision argument, so the
  audit records the hash of the downloaded `modeling_smoldlm.py` and the
  repository name but cannot pin the weights to a commit. Pinning is a
  prerequisite for the G1 sampler regression, not for this audit.
- **No objective claim.** A sampler fix does not change what the model was
  trained to do. Training at the decode policy (blockwise SFT) is a separate,
  unfunded experiment.
- **No CUDA-versus-CPU claim.** A CPU row is MEASURED on CPU and says nothing
  about T4 numerics, throughput or quality.

## 7. One pairing note for the next step

`scripts/feasibility.py:241-245` freezes `do_sample: false`, `temperature: 0.0`
and `commit: greedy` for every feasibility case, and refuses any file that
says otherwise. That is the behavioural leg this audit is meant to pair with,
and it is currently pinned to the baseline policy. If this audit finds the
card-compliant policy is the sane generator, pairing them is a
`feasibility-v2` decision — a new cases version with its own protocol hash —
not an edit to `feasibility-v1`. That call belongs to the person, and this
document only records the dependency.
