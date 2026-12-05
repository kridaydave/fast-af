#!/usr/bin/env python3
"""Run the decode-policy degeneration audit as one task on the Kaggle kit.

**What this proves.** That the decode loop in `bench/backends.py`, at the source
tree whose hash this run records, turns a frozen code-and-prose prompt set into
tokens under each of the sampling policies frozen in `bench/decode_policy.py`, and
what a hash-pinned degeneracy screen scores those continuations at on the card that
ran. It is the same instrument `#10` measures on Colab: this task adds no sampling
setting, no prompt and no metric of its own, and carries the run in the kit's
provenance and evidence shape so its rows sit beside `throughput-*.json` rather
than in a private format.

**What it does not prove.** Nothing about training quality, nothing about the
1k-in/1k-out speed contract of `results_t4.yaml`, and nothing about a prompt this
set does not contain. The numbers are a sample of one device at one generation
length; `evidence_level` says so in the document and `verdict['bounded_by']` lists
the bounds instead of leaving them to a reader.

**What would falsify it** — read as the checks a run either survives or dies on:

1. A policy that does not resolve, or whose declared settings are not the settings
   the live backend reports (`policy_applied` raises): that arm is not a measurement
   of the policy it is labelled with.
2. A prompt set whose recomputed hash differs from the frozen one: the rows would
   belong to prompts nobody can name.
3. A row whose recorded device is not the device it claims. A CPU row reported as a
   T4 row is a fabrication, so the hardware guard refuses the host unless the run is
   asked for as a reference device, and then nothing here clears a T4 claim.
4. A continuation the screen calls degenerate. That is not a task failure. It is the
   finding, and it is why the task exists.

**Where the finding lives.** `runs[<model>][<policy>]['aggregate']` holds one arm's
means; `verdict['by_policy']` is the policy comparison the thesis needs, one row per
policy with both models side by side; `runs[...]['cases'][i]['continuation']` and
`['metrics']` are the evidence text and the per-prompt numbers behind it. The only
bars in the document are `metric_bars`, fixed before any of these runs and quoted
with their source: the screen labels a continuation, it does not judge the code.

**Why the weights arrive as a dataset.** A Kaggle GPU kernel runs with the internet
off, so the two model repositories are mounted read-only and `load_smoldlm` reads a
local snapshot directory instead of the Hub. The snapshot's own hashes go into the
row; the task never fetches anything.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics
import sys
import time

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from bench import audit_decode
from bench.decode_policy import resolve
from bench.degeneration import BARS
from experiments.d1_two_t4 import package as kit_package
from experiments.d1_two_t4.qualify import device_report, hardware

SCHEMA = 'decode-audit-kaggle/v1'
TASK = 'decode-audit'
SOURCE = Path(__file__).resolve().parents[2]
PHASE_CAPS = {'hardware': 60, 'audit': 2400}
JOB_CAP = 2400
ARM_FLOOR_SECONDS = 120
DEFAULT_MODELS = ('smoldlm-144m', 'smollm2-135m')
DEFAULT_POLICIES = ('greedy-baseline-v0', 'card-tau0.7-topk-v1',
                    'card-tau0.7-confidence-v1', 'ar-greedy-v0')
DEFAULT_MAX_NEW_TOKENS = audit_decode.DEFAULT_MAX_NEW_TOKENS
SEED = 0
WEIGHTS_MOUNT = '/kaggle/input/faaf-decode-weights'
EVIDENCE_LEVEL = 'MEASURED_ON_THIS_DEVICE_SAMPLE'
BARS_SOURCE = ('fixed before any audit run in research/hillclimb-quality-ernie.md and '
               'bench/degeneration.py; they label one continuation and judge no policy')

PURPOSE = {
    'proves': ('the decode loop turns the frozen prompt set into tokens under each '
               'frozen policy, and what the degeneracy screen scores those '
               'continuations at on this device'),
    'falsified_by': [
        'a policy whose live settings differ from the ones it is labelled with',
        'a prompt set whose recomputed hash differs from the frozen one',
        'a row whose recorded device differs from the device it claims',
        'a continuation the screen calls degenerate (a finding, not a failure)',
    ],
    'finding_fields': [
        'verdict.by_policy.<policy>.models.<model>',
        'runs.<model>.<policy>.aggregate',
        'runs.<model>.<policy>.cases.<prompt>.metrics',
    ],
    'not_about': ['training quality', 'the 1k-in/1k-out speed contract of results_t4.yaml',
                  'any prompt outside the frozen set'],
}


def weights_paths(weights, models):
    """Resolve each intended model's snapshot directory under the read-only mount."""
    root = Path(weights)
    paths, missing = {}, []
    for model in models:
        path = root / model
        if (path / 'config.json').is_file():
            paths[model] = path
        else:
            missing.append(str(path))
    if missing:
        raise ValueError(
            'weights dataset is incomplete: no config.json under ' + ', '.join(missing)
            + '; the mount holds one directory per roster model id, and nothing here '
              'fetches a model from the Hub')
    return paths


def declared_arms(models, policies):
    """Every arm this run intends to measure, declared before the first one starts.

    An arm that never runs keeps its row and says why: a missing arm is a fact about
    the run, and an inferred number is not.
    """
    return [{'model': model, 'policy': policy, 'status': 'PENDING', 'seconds': None}
            for model in models for policy in policies]


def poolings(cases):
    """Both poolings, named, so no rate has to be guessed from the other.

    The aggregate is `sum(tokens)/sum(seconds)` over the whole timed window and
    includes prefill in the second rate, because the window a caller waits on does;
    the per-case median is beside it. Neither is the 1k-in/1k-out contract.
    """
    tokens = sum(case['tokens_emitted'] for case in cases)
    decode = sum(case['decode_seconds'] for case in cases)
    prefill = sum(case['prefill_seconds'] for case in cases)
    rates = [case['tokens_per_second'] for case in cases]
    window = decode + prefill
    return {
        'tokens_emitted': tokens,
        'decode_seconds_total': round(decode, 6),
        'prefill_seconds_total': round(prefill, 6),
        'tokens_emitted_per_second_aggregate_decode_only':
            round(tokens / decode, 6) if decode else None,
        'tokens_emitted_per_second_aggregate_including_prefill':
            round(tokens / window, 6) if window else None,
        'tokens_emitted_per_second_median_case':
            round(statistics.median(rates), 6) if rates else None,
        'pooling': ('sum(tokens)/sum(seconds) over every case; the second aggregate '
                    'adds prefill to the denominator; the median is over per-case rates'),
        'note': ('a by-product of this audit at this prompt and generation length; '
                 'not the 1k-in/1k-out speed contract of results_t4.yaml'),
    }


def by_policy(runs):
    """One comparison row per policy, each measured model's arm under it."""
    out = {}
    for run in runs:
        name = run['policy']['name']
        entry = out.setdefault(name, {'policy_id': run['policy']['policy_id'],
                                      'policy_sha256': run['policy']['policy_sha256'],
                                      'settings': run['policy']['settings'],
                                      'models': {}})
        code = run['aggregate']['code']
        entry['models'][run['model']] = {
            'rep4': code['rep4'], 'soup_char_frac': code['soup_char_frac'],
            'distinct_1': code['distinct_1'], 'distinct_2': code['distinct_2'],
            'code_verdicts': run['aggregate']['code_verdicts'],
            'code_parse_ok': run['aggregate']['code_parse_ok'],
            'code_delimiter_balanced': run['aggregate']['code_delimiter_balanced'],
            'tokens_per_second_median_case': run['timing']['median_tokens_per_second'],
        }
    return out


def verdict_from(status, device, arms, runs, prompt_set):
    """What was measured, on which device, and what it cannot clear.

    No quality threshold is invented here. `metric_bars` are the bars the quality
    fix-plan fixed before any of these runs, and they label a continuation rather
    than pass a policy; a policy-versus-policy claim needs a paired effect bar that
    does not exist yet, so `comparison_bar` says NOT_SET instead of borrowing a
    number from somewhere it was not measured for.
    """
    measured = [arm for arm in arms if arm['status'] == 'MEASURED']
    not_measured = [arm for arm in arms if arm['status'] != 'MEASURED']
    measured_status = 'MEASURED' if len(measured) == len(arms) else (
        'PARTIAL' if measured else 'NOT_TRIED_BUDGET')
    return {
        'status': 'REFERENCE_ONLY_DEVICE' if not device['t4'] else measured_status,
        'measured_status': measured_status,
        'device': device['names'][0] if device['names'] else None,
        'device_capability': device['capabilities'][0] if device['capabilities'] else None,
        't4': device['t4'],
        'clears_t4_claim': bool(device['t4'] and measured_status == 'MEASURED'),
        'evidence_level': EVIDENCE_LEVEL,
        'arms_declared': len(arms),
        'arms_measured': [f"{arm['model']}/{arm['policy']}" for arm in measured],
        'arms_not_measured': [{'arm': f"{arm['model']}/{arm['policy']}",
                               'status': arm['status'],
                               'reason': arm.get('reason')} for arm in not_measured],
        'prompt_set': {'prompt_set_id': prompt_set['prompt_set_id'],
                       'sha256': prompt_set['sha256'],
                       'n_prompts': len(prompt_set['prompts'])},
        'by_policy': by_policy(runs),
        'metric_bars': BARS,
        'metric_bars_source': BARS_SOURCE,
        'quality_pass': None,
        'quality_pass_reason': ('the screen labels a continuation; it does not decide that a '
                                'policy is a sane generator'),
        'comparison_bar': {'status': 'NOT_SET', 'reason': (
            'no paired effect bar exists for policy-versus-policy on this prompt set; '
            'choosing one is a decision to state before the next measurement, not a '
            'constant to add here')},
        'bounded_by': [
            f"{len(prompt_set['prompts'])} prompts from {prompt_set['prompt_set_id']}",
            'one generation length per arm (256 tokens unless the run says otherwise)',
            'one device, one torch build, named in the row',
            'greedy and card-compliant sampling only; no beam, no temperature sweep',
        ],
        'note': ('a bounded screen, not a quality gate: no number here qualifies a model '
                 'or clears a threshold'),
    }


def provenance():
    """What was embedded and from which tree, checked against the kit's own BUILD.json."""
    record = kit_package.provenance_record(kit_package.embedded_files(None, None))
    build = SOURCE / 'BUILD.json'
    if build.is_file():
        embedded = json.loads(build.read_text())
        record['build_sources_sha256'] = embedded.get('sources_sha256')
        record['build_source_commit'] = embedded.get('source_commit')
        record['matches_build'] = embedded.get('sources_sha256') == record['sources_sha256']
    return record


def write_evidence(out):
    """Zip one run's text artifacts beside the host record, as the other tasks do."""
    out = Path(out)
    evidence = out.parent/'decode-audit-evidence.zip'
    import zipfile
    with zipfile.ZipFile(evidence, 'w', zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(out.rglob('*')):
            if path.is_file() and path.suffix in ('.json', '.log', '.txt'):
                archive.write(path, str(path.relative_to(out)))
        host = out.parent/'host.json'
        if host.is_file():
            archive.write(host, 'host.json')
    return evidence


def run(weights, out, models=DEFAULT_MODELS, policies=DEFAULT_POLICIES,
        max_new_tokens=DEFAULT_MAX_NEW_TOKENS, seed=SEED, reference=False,
        job_cap=JOB_CAP):
    """Measure every declared arm once, or record why it was not measured."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    phases = []
    result = {'schema': SCHEMA, 'task': TASK, 'status': 'RUNNING',
              'purpose': PURPOSE, 'evidence_level': EVIDENCE_LEVEL,
              'weights_root': str(weights), 'job_cap_seconds': job_cap,
              'phase_caps': PHASE_CAPS, 'runs': [], 'arms': [],
              'metric_bars': BARS, 'metric_bars_source': BARS_SOURCE,
              'metric_definitions': audit_decode.metric_definitions(),
              'policy_version': audit_decode.POLICY_VERSION,
              'declared_policies': audit_decode.policy_names(),
              'provenance': provenance(), 'phases': phases}
    try:
        hardware_file = out/'hardware.json'
        hardware(hardware_file, reference)
        device = device_report(json.loads(hardware_file.read_text()), reference)
        phases.append({'phase': 'hardware', 'status': 'PASS', 'device': device['names'],
                       'cap_seconds': PHASE_CAPS['hardware'],
                       'seconds': round(time.monotonic() - started, 3)})
        result['device'] = device
        prompt_set = audit_decode.load_prompt_set()
        result['prompt_set'] = {
            'prompt_set_id': prompt_set['prompt_set_id'],
            'path': str(audit_decode.PROMPT_SET_PATH.relative_to(SOURCE)),
            'sha256': prompt_set['sha256'],
            'n_prompts': len(prompt_set['prompts']),
            'frozen_at_utc': prompt_set['frozen_at_utc'],
        }
        paths = weights_paths(weights, models)
        result['weights'] = {model: {'path': str(paths[model]),
                                     'files': sorted(p.name for p in paths[model].iterdir()
                                                     if p.is_file())}
                             for model in models}
        rows = {}
        for model in models:
            row, _ = audit_decode.load_row(audit_decode.DEFAULT_CONFIG, model)
            audit_decode.check_row(row)
            rows[model] = dict(row, repo=str(paths[model]))
        result['arms'] = declared_arms(models, policies)
        for arm in result['arms']:
            row = rows[arm['model']]
            entry = resolve(arm['policy'])
            if entry['backend'] != row['backend']:
                arm.update(status='SKIPPED_BACKEND_FAMILY',
                           reason=(f"policy belongs to backend {entry['backend']!r}, "
                                   f"model row is {row['backend']!r}"))
                continue
            remaining = job_cap - (time.monotonic() - started)
            if remaining < ARM_FLOOR_SECONDS:
                arm.update(status='NOT_TRIED_BUDGET', remaining_seconds=round(remaining, 3))
                continue
            begin = time.monotonic()
            record = audit_decode.run_arm(row, entry, prompt_set, max_new_tokens, seed)
            record['poolings'] = poolings(record['cases'])
            arm.update(status='MEASURED', seconds=round(time.monotonic() - begin, 3))
            arm_file = out/f"decode-audit-{arm['model']}-{arm['policy']}.json"
            arm_file.write_text(json.dumps(record, indent=2) + '\n')
            # The summary keeps every arm's numbers; the raw continuations stay in
            # the per-arm file, which is inside the evidence zip either way.
            summary = {key: value for key, value in record.items() if key != 'cases'}
            summary['cases_file'] = arm_file.name
            result['runs'].append(summary)
            print(json.dumps({'arm': f"{arm['model']}/{arm['policy']}",
                              'seconds': arm['seconds'],
                              'tokens_per_second_median_case':
                                  record['poolings']['tokens_emitted_per_second_median_case'],
                              'code_verdicts': record['aggregate']['code_verdicts']}),
                  flush=True)
        measured = [arm for arm in result['arms'] if arm['status'] == 'MEASURED']
        result['status'] = ('MEASURED' if len(measured) == len(result['arms'])
                            else 'PARTIAL' if measured else 'NOT_TRIED_BUDGET')
        result['verdict'] = verdict_from(result['status'], device, result['arms'],
                                         result['runs'], prompt_set)
    except BaseException as error:
        import traceback
        result.update(status='FAIL', error=str(error), failure=type(error).__name__)
        (out/'failure.txt').write_text(traceback.format_exc())
        print(traceback.format_exc(), flush=True)
    finally:
        result['wall_seconds'] = round(time.monotonic() - started, 3)
        result['phases'] = phases
        (out/'decode-audit.json').write_text(json.dumps(result, indent=2) + '\n')
        print('VERDICT:', json.dumps({key: (result.get('verdict') or {}).get(key)
                                      for key in ('status', 'evidence_level',
                                                  'arms_declared', 't4')},
                                     sort_keys=True), flush=True)
        print('STATUS:', result['status'], flush=True)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weights', type=Path, required=True,
                        help=f'read-only mount holding one snapshot directory per model id, '
                             f'e.g. {WEIGHTS_MOUNT}')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--models', default=','.join(DEFAULT_MODELS),
                        help='comma-separated bench/config.yaml model ids')
    parser.add_argument('--policies', default=','.join(DEFAULT_POLICIES),
                        help='comma-separated frozen decode-policy names')
    parser.add_argument('--max-new-tokens', type=int, default=DEFAULT_MAX_NEW_TOKENS)
    parser.add_argument('--seed', type=int, default=SEED)
    parser.add_argument('--job-cap', type=float, default=JOB_CAP)
    parser.add_argument('--reference-device', action='store_true',
                        help='record a non-T4 host as a separate configuration; nothing here '
                             'clears a T4 claim either way')
    args = parser.parse_args(argv)
    result = run(args.weights, args.out, tuple(args.models.split(',')),
                 tuple(args.policies.split(',')), args.max_new_tokens, args.seed,
                 args.reference_device, args.job_cap)
    return 0 if result['status'] in ('MEASURED', 'PARTIAL') else 1


if __name__ == '__main__':
    raise SystemExit(main())
