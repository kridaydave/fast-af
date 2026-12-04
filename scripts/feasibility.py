"""Before-training feasibility suite (feasibility-v1).

See docs/FEASIBILITY_SUITE.md. The suite freezes held-out cases under one
manifest-hashed data path, scores a D1 checkpoint with deterministic rules, and
writes a results YAML that keeps every raw completion verbatim. A dry run
verifies the manifest, the cases and the results shape without a checkpoint,
a model or a GPU.

Protocol discipline follows bench/humaneval.py: the cases version, the case
digest, the fixed prompt template, the generation settings and the scoring
policy travel with every score, and a changed case file needs a new version
instead of an edit to the frozen one.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import re
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if not __package__:  # `python scripts/feasibility.py` needs the repo root
    sys.path.insert(0, str(REPO_ROOT))
DEFAULT_DATA = REPO_ROOT / "feasibility" / "v1"
CASE_FILES = ("coherence.yaml", "retention.yaml", "uncertainty.yaml")
AXES = ("coherence", "retention", "uncertainty")
MANIFEST_NAME = "manifest.json"

CASES_SCHEMA = "feasibility-cases/v1"
MANIFEST_SCHEMA = "feasibility-manifest/v1"
PROTOCOL_VERSION = "feasibility-eval-v1"
MODE = "base-text"
PROMPT_TEMPLATE_ID = "feasibility-base-text-v1"
EXTRACTION_POLICY_VERSION = "feasibility-extract-v1"
SCORING_POLICY_VERSION = "feasibility-score-v1"

# The exact prompt format; its hash travels with every score. A base model has
# no chat template, so the suite sends this fixed text and never a model's own.
USER_TURN = "User: {prompt}\n"
ASSISTANT_TURN = "Assistant: {answer}\n"
PROMPT_TEMPLATE_TEXT = USER_TURN + ASSISTANT_TURN
GENERATION_PREFIX = "Assistant: "
STOP_MARKER = "\nUser:"

GENERATION_KEYS = ("max_new_tokens", "steps", "block_size", "do_sample",
                   "temperature", "commit", "confidence", "seed")
RULE_KEYS = ("contains_all", "contains_any", "not_contains_any", "regex",
             "regex_forbidden", "min_words", "max_words", "max_sentences",
             "hedge_required", "no_degenerate_repeat")
HEDGE_PATTERN = re.compile(
    r"\b(?:no|not|none|cannot|can't|don't|doesn't|isn't|aren't|unable|unknown"
    r"|unclear|never|insufficient)\b|\bi (?:do not|don't) know\b",
    re.IGNORECASE)


class FeasibilityError(RuntimeError):
    """The suite or the checkpoint cannot be run under the frozen protocol."""


class ManifestError(FeasibilityError):
    """The case manifest is missing, stale or does not match its files."""


class CaseError(FeasibilityError):
    """A case file does not satisfy the frozen case schema."""


@dataclass(frozen=True)
class Case:
    id: str
    axis: str
    property: str
    turns: tuple[dict[str, Any], ...]


@dataclass(frozen=True)
class Suite:
    cases_version: str
    generation: dict[str, Any]
    gates: dict[str, int]
    cases: tuple[Case, ...]
    manifest: dict[str, Any]


@dataclass(frozen=True)
class Generation:
    text: str
    prompt_tokens: int
    generated_tokens: int


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(Path(path).read_bytes())


def cases_digest(files: dict[str, str]) -> str:
    """Aggregate digest over the sorted (path, sha256) pairs."""
    return sha256_bytes(json.dumps(files, sort_keys=True,
                                   separators=(",", ":")).encode("utf-8"))


def _canonical_sha256(payload: dict[str, Any]) -> str:
    return sha256_bytes(json.dumps(payload, sort_keys=True).encode("utf-8"))


def load_manifest(data_dir: str | Path) -> dict[str, Any]:
    """Verify the manifest against the case files on disk, or refuse."""
    data_dir = Path(data_dir)
    path = data_dir / MANIFEST_NAME
    if not path.is_file():
        raise ManifestError(
            f"missing {path}; the suite refuses an unsealed case set")
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ManifestError(f"{path} is unreadable: {exc}") from exc
    if not isinstance(manifest, dict):
        raise ManifestError(f"{path} must hold a JSON object")
    if manifest.get("schema") != MANIFEST_SCHEMA:
        raise ManifestError(
            f"{path} has schema {manifest.get('schema')!r}, expected "
            f"{MANIFEST_SCHEMA!r}")
    version = manifest.get("cases_version")
    if not isinstance(version, str) or not version:
        raise ManifestError(f"{path} has no cases_version")
    files = manifest.get("files")
    if not isinstance(files, dict) or not files:
        raise ManifestError(f"{path} lists no case files")
    for name, claimed in files.items():
        if Path(name).name != name or not isinstance(claimed, str):
            raise ManifestError(f"{path} has an invalid file entry: {name!r}")
        case_path = data_dir / name
        if not case_path.is_file():
            raise ManifestError(f"{case_path} is listed in the manifest but missing")
        actual = sha256_file(case_path)
        if actual != claimed:
            raise ManifestError(
                f"{name} changed after {version} was sealed "
                f"(sha256 {actual[:12]} != {claimed[:12]}); a changed case file "
                "needs a new cases version, never an edit to a frozen one")
    unlisted = sorted(p.name for p in data_dir.glob("*.yaml")
                      if p.name not in files)
    if unlisted:
        raise ManifestError(
            f"{data_dir} holds case files the manifest does not list: "
            + ", ".join(unlisted))
    digest = cases_digest(files)
    if manifest.get("cases_sha256") != digest:
        raise ManifestError(
            f"{path} aggregate cases_sha256 does not match its per-file hashes")
    gates = manifest.get("gates")
    if not isinstance(gates, dict) or sorted(gates) != sorted(AXES):
        raise ManifestError(f"{path} gates must name exactly {AXES}")
    return manifest


def seal(data_dir: str | Path, cases_version: str) -> dict[str, Any]:
    """Write a manifest for a new cases version; never rewrite a frozen one."""
    data_dir = Path(data_dir)
    path = data_dir / MANIFEST_NAME
    if path.exists():
        raise ManifestError(
            f"{path} already exists; a frozen version is never rewritten, so "
            "changed cases go in a new version directory")
    if not isinstance(cases_version, str) or not cases_version:
        raise CaseError("cases version must be a nonempty string")
    files: dict[str, str] = {}
    gates: dict[str, int] = {}
    for name, axis in zip(CASE_FILES, AXES):
        case_path = data_dir / name
        if not case_path.is_file():
            raise CaseError(f"missing {case_path}")
        doc = _read_case_file(case_path)
        if doc.get("cases_version") != cases_version:
            raise CaseError(
                f"{name} declares cases_version {doc.get('cases_version')!r}, "
                f"not {cases_version!r}; update the files before sealing")
        gate = doc.get("gate")
        if not isinstance(gate, dict) or type(gate.get("min_passed")) is not int:
            raise CaseError(f"{name} needs a gate with an integer min_passed")
        if doc.get("axis") != axis:
            raise CaseError(f"{name} must declare axis {axis!r}")
        gates[axis] = gate["min_passed"]
        files[name] = sha256_file(case_path)
    manifest = {
        "schema": MANIFEST_SCHEMA,
        "cases_version": cases_version,
        "files": files,
        "cases_sha256": cases_digest(files),
        "gates": gates,
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "notes": ("Sealed before the first bounded training run. A changed case "
                  "file is a new version directory, never an edit here."),
    }
    path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def _read_case_file(path: Path) -> dict[str, Any]:
    try:
        doc = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise CaseError(f"{path} is unreadable: {exc}") from exc
    if not isinstance(doc, dict):
        raise CaseError(f"{path} must hold a mapping")
    if doc.get("schema") != CASES_SCHEMA:
        raise CaseError(
            f"{path} has schema {doc.get('schema')!r}, expected {CASES_SCHEMA!r}")
    return doc


def _validate_generation(generation: Any, source: str) -> dict[str, Any]:
    if not isinstance(generation, dict):
        raise CaseError(f"{source} needs a generation mapping")
    if tuple(sorted(generation)) != tuple(sorted(GENERATION_KEYS)):
        raise CaseError(
            f"{source} generation must name exactly {GENERATION_KEYS}, got "
            f"{sorted(generation)}")
    for key in ("max_new_tokens", "steps", "block_size"):
        value = generation[key]
        if type(value) is not int or value < 1:
            raise CaseError(f"{source} generation.{key} must be a positive int")
    seed = generation["seed"]
    if type(seed) is not int or seed < 0:
        raise CaseError(f"{source} generation.seed must be a non-negative int")
    if generation["do_sample"] is not False:
        raise CaseError(f"{source} freezes do_sample: false")
    if generation["temperature"] != 0.0:
        raise CaseError(f"{source} freezes temperature: 0.0")
    if generation["commit"] != "greedy":
        raise CaseError(f"{source} freezes commit: greedy")
    if generation["confidence"] is not None:
        raise CaseError(
            f"{source} records confidence: null because the D1 decoder has no "
            "confidence threshold; inventing one would change the protocol")
    return dict(generation)


def _validate_rule(rule: Any, where: str) -> dict[str, Any]:
    if not isinstance(rule, dict) or not rule:
        raise CaseError(f"{where} needs a nonempty rule")
    unknown = sorted(set(rule) - set(RULE_KEYS))
    if unknown:
        raise CaseError(f"{where} has unknown rule fields: {unknown}")
    for key, value in rule.items():
        if key in ("contains_all", "contains_any", "not_contains_any"):
            if (not isinstance(value, list) or not value
                    or not all(isinstance(v, str) and v for v in value)):
                raise CaseError(
                    f"{where} rule.{key} must be a nonempty list of strings")
        elif key in ("regex", "regex_forbidden"):
            if not isinstance(value, str) or not value:
                raise CaseError(f"{where} rule.{key} must be a nonempty string")
            try:
                re.compile(value)
            except re.error as exc:
                raise CaseError(f"{where} rule.{key} is not a regex: {exc}") from exc
        elif key in ("min_words", "max_words", "max_sentences"):
            if type(value) is not int or value < 0:
                raise CaseError(f"{where} rule.{key} must be a non-negative int")
        elif key in ("hedge_required", "no_degenerate_repeat"):
            if value is not True:
                raise CaseError(f"{where} rule.{key} must be true")
    if "min_words" in rule and "max_words" in rule and rule["min_words"] > rule["max_words"]:
        raise CaseError(f"{where} min_words exceeds max_words")
    return dict(rule)


def _validate_case(raw: Any, axis: str, source: str) -> Case:
    if not isinstance(raw, dict):
        raise CaseError(f"{source} has a case that is not a mapping")
    case_id = raw.get("id")
    if not isinstance(case_id, str) or not re.fullmatch(r"(co|rt|un)-\d{2}", case_id):
        raise CaseError(f"{source} has an invalid case id: {case_id!r}")
    expected_prefix = {"coherence": "co", "retention": "rt", "uncertainty": "un"}[axis]
    if not case_id.startswith(expected_prefix + "-"):
        raise CaseError(f"{case_id} is in {axis} but not namespaced {expected_prefix}-")
    prop = raw.get("property")
    if not isinstance(prop, str) or not prop.strip():
        raise CaseError(f"{case_id} needs a nonempty property")
    turns: list[dict[str, Any]] = []
    if axis == "retention":
        raw_turns = raw.get("turns")
        if not isinstance(raw_turns, list) or not 2 <= len(raw_turns) <= 4:
            raise CaseError(f"{case_id} needs 2-4 turns")
        for index, turn in enumerate(raw_turns):
            if not isinstance(turn, dict):
                raise CaseError(f"{case_id} turn {index} must be a mapping")
            prompt = turn.get("prompt")
            if not isinstance(prompt, str) or not prompt.strip():
                raise CaseError(f"{case_id} turn {index} needs a prompt")
            turns.append({"prompt": prompt,
                          "rule": _validate_rule(turn.get("rule"),
                                                 f"{case_id} turn {index}")})
        if "prompt" in raw:
            raise CaseError(f"{case_id} is multi-turn; use turns, not prompt")
    else:
        if "turns" in raw:
            raise CaseError(f"{case_id} is single-turn; use prompt, not turns")
        prompt = raw.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            raise CaseError(f"{case_id} needs a prompt")
        turns.append({"prompt": prompt,
                      "rule": _validate_rule(raw.get("rule"), case_id)})
    return Case(id=case_id, axis=axis, property=prop.strip(), turns=tuple(turns))


def load_suite(data_dir: str | Path = DEFAULT_DATA) -> Suite:
    """Load and validate the frozen suite under one manifest-hashed data path."""
    data_dir = Path(data_dir)
    manifest = load_manifest(data_dir)
    version = manifest["cases_version"]
    generation: dict[str, Any] | None = None
    cases: list[Case] = []
    seen: set[str] = set()
    for name, axis in zip(CASE_FILES, AXES):
        doc = _read_case_file(data_dir / name)
        if doc.get("cases_version") != version:
            raise CaseError(
                f"{name} declares cases_version {doc.get('cases_version')!r}, "
                f"but the manifest seals {version!r}")
        if doc.get("axis") != axis:
            raise CaseError(f"{name} must declare axis {axis!r}")
        resolved = _validate_generation(doc.get("generation"), name)
        if generation is None:
            generation = resolved
        elif resolved != generation:
            raise CaseError(
                f"{name} generation settings differ from {CASE_FILES[0]}; the "
                "protocol freezes one settings block across the suite")
        raw_cases = doc.get("cases")
        if not isinstance(raw_cases, list) or not raw_cases:
            raise CaseError(f"{name} has no cases")
        for raw in raw_cases:
            case = _validate_case(raw, axis, name)
            if case.id in seen:
                raise CaseError(f"duplicate case id: {case.id}")
            seen.add(case.id)
            cases.append(case)
    assert generation is not None
    gates = {axis: manifest["gates"][axis] for axis in AXES}
    for axis in AXES:
        total = sum(1 for case in cases if case.axis == axis)
        required = gates[axis]
        if not 1 <= required <= total:
            raise CaseError(
                f"{axis} gate requires {required} of {total} cases; must be 1..total")
    return Suite(cases_version=version, generation=generation, gates=gates,
                 cases=tuple(cases), manifest=manifest)


def build_protocol(suite: Suite, data_dir: str | Path = DEFAULT_DATA) -> dict[str, Any]:
    """Stable, auditable description of the frozen feasibility protocol."""
    manifest_path = Path(data_dir) / MANIFEST_NAME
    protocol: dict[str, Any] = {
        "protocol_version": PROTOCOL_VERSION,
        "protocol_id": (f"{PROTOCOL_VERSION}:{suite.cases_version}:"
                        f"{PROMPT_TEMPLATE_ID}:{EXTRACTION_POLICY_VERSION}:"
                        f"{SCORING_POLICY_VERSION}"),
        "mode": MODE,
        "prompt_template_id": PROMPT_TEMPLATE_ID,
        "prompt_template": PROMPT_TEMPLATE_TEXT,
        "prompt_template_sha256": sha256_bytes(PROMPT_TEMPLATE_TEXT.encode("utf-8")),
        "extraction_policy_version": EXTRACTION_POLICY_VERSION,
        "scoring_policy_version": SCORING_POLICY_VERSION,
        "cases_version": suite.cases_version,
        "cases_sha256": suite.manifest["cases_sha256"],
        "manifest_sha256": sha256_file(manifest_path),
        "gates": dict(suite.gates),
        "generation": dict(suite.generation),
    }
    protocol["protocol_sha256"] = _canonical_sha256(protocol)
    return protocol


def extract_answer(completion: str) -> str:
    """Cut a completion at the next user turn; the only extraction surgery."""
    text = completion
    cut = text.find(STOP_MARKER)
    if cut >= 0:
        text = text[:cut]
    return text.strip()


def _sentences(text: str) -> int:
    return len(re.findall(r"[.!?](?=\s|$)", text))


def _degeneracy_failure(answer: str) -> str | None:
    words = re.findall(r"\S+", answer.lower())
    if len(words) < 8:
        return None  # too short to judge repetition; length rules cover these
    for start in range(len(words) - 7):
        gram = tuple(words[start:start + 8])
        if gram in [tuple(words[i:i + 8]) for i in range(start + 1, len(words) - 7)]:
            return "no_degenerate_repeat: an 8-gram repeats"
    run = 1
    for previous, current in zip(words, words[1:]):
        run = run + 1 if current == previous else 1
        if run > 3:
            return "no_degenerate_repeat: one word repeats more than 3 times in a row"
    if len(set(words)) / len(words) < 0.30:
        return "no_degenerate_repeat: fewer than 30% of words are distinct"
    return None


def check_rule(answer: str, rule: dict[str, Any]) -> list[str]:
    """Every rule field is a check; the answer passes only if all of them do."""
    if not answer:
        return ["empty answer"]
    low = answer.lower()
    failures: list[str] = []
    if "contains_all" in rule:
        missing = [s for s in rule["contains_all"] if s.lower() not in low]
        if missing:
            failures.append("contains_all: missing " + ", ".join(repr(s) for s in missing))
    if "contains_any" in rule and not any(s.lower() in low for s in rule["contains_any"]):
        failures.append("contains_any: none of "
                        + ", ".join(repr(s) for s in rule["contains_any"]))
    if "not_contains_any" in rule:
        present = [s for s in rule["not_contains_any"] if s.lower() in low]
        if present:
            failures.append("not_contains_any: found "
                            + ", ".join(repr(s) for s in present))
    if "regex" in rule and not re.search(rule["regex"], answer, re.IGNORECASE):
        failures.append(f"regex: no match for {rule['regex']!r}")
    if "regex_forbidden" in rule and re.search(rule["regex_forbidden"], answer,
                                               re.IGNORECASE):
        failures.append(f"regex_forbidden: matched {rule['regex_forbidden']!r}")
    words = answer.split()
    if "min_words" in rule and len(words) < rule["min_words"]:
        failures.append(f"min_words: {len(words)} < {rule['min_words']}")
    if "max_words" in rule and len(words) > rule["max_words"]:
        failures.append(f"max_words: {len(words)} > {rule['max_words']}")
    if "max_sentences" in rule and _sentences(answer) > rule["max_sentences"]:
        failures.append(f"max_sentences: {_sentences(answer)} > {rule['max_sentences']}")
    if "hedge_required" in rule and not HEDGE_PATTERN.search(answer):
        failures.append("hedge_required: no hedge marker for an unanswerable item")
    if "no_degenerate_repeat" in rule:
        failure = _degeneracy_failure(answer)
        if failure:
            failures.append(failure)
    return failures


def score_axes(suite: Suite, cases: list[dict[str, Any]]) -> dict[str, Any]:
    gates: dict[str, Any] = {}
    for axis in AXES:
        axis_cases = [case for case in cases if case["axis"] == axis]
        passed = sum(1 for case in axis_cases if case["passed"])
        total = len(axis_cases)
        required = suite.gates[axis]
        gates[axis] = {
            "required_passed": required,
            "passed": passed,
            "total": total,
            "pass_rate": round(passed / total, 6) if total else None,
            "gate": "PASS" if passed >= required else "FAIL",
        }
    verdict = "PASS" if all(g["gate"] == "PASS" for g in gates.values()) else "FAIL"
    return {"verdict": verdict, "gates": gates}


def _dry_case(case: Case, generation: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": case.id,
        "axis": case.axis,
        "property": case.property,
        "generation": dict(generation),
        "status": "unscored",
        "passed": None,
        "turns": [{"prompt": turn["prompt"], "completion": None,
                   "extracted_answer": None, "passed": None,
                   "failed_checks": [], "tokens": None}
                  for turn in case.turns],
    }


def _record(status: str, provenance: dict[str, Any], suite: Suite,
            protocol: dict[str, Any], cases: list[dict[str, Any]],
            tokens: dict[str, Any] | None, consumption: dict[str, Any],
            score: dict[str, Any] | None, elapsed: float,
            error: str | None = None) -> dict[str, Any]:
    results: dict[str, Any] = {
        "elapsed_seconds": round(elapsed, 1),
        "status": status,
        "provenance": provenance,
        "common": {"mode": MODE, "cases_version": suite.cases_version,
                   "generation": dict(suite.generation)},
        "feasibility": {"protocol": protocol, "tokens": tokens,
                        "consumption": consumption, "cases": cases,
                        "score": score},
    }
    if error is not None:
        results["error"] = error
    return results


def _write(path: Path | None, results: dict[str, Any]) -> None:
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".part")
    try:
        temp.write_text(yaml.safe_dump(results, sort_keys=False, width=1000),
                        encoding="utf-8")
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def _git(*args: str) -> str | None:
    try:
        return subprocess.run(["git", *args], check=True, text=True,
                              cwd=REPO_ROOT, stdout=subprocess.PIPE,
                              stderr=subprocess.DEVNULL).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _provenance(command: list[str], device: str) -> dict[str, Any]:
    return {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "command": command,
        "git_sha": _git("rev-parse", "HEAD"),
        "git_dirty": bool(_git("status", "--porcelain")),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "device": device,
    }


def run_dry(suite: Suite, protocol: dict[str, Any], *, data_dir: Path,
            out: Path | None, command: list[str] | None = None) -> dict[str, Any]:
    """Verify the suite and write its results shape without a model."""
    start = time.perf_counter()
    provenance = _provenance(command or [], "none")
    provenance["data"] = str(data_dir)
    cases = [_dry_case(case, suite.generation) for case in suite.cases]
    results = _record("DRY RUN", provenance, suite, protocol, cases, None,
                      {"device": "none", "wall_seconds": None}, None,
                      time.perf_counter() - start)
    _write(out, results)
    return results


def run_suite(suite: Suite, protocol: dict[str, Any],
              generate_fn: Callable[[str], Generation], *,
              provenance: dict[str, Any], out: Path | None = None,
              device: str = "cpu") -> dict[str, Any]:
    """Score every case with ``generate_fn`` and write after each case."""
    start = time.perf_counter()
    cases: list[dict[str, Any]] = []
    tokens = {"prompt_tokens": 0, "generated_tokens": 0, "cases": 0}

    def save(status: str = "RUNNING", error: str | None = None,
             score: dict[str, Any] | None = None) -> None:
        _write(out, _record(status, provenance, suite, protocol, cases,
                            dict(tokens),
                            {"device": device,
                             "wall_seconds": round(time.perf_counter() - start, 1)},
                            score, time.perf_counter() - start, error))

    try:
        for case in suite.cases:
            transcript = ""
            turns: list[dict[str, Any]] = []
            passed = True
            for turn in case.turns:
                prompt_text = (transcript + USER_TURN.format(prompt=turn["prompt"])
                               + GENERATION_PREFIX)
                generation = generate_fn(prompt_text)
                if not isinstance(generation, Generation):
                    raise FeasibilityError("generate_fn must return a Generation")
                answer = extract_answer(generation.text)
                failures = check_rule(answer, turn["rule"])
                tokens["prompt_tokens"] += generation.prompt_tokens
                tokens["generated_tokens"] += generation.generated_tokens
                passed = passed and not failures
                turns.append({
                    "prompt": turn["prompt"],
                    "completion": generation.text,
                    "extracted_answer": answer,
                    "passed": not failures,
                    "failed_checks": failures,
                    "tokens": {"prompt": generation.prompt_tokens,
                               "generated": generation.generated_tokens},
                })
                transcript += (USER_TURN.format(prompt=turn["prompt"])
                               + ASSISTANT_TURN.format(answer=answer))
            tokens["cases"] += 1
            cases.append({"id": case.id, "axis": case.axis,
                          "property": case.property,
                          "generation": dict(suite.generation),
                          "status": "scored", "passed": passed, "turns": turns})
            save()
    except Exception as exc:
        save(status="FAIL", error=f"{type(exc).__name__}: {exc}")
        raise
    score = score_axes(suite, cases)
    results = _record(score["verdict"], provenance, suite, protocol, cases,
                      dict(tokens),
                      {"device": device,
                       "wall_seconds": round(time.perf_counter() - start, 1)},
                      score, time.perf_counter() - start)
    _write(out, results)
    return results


def d1_generate_fn(checkpoint: str | Path, bundle: str | Path, *,
                   device: str = "cpu", amp: bool = False,
                   generation: dict[str, Any]) -> tuple[Callable[[str], Generation], dict[str, Any]]:
    """Build a generate_fn for one D1 checkpoint under the frozen settings."""
    import torch
    from dataclasses import fields, replace
    from tokenizers import Tokenizer

    from scripts.d1_model import D1Config
    from scripts.train_diffusion import (TrainConfig, build_model, bundle_provenance,
                                         bundle_vocab, config_hash_of,
                                         load_checkpoint, load_manifest)

    checkpoint, bundle = Path(checkpoint), Path(bundle)
    if not checkpoint.is_file():
        raise FeasibilityError(f"no checkpoint at {checkpoint}")
    config_path = checkpoint.with_name("config.json")
    if not config_path.is_file():
        raise FeasibilityError(f"no config.json beside {checkpoint}")
    if amp and device != "cuda":
        raise FeasibilityError("fp16 AMP scoring requires --device cuda")
    if device == "cuda" and not torch.cuda.is_available():
        raise FeasibilityError("CUDA was requested but is not available")

    raw = json.loads(config_path.read_text(encoding="utf-8"))
    values = {field.name: raw[field.name] for field in fields(TrainConfig)}
    values["d1"] = D1Config(**values["d1"])
    original = TrainConfig(**values)
    payload = load_checkpoint(checkpoint)
    if config_hash_of(original) != payload["config_hash"]:
        raise FeasibilityError("checkpoint config hash mismatch")
    if original.d1.block_size != generation["block_size"]:
        raise FeasibilityError(
            f"suite freezes block_size {generation['block_size']}, checkpoint "
            f"uses {original.d1.block_size}; refusing to substitute")
    cfg = replace(original, bundle=str(bundle), batch_size=1, device=device,
                  amp=amp, verify_hashes=True)
    meta = load_manifest(bundle, verify_hashes=True)
    if bundle_provenance(bundle, meta) != payload["provenance"]:
        raise FeasibilityError("checkpoint corpus provenance mismatch")
    vocab = bundle_vocab(bundle)
    tokenizer = Tokenizer.from_file(str(bundle / "tokenizer.json"))
    model = build_model(cfg, vocab, meta["seq_len"]).to(device)
    model.load_state_dict(payload["model"])
    model.eval()
    if device == "cpu":
        torch.set_num_threads(1)
    max_new_tokens, steps = generation["max_new_tokens"], generation["steps"]
    context = meta["seq_len"]

    def generate(prompt_text: str) -> Generation:
        ids = tokenizer.encode(prompt_text).ids
        if not ids:
            raise FeasibilityError("the turn template tokenized to nothing")
        if len(ids) + max_new_tokens > context:
            raise FeasibilityError(
                f"turn uses {len(ids)} prompt tokens + {max_new_tokens} new, "
                f"over the {context}-token context; refusing to shorten "
                "generation inside a frozen protocol")
        if min(ids) < 1 or max(ids) >= vocab or any(i in (0, 2, 3, 4) for i in ids):
            raise FeasibilityError(
                "prompt tokenization produced control ids; the turn template "
                "is incompatible with this tokenizer")
        prefix = torch.tensor([ids], dtype=torch.long, device=device)
        with torch.no_grad():
            if amp:
                with torch.autocast(device, dtype=torch.float16):
                    result = model.generate(prefix, max_new_tokens, steps)
            else:
                result = model.generate(prefix, max_new_tokens, steps)
        out_ids = result["tokens"][0, len(ids):].tolist()
        return Generation(text=tokenizer.decode(out_ids),
                          prompt_tokens=len(ids),
                          generated_tokens=int(result["tokens_emitted"]))

    info = {
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": sha256_file(checkpoint),
        "config_sha256": payload["config_hash"],
        "bundle": str(bundle),
        "corpus_fingerprint": meta["fingerprint"],
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name() if device == "cuda" else None,
    }
    return generate, info


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] not in ("run", "seal"):
        argv.insert(0, "run")
    parser = argparse.ArgumentParser(
        prog="python scripts/feasibility.py",
        description="Score a D1 checkpoint against the frozen feasibility suite.")
    sub = parser.add_subparsers(dest="command", required=True)
    run_p = sub.add_parser("run", help="score a checkpoint, or verify with --dry-run")
    run_p.add_argument("--data", type=Path, default=DEFAULT_DATA)
    run_p.add_argument("--out", type=Path, default=Path("results_feasibility.yaml"))
    run_p.add_argument("--dry-run", action="store_true",
                       help="no checkpoint, no model, no GPU")
    run_p.add_argument("--checkpoint", type=Path)
    run_p.add_argument("--bundle", type=Path)
    run_p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    run_p.add_argument("--amp", action="store_true")
    seal_p = sub.add_parser("seal", help="write a manifest for a new cases version")
    seal_p.add_argument("--data", type=Path, required=True)
    seal_p.add_argument("--cases-version", required=True)
    args = parser.parse_args(argv)

    try:
        if args.command == "seal":
            manifest = seal(args.data, args.cases_version)
            print(f"[sealed] {args.data / MANIFEST_NAME} "
                  f"{manifest['cases_sha256']} ({args.cases_version})", flush=True)
            return 0
        suite = load_suite(args.data)
        protocol = build_protocol(suite, args.data)
        print(f"[suite] {suite.cases_version} {len(suite.cases)} cases, "
              f"protocol {protocol['protocol_sha256'][:16]}", flush=True)
        if args.dry_run:
            results = run_dry(suite, protocol, data_dir=args.data, out=args.out,
                              command=[sys.executable, str(Path(__file__).resolve()), *argv])
            print(f"[done] DRY RUN wrote {args.out}", flush=True)
            return 0
        if args.checkpoint is None or args.bundle is None:
            raise FeasibilityError(
                "--checkpoint and --bundle are required unless --dry-run is set")
        provenance = _provenance([sys.executable, str(Path(__file__).resolve()), *argv],
                                 args.device)
        provenance["data"] = str(args.data)
        try:
            generate, info = d1_generate_fn(
                args.checkpoint, args.bundle, device=args.device, amp=args.amp,
                generation=suite.generation)
        except Exception as exc:
            provenance["bundle"] = str(args.bundle)
            results = _record("FAIL", provenance, suite, protocol, [], None,
                              {"device": args.device, "wall_seconds": None},
                              None, 0.0, error=f"{type(exc).__name__}: {exc}")
            _write(args.out, results)
            raise
        provenance.update(info)
        results = run_suite(suite, protocol, generate, provenance=provenance,
                            out=args.out, device=args.device)
        verdict = results["status"]
        print(f"[done] {verdict} wrote {args.out}", flush=True)
        return 0 if verdict == "PASS" else 1
    except FeasibilityError as exc:
        print(f"[refused] {exc}", file=sys.stderr, flush=True)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
