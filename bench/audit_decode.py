"""Decode-policy degeneration audit: is the sampler a sane generator?

Runs a frozen prompt set through one roster model under one or more frozen
decode policies (see `bench/decode_policy.py`) and records, per case, the raw
completion, its token ids, the decode accounting the backends already report
(passes, blocks, fill counts, fallback commits), and the degeneration metrics
from `bench/degeneration.py`. Nothing is truncated for display: the raw text
is the evidence, and every aggregate is recomputable from the cases next to
it.

Design rules this file enforces, because a decode result is worthless without
them:

- The prompt set is frozen and hashed. This module holds its SHA-256 and
  refuses a file whose bytes differ.
- Only declared decode policies run. An unknown policy id raises before any
  model is loaded, so a mistyped arm cannot produce a row labelled with a
  decoder that never ran.
- The live backend's sampler settings are read back and compared to the
  frozen policy. A drift is an error, not a footnote.
- Length is a parameter, not a default to be assumed: every row records
  `max_new_tokens`, prompt tokens and tokens emitted.

Usage (the audit itself needs a GPU runtime, because it loads a model):

    python -m bench.audit_decode --models smoldlm-144m \\
        --policies greedy-baseline-v0,card-tau0.7-topk-v1,card-tau0.7-confidence-v1 \\
        --max-new-tokens 256 --out results_decode_audit.yaml

On Colab, `bench/colab_decode_audit.py` fetches one pinned commit of this
repository and calls this module, so the code that runs is the committed code.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
import statistics
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import yaml

from .decode_policy import (POLICY_VERSION, check_row, names as policy_names,
                            probe_settings_from_backend, resolve)
from .degeneration import BARS, aggregate, measure_case

SCHEMA = "decode-audit/v1"
ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "bench/config.yaml"
PROMPT_SET_PATH = ROOT / "bench/prompts/decode-audit-v1.json"
PROMPT_SET_ID = "decode-audit-v1"
PROMPT_SET_SHA256 = "9f05b601ff69cc8c83c1fb565e60dfab8ab422f40ef20a0cf9b38209148a16fb"
DEFAULT_MAX_NEW_TOKENS = 256


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def load_prompt_set(path: Path = PROMPT_SET_PATH) -> dict:
    """Load the frozen prompt set, refusing any byte-level change."""
    raw = Path(path).read_bytes()
    actual = _digest(raw)
    if actual != PROMPT_SET_SHA256:
        raise ValueError(
            f"{Path(path).name}: prompt set bytes hash to {actual}, but "
            f"bench/audit_decode.py freezes {PROMPT_SET_SHA256}. A frozen "
            "prompt set that changed is a new prompt set: bump the id, the "
            "hash and the metrics that reference it.")
    doc = json.loads(raw.decode("utf-8"))
    if doc.get("prompt_set_id") != PROMPT_SET_ID:
        raise ValueError(
            f"prompt set id {doc.get('prompt_set_id')!r} is not "
            f"{PROMPT_SET_ID!r}")
    prompts = doc["prompts"]
    seen = set()
    for prompt in prompts:
        if prompt["kind"] not in ("code", "prose"):
            raise ValueError(f"{prompt['id']}: unknown kind {prompt['kind']!r}")
        if prompt["id"] in seen:
            raise ValueError(f"duplicate prompt id {prompt['id']!r}")
        seen.add(prompt["id"])
    doc["sha256"] = actual
    doc["path"] = str(Path(path).relative_to(ROOT))
    return doc


def load_row(config_path: Path, model_id: str) -> tuple[dict, dict]:
    """Return (model row, common block) from the roster config."""
    config_path = Path(config_path)
    cfg = yaml.safe_load(config_path.read_text())
    for row in cfg.get("models", []):
        if row.get("id") == model_id:
            return row, cfg.get("common", {})
    raise ValueError(
        f"unknown model id {model_id!r} in {config_path}; known ids: "
        + ", ".join(row.get("id", "?") for row in cfg.get("models", [])))


def _seed_all(seed: int) -> None:
    import random

    import torch

    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _build_backend(row: dict, policy: dict):
    """Build the backend the row asks for, with the frozen policy's settings."""
    from .backends import TransformersBackend, load_smoldlm

    settings = policy["settings"]
    if policy["backend"] == "custom":
        backend = load_smoldlm(
            row["repo"],
            block_size=settings["block_size"],
            steps=settings["steps"],
            confidence=settings["confidence"],
            temperature=settings["temperature"],
            commit=settings["commit"],
            kv_cache=settings["kv_cache"],
            dtype=settings["dtype"],
            warm_batch=False)
    else:
        backend = TransformersBackend(row["repo"], row.get("quant"),
                                      settings.get("dtype", "float16"))
    return backend


def _check_policy_applied(policy: dict, backend) -> dict:
    """Read the sampler settings back off a live backend and compare."""
    if policy["backend"] != "custom":
        return {"checked": False, "reason": "hf backend has no probe surface"}
    actual = probe_settings_from_backend(backend)
    expected = policy["settings"]
    if actual != expected:
        raise ValueError(
            f"backend sampler {actual} does not match frozen policy "
            f"{policy['policy_id']} settings {expected}")
    return {"checked": True, "settings": actual}


def run_arm(row: dict, policy: dict, prompt_set: dict, max_new_tokens: int,
            seed: int) -> dict:
    """Run every frozen prompt through one (model, policy) arm."""
    backend = _build_backend(row, policy)
    applied = _check_policy_applied(policy, backend)
    if hasattr(backend, "device"):
        device = backend.device
    else:  # pragma: no cover - both backends set device
        device = None
    cases = []
    for index, prompt in enumerate(prompt_set["prompts"]):
        _seed_all(seed + index)
        if policy["backend"] == "custom":
            generation = backend.generate(prompt["text"], max_new_tokens)
            prompt_tokens = len(backend.tokenizer.encode(prompt["text"]).ids)
        else:
            generation = backend.generate(prompt["text"], max_new_tokens,
                                          force_length=True,
                                          add_special_tokens=True)
            prompt_tokens = len(
                backend.tokenizer(prompt["text"])["input_ids"])
        token_ids = list(generation.token_ids or [])
        if len(token_ids) != generation.num_tokens:
            raise RuntimeError(
                f"{prompt['id']}: {generation.num_tokens} tokens emitted but "
                f"{len(token_ids)} ids recorded")
        metrics = measure_case(prompt["kind"], prompt["text"],
                               generation.text, token_ids)
        cases.append({
            "prompt_id": prompt["id"],
            "kind": prompt["kind"],
            "prompt_text": prompt["text"],
            "prompt_sha256": _digest(prompt["text"].encode("utf-8")),
            "prompt_tokens": prompt_tokens,
            "continuation": generation.text,
            "token_ids": token_ids,
            "tokens_emitted": generation.num_tokens,
            "decode_seconds": round(generation.decode_seconds, 6),
            "tokens_per_second": round(
                generation.num_tokens / max(generation.decode_seconds, 1e-6), 6),
            "prefill_seconds": round(generation.prefill_seconds, 6),
            "prefill_kind": generation.prefill_kind,
            "passes": generation.passes,
            "warm_passes": generation.warm_passes,
            "blocks": generation.blocks,
            "fill_counts": generation.fill_counts,
            "fallback_commits": generation.fallback_commits,
            "stop_reason": generation.stop_reason,
            "metrics": metrics,
        })
    rollup = aggregate(cases)
    tps = [case["tokens_per_second"] for case in cases]
    settings = policy["settings"]
    return {
        "model": row["id"],
        "repo": row["repo"],
        "backend": row["backend"],
        "model_source_sha256": getattr(backend, "model_source_sha256", None),
        "device": device,
        "policy": {
            "policy_version": policy["policy_version"],
            "policy_id": policy["policy_id"],
            "name": policy["name"],
            "policy_sha256": policy["policy_sha256"],
            "description": policy["description"],
            "settings": settings,
        },
        "generation": {
            "prompt_set_id": prompt_set["prompt_set_id"],
            "prompt_set_sha256": prompt_set["sha256"],
            "max_new_tokens": max_new_tokens,
            "seed": seed,
            "force_length": bool(settings.get("force_length", True)),
            "dtype": settings.get("dtype"),
        },
        "policy_applied": applied,
        "timing": {
            "tokens_emitted": rollup["tokens_emitted"],
            "tokens_emitted_per_case": [case["tokens_emitted"]
                                        for case in cases],
            "stop_reasons": [case["stop_reason"] for case in cases],
            "passes": rollup["passes"],
            "tokens_per_pass": rollup["tokens_per_pass"],
            "fallback_commits": rollup["fallback_commits"],
            "median_tokens_per_second": round(statistics.median(tps), 3),
            "min_tokens_per_second": round(min(tps), 3),
            "max_tokens_per_second": round(max(tps), 3),
            "decode_seconds_total": round(
                sum(case["decode_seconds"] for case in cases), 6),
            "note": ("TPS is a by-product of this audit at this prompt length "
                     "and generation length; it is not the 1k-in/1k-out speed "
                     "contract of results_t4.yaml and is not comparable to it"),
        },
        "aggregate": rollup,
        "cases": cases,
    }


def _provenance(ref: str | None) -> dict:
    import torch

    packages = {}
    for name in ("torch", "tokenizers", "safetensors", "huggingface_hub",
                 "pyyaml"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    return {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "command": sys.argv,
        "repo_ref": ref,
        "git_sha": _git("rev-parse", "HEAD") if ref is None else ref,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "gpu": gpu,
        "cuda": torch.version.cuda,
        "device_count": torch.cuda.device_count(),
        "packages": packages,
        "audit_source_sha256": _digest(Path(__file__).read_bytes()),
    }


def _git(*args: str) -> str | None:
    try:
        return subprocess.run(["git", "-C", str(ROOT), *args], check=True,
                              text=True, stdout=subprocess.PIPE,
                              stderr=subprocess.DEVNULL).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def run(models: list[str], policies: list[str], *, config_path: Path,
        max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS, seed: int = 0,
        limit_prompts: int | None = None, ref: str | None = None) -> dict:
    """Run the audit and return the results document."""
    if max_new_tokens < 1:
        raise ValueError(f"max_new_tokens must be >= 1, got {max_new_tokens}")
    prompt_set = load_prompt_set()
    if limit_prompts is not None:
        prompt_set = dict(prompt_set)
        prompt_set["prompts"] = prompt_set["prompts"][:limit_prompts]
    rows = [load_row(config_path, model_id) for model_id in models]
    arms = []
    skipped = []
    for row, _common in rows:
        declared = check_row(row)
        if declared is None:
            raise ValueError(
                f"{row['id']}: the roster row declares no decode_policy, so "
                "there is nothing to audit it against; declare one in "
                f"{config_path.name} first")
        matched = 0
        for name in policies or [declared["name"]]:
            # resolve() is strict about the backend family; an arm this model
            # cannot run is skipped on the record rather than silently dropped
            entry = resolve(name)
            if entry["backend"] != row["backend"]:
                skipped.append({"model": row["id"], "policy": name,
                                "reason": (f"policy belongs to backend "
                                           f"{entry['backend']!r}, model row "
                                           f"is {row['backend']!r}")})
                continue
            arms.append((row, resolve(name, row["backend"])))
            matched += 1
        if not matched:
            raise ValueError(
                f"{row['id']}: none of the requested policies runs on its "
                f"{row['backend']!r} backend")
    doc = {
        "schema": SCHEMA,
        "prompt_set": {
            "prompt_set_id": prompt_set["prompt_set_id"],
            "path": str(PROMPT_SET_PATH.relative_to(ROOT)),
            "sha256": prompt_set["sha256"],
            "n_prompts": len(prompt_set["prompts"]),
            "n_code": sum(1 for prompt in prompt_set["prompts"]
                          if prompt["kind"] == "code"),
            "frozen_at_utc": prompt_set["frozen_at_utc"],
        },
        "metric_bars": BARS,
        "metric_definitions": metric_definitions(),
        "policy_version": POLICY_VERSION,
        "declared_policies": policy_names(),
        "provenance": _provenance(ref),
        "skipped": skipped,
        "runs": [],
    }
    for row, policy in arms:
        doc["runs"].append(run_arm(row, policy, prompt_set, max_new_tokens,
                                   seed))
    return doc


def metric_definitions() -> dict:
    return {
        "distinct_1": "unique generated token ids / generated tokens",
        "distinct_2": "unique adjacent token pairs / adjacent pairs",
        "rep4": "1 - unique 4-grams / 4-grams (token ids)",
        "soup_char_frac": ("share of characters in ( ) [ ] { } = ; in the raw "
                           "continuation, whitespace in the denominator"),
        "delimiter": ("naive bracket balance over prompt+continuation; strings "
                      "and comments are not stripped"),
        "parse_ok": ("ast.parse(prompt+continuation) succeeds; code prompts "
                     "only, prose records null"),
        "verdict": ("degenerate when rep4 >= 0.90 or soup >= 0.30; coherent "
                    "when rep4 <= 0.10 and soup <= 0.15; else between (code "
                    "cases only)"),
    }


def write_results(doc: dict, path: str | Path) -> tuple[Path, str]:
    """Write the results document verbatim and return (path, its sha256)."""
    payload = yaml.safe_dump(doc, sort_keys=False, allow_unicode=True,
                             width=1000)
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(payload)
    return out, _digest(payload.encode("utf-8"))


def summary_lines(doc: dict) -> list[str]:
    lines = [f"prompt set {doc['prompt_set']['prompt_set_id']} "
             f"({doc['prompt_set']['n_prompts']} prompts, "
             f"sha256 {doc['prompt_set']['sha256'][:12]})"]
    for run in doc["runs"]:
        agg = run["aggregate"]
        code = agg["code"]
        lines.append(
            f"{run['model']:>36} {run['policy']['policy_id'].split(':')[-1]:<26} "
            f"tok {agg['tokens_emitted']:>5} "
            f"rep4(code) {fmt(code['rep4'])} "
            f"soup(code) {fmt(code['soup_char_frac'])} "
            f"parse {agg['code_parse_ok']:>5} "
            f"delim {agg['code_delimiter_balanced']:>5} "
            f"tps {run['timing']['median_tokens_per_second']:>8.2f} "
            f"verdicts {agg['code_verdicts']}")
    return lines


def fmt(value) -> str:
    return "   na  " if value is None else f"{value:7.4f}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", required=True,
                        help="comma-separated roster ids from bench/config.yaml")
    parser.add_argument("--policies", default="",
                        help=("comma-separated declared policy names; default: "
                              "each row's own decode_policy"))
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--max-new-tokens", type=int,
                        default=DEFAULT_MAX_NEW_TOKENS)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--limit-prompts", type=int, default=None,
                        help="run only the first N frozen prompts (smoke only)")
    parser.add_argument("--ref", default=None,
                        help="pinned repository commit this audit runs from")
    parser.add_argument("--out", default="results_decode_audit.yaml")
    parser.add_argument("--print", dest="print_yaml", action="store_true",
                        default=True)
    parser.add_argument("--no-print", dest="print_yaml", action="store_false")
    args = parser.parse_args(argv)

    models = [item.strip() for item in args.models.split(",") if item.strip()]
    policies = [item.strip() for item in args.policies.split(",") if item.strip()]
    if not models:
        parser.error("--models needs at least one roster id")
    doc = run(models, policies, config_path=Path(args.config),
              max_new_tokens=args.max_new_tokens, seed=args.seed,
              limit_prompts=args.limit_prompts, ref=args.ref)
    out, doc_sha = write_results(doc, args.out)
    for line in summary_lines(doc):
        print(line)
    print(f"results written to {out} (yaml sha256 {doc_sha})")
    if args.print_yaml:
        print(f"=== BEGIN decode-audit YAML (sha256 {doc_sha}) ===")
        sys.stdout.write(out.read_text())
        print(f"=== END decode-audit YAML (sha256 {doc_sha}) ===")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
