"""Frozen decode policies, identified by a hash over their exact settings.

A decode policy is the sampler: how a backend turns logits into committed
tokens. It is frozen so two runs can be compared knowing only that the
sampler was the same, and so a result can never be attributed to a decode
setting that was edited after the fact. This follows the same discipline as
`docs/EVALUATION_PROTOCOL.md` for the HumanEval prompt and extraction
protocol: a versioned id, the settings verbatim, and a SHA-256 over the exact
settings that the result row carries.

The settings vocabulary is exactly the one `bench/token_baseline.py` already
records for the G1 sampler regression (``block_size``, ``steps``,
``confidence``, ``temperature``, ``commit``, ``kv_cache``, ``dtype``), so an
audit row and a G1 capture can be checked against each other. An
autoregressive policy is declared in its own family with its own settings,
and a policy names the backend family it belongs to so the audit cannot run
an AR policy on the diffusion loop or the reverse.

Nothing here is evidence about quality. A policy is a setting, and the audit
that measures what a policy does is `bench/audit_decode.py`.
"""
from __future__ import annotations

import hashlib
import json

POLICY_VERSION = "decode-policy-v1"

# Names a run may ask for. Each entry is frozen: the sha256 below is over the
# canonical settings, and tests/test_decode_policy.py pins every hash, so an
# edit to any setting is a hard test failure rather than a silent change.
DECLARED = {
    "greedy-baseline-v0": {
        "backend": "custom",
        "description": ("The decode policy every recorded benchmark row used: "
                        "greedy argmax at temperature 0 with the 0.9 confidence "
                        "commit rule, block 32, 8 denoising steps, fp16."),
        "settings": {
            "block_size": 32,
            "steps": 8,
            "confidence": 0.9,
            "temperature": 0.0,
            "commit": "confidence",
            "kv_cache": False,
            "dtype": "float16",
        },
    },
    "card-tau0.7-topk-v1": {
        "backend": "custom",
        "description": ("The smoldlm-144m model card's own settings: temperature "
                        "0.7 (card requires >= 0.5), topk commit schedule, block "
                        "32, 8 denoising steps, fp16."),
        "settings": {
            "block_size": 32,
            "steps": 8,
            "confidence": 0.9,
            "temperature": 0.7,
            "commit": "topk",
            "kv_cache": False,
            "dtype": "float16",
        },
    },
    "card-tau0.7-confidence-v1": {
        "backend": "custom",
        "description": ("Diagnostic arm for defect D3: the card's temperature and "
                        "the old 0.9 confidence commit rule. The threshold is "
                        "calibrated to greedy max-probs, so this arm measures the "
                        "collapse the naive temperature patch falls into."),
        "settings": {
            "block_size": 32,
            "steps": 8,
            "confidence": 0.9,
            "temperature": 0.7,
            "commit": "confidence",
            "kv_cache": False,
            "dtype": "float16",
        },
    },
    "ar-greedy-v0": {
        "backend": "hf",
        "description": ("The autoregressive control arm: greedy decoding "
                        "(do_sample false) to a forced length, the speed "
                        "generation policy the repo's AR rows already use. It "
                        "covers raw continuations only; the HumanEval chat "
                        "path is governed by docs/EVALUATION_PROTOCOL.md and "
                        "is not a decode policy here."),
        "settings": {
            "do_sample": False,
            "force_length": True,
            "add_special_tokens": True,
        },
    },
}


def canonical(settings: dict) -> str:
    return json.dumps(settings, sort_keys=True, separators=(",", ":"))


def settings_hash(settings: dict) -> str:
    return hashlib.sha256(canonical(settings).encode("utf-8")).hexdigest()


def names() -> list[str]:
    return sorted(DECLARED)


def resolve(name: str, backend: str | None = None) -> dict:
    """Return the frozen policy for ``name``, refusing anything undeclared.

    ``backend`` (when given) must match the policy's own family: an audit
    run that mixed an AR policy with the diffusion loop would produce a row
    labelled with a decoder it never used.
    """
    if name not in DECLARED:
        raise ValueError(
            f"unknown decode policy {name!r}; declared policies: "
            + ", ".join(names()))
    entry = DECLARED[name]
    if backend is not None and entry["backend"] != backend:
        raise ValueError(
            f"decode policy {name!r} belongs to backend "
            f"{entry['backend']!r}, not {backend!r}")
    settings = dict(entry["settings"])
    return {
        "policy_version": POLICY_VERSION,
        "policy_id": f"{POLICY_VERSION}:{name}",
        "name": name,
        "backend": entry["backend"],
        "description": entry["description"],
        "settings": settings,
        "policy_sha256": settings_hash(settings),
    }


def check_row(row: dict) -> dict:
    """Resolve a `bench/config.yaml` row's declared policy and check drift.

    A row may repeat sampler knobs; they must agree with the frozen policy,
    so a config edit cannot quietly become an undeclared decode policy. Rows
    that declare no policy return None (many rows are roster entries that this
    audit never runs).
    """
    name = row.get("decode_policy")
    if name is None:
        return None
    policy = resolve(name, row.get("backend"))
    for key, value in row.items():
        if key in policy["settings"] and policy["settings"][key] != value:
            raise ValueError(
                f"{row.get('id')}: config declares {key}={value!r} but decode "
                f"policy {name!r} freezes {key}={policy['settings'][key]!r}")
    return policy


def probe_settings_from_backend(backend) -> dict:
    """Read the effective sampler settings off a live custom backend."""
    return {
        "block_size": backend.block_size,
        "steps": backend.steps,
        "confidence": backend.confidence,
        "temperature": backend.temperature,
        "commit": backend.commit,
        "kv_cache": backend.kv_cache,
        "dtype": backend.dtype,
    }
