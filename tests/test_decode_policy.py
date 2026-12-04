"""The decode-policy registry is frozen: hashes are pinned and bad ids refuse.

A decode policy that can change silently makes every audit row that cites it
unreadable, so the hash of each declared policy is a literal in this file. If
a setting is edited on purpose, this test is supposed to fail: bump the policy
version and name, then update the pin in the same commit that changes the
setting.
"""
import importlib.util
import json
from pathlib import Path

import pytest
import yaml

from bench import decode_policy as dp

ROOT = Path(__file__).resolve().parents[1]

PINNED = {
    "greedy-baseline-v0": "d64fa617bb779675742b240068768a3e9c36af94085eb2f71725713ab8836aa8",
    "card-tau0.7-topk-v1": "25517b56fe142238926198c97c5dc5847ee92808d27110b2cfd0debe5e5a9fda",
    "card-tau0.7-confidence-v1": "18b93ae9afe1d435814e4c80bd3a45b0cb526aee37df7563ab5547990e6c9bca",
    "ar-greedy-v0": "267bacfb5510eb84738e240a7730eeb1086167562c0a4a546fbbc9863f124aa4",
}


def test_every_declared_policy_hash_is_pinned():
    assert dp.names() == sorted(PINNED)
    for name, expected in PINNED.items():
        assert dp.resolve(name)["policy_sha256"] == expected


def test_policy_id_carries_the_version_and_the_name():
    policy = dp.resolve("greedy-baseline-v0")
    assert policy["policy_id"] == f"{dp.POLICY_VERSION}:greedy-baseline-v0"
    assert policy["policy_version"] == dp.POLICY_VERSION


def test_canonical_settings_hash_ignores_key_order():
    a = dp.settings_hash({"temperature": 0.0, "steps": 8})
    b = dp.settings_hash({"steps": 8, "temperature": 0.0})
    assert a == b and len(a) == 64


def test_hash_changes_when_a_setting_changes():
    greedy = dp.resolve("greedy-baseline-v0")["settings"]
    amended = dict(greedy, temperature=0.7)
    assert dp.settings_hash(amended) != dp.settings_hash(greedy)


def test_unknown_policy_is_refused_with_the_declared_names():
    with pytest.raises(ValueError, match="unknown decode policy"):
        dp.resolve("greedy-temperature-1.0")
    with pytest.raises(ValueError, match="unknown decode policy"):
        dp.resolve("Greedy-Baseline-V0")


def test_policy_refuses_a_backend_family_it_does_not_belong_to():
    with pytest.raises(ValueError, match="belongs to backend"):
        dp.resolve("ar-greedy-v0", "custom")
    with pytest.raises(ValueError, match="belongs to backend"):
        dp.resolve("greedy-baseline-v0", "hf")


def test_resolved_policy_is_a_copy_not_the_registry_entry():
    policy = dp.resolve("greedy-baseline-v0")
    policy["settings"]["temperature"] = 1.0
    assert dp.DECLARED["greedy-baseline-v0"]["settings"]["temperature"] == 0.0


def test_greedy_policy_matches_the_settings_the_g1_capture_records():
    # the vocabulary and values bench/token_baseline.py already freezes
    settings = dp.resolve("greedy-baseline-v0")["settings"]
    assert set(settings) == {"block_size", "steps", "confidence", "temperature",
                             "commit", "kv_cache", "dtype"}
    assert settings == {"block_size": 32, "steps": 8, "confidence": 0.9,
                        "temperature": 0.0, "commit": "confidence",
                        "kv_cache": False, "dtype": "float16"}


def test_roster_rows_declare_only_declared_policies_and_do_not_drift():
    cfg = yaml.safe_load((ROOT / "bench/config.yaml").read_text())
    declared = [row for row in cfg["models"] if "decode_policy" in row]
    assert {row["id"] for row in declared} == {"smoldlm-144m", "smollm2-135m"}
    for row in declared:
        policy = dp.check_row(row)
        assert policy is not None
        assert policy["backend"] == row["backend"]
        for key in set(policy["settings"]) & set(row):
            assert row[key] == policy["settings"][key]


def test_row_knob_drift_from_the_frozen_policy_is_refused():
    row = {"id": "smoldlm-144m", "backend": "custom",
           "decode_policy": "greedy-baseline-v0", "temperature": 0.7}
    with pytest.raises(ValueError, match="temperature"):
        dp.check_row(row)


def test_row_without_a_policy_returns_none():
    assert dp.check_row({"id": "llada-8b-default", "backend": "dllm"}) is None


def test_frozen_prompt_set_matches_its_pinned_hash():
    from bench import audit_decode

    raw = (ROOT / "bench/prompts/decode-audit-v1.json").read_bytes()
    assert audit_decode._digest(raw) == audit_decode.PROMPT_SET_SHA256
    prompt_set = audit_decode.load_prompt_set()
    assert prompt_set["prompt_set_id"] == audit_decode.PROMPT_SET_ID
    kinds = [prompt["kind"] for prompt in prompt_set["prompts"]]
    assert kinds.count("code") == 8 and kinds.count("prose") == 4
    assert len({prompt["id"] for prompt in prompt_set["prompts"]}) == 12
    assert json.loads(raw)["prompts"] == prompt_set["prompts"]


def test_a_changed_prompt_set_is_refused(monkeypatch):
    from bench import audit_decode

    monkeypatch.setattr(audit_decode, "PROMPT_SET_SHA256", "0" * 64)
    with pytest.raises(ValueError, match="prompt set bytes hash"):
        audit_decode.load_prompt_set()


def test_metrics_module_has_no_model_dependency():
    # the audit's metric half must be importable and testable without torch
    spec = importlib.util.spec_from_file_location(
        "degeneration_alone", ROOT / "bench/degeneration.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.SOUP_CHARS == frozenset("()[]{}=;")
