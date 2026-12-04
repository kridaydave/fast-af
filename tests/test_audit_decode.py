"""The audit runner refuses undeclared arms and records raw evidence.

The end-to-end test uses a fake backend: it proves the row shape (raw
completion, token ids, decode accounting, metrics, aggregates) without
downloading a model. Real-model wiring stays in
tests/test_smoldlm_wiring.py, and the GPU measurement is
results_decode_audit.yaml.
"""
from types import SimpleNamespace

import pytest
import yaml

from bench import audit_decode


class FakeTokenizer:
    def encode(self, text):
        return SimpleNamespace(ids=[10, 11, 12])


class FakeBackend:
    """A stand-in for load_smoldlm's result that matches one frozen policy."""

    def __init__(self, settings, text, token_ids):
        self.block_size = settings["block_size"]
        self.steps = settings["steps"]
        self.confidence = settings["confidence"]
        self.temperature = settings["temperature"]
        self.commit = settings["commit"]
        self.kv_cache = settings["kv_cache"]
        self.dtype = settings["dtype"]
        self.tokenizer = FakeTokenizer()
        self.device = "cpu"
        self.model_source_sha256 = "f" * 64
        self._text = text
        self._ids = token_ids

    def generate(self, prompt, out_len):
        return SimpleNamespace(
            text=self._text, num_tokens=len(self._ids), decode_seconds=0.5,
            prefill_seconds=0.1, prefill_kind="not_separable", passes=1,
            warm_passes=0, blocks=1, fill_counts=[2, 2], fallback_commits=0,
            stop_reason="max_new_tokens", token_ids=list(self._ids))


def fake_backend(monkeypatch, text, token_ids):
    def build(row, policy):
        return FakeBackend(policy["settings"], text, token_ids)

    monkeypatch.setattr(audit_decode, "_build_backend", build)


def test_unknown_policy_is_refused_before_any_model_is_built(monkeypatch):
    def explode(row, policy):  # pragma: no cover - must never run
        raise AssertionError("a backend was built for an unknown policy")

    monkeypatch.setattr(audit_decode, "_build_backend", explode)
    with pytest.raises(ValueError, match="unknown decode policy"):
        audit_decode.run(["smoldlm-144m"], ["card-tau0.9"],
                         config_path=audit_decode.DEFAULT_CONFIG)


def test_a_model_with_no_runnable_policy_is_refused():
    with pytest.raises(ValueError, match="none of the requested policies"):
        audit_decode.run(["smollm2-135m"], ["greedy-baseline-v0"],
                         config_path=audit_decode.DEFAULT_CONFIG)


def test_a_policy_for_another_backend_is_skipped_on_the_record(monkeypatch):
    fake_backend(monkeypatch, "    return corrupted\n", [11, 92, 763, 12])
    doc = audit_decode.run(["smoldlm-144m"],
                           ["greedy-baseline-v0", "ar-greedy-v0"],
                           config_path=audit_decode.DEFAULT_CONFIG,
                           max_new_tokens=4, limit_prompts=1)
    assert [run["policy"]["name"] for run in doc["runs"]] == ["greedy-baseline-v0"]
    assert doc["skipped"] == [{"model": "smoldlm-144m", "policy": "ar-greedy-v0",
                               "reason": ("policy belongs to backend 'hf', "
                                          "model row is 'custom'")}]


def test_row_that_declares_no_policy_is_refused():
    with pytest.raises(ValueError, match="declares no decode_policy"):
        audit_decode.run(["llada-8b-default"], [],
                         config_path=audit_decode.DEFAULT_CONFIG)


def test_unknown_model_id_names_the_known_ones():
    with pytest.raises(ValueError, match="unknown model id"):
        audit_decode.run(["smoldlm-1b"], ["greedy-baseline-v0"],
                         config_path=audit_decode.DEFAULT_CONFIG)


def test_backend_settings_drift_is_an_error(monkeypatch):
    def build(row, policy):
        return FakeBackend(dict(policy["settings"], temperature=0.5), "x", [1])

    monkeypatch.setattr(audit_decode, "_build_backend", build)
    with pytest.raises(ValueError, match="does not match frozen policy"):
        audit_decode.run(["smoldlm-144m"], ["greedy-baseline-v0"],
                         config_path=audit_decode.DEFAULT_CONFIG,
                         limit_prompts=1)


def test_arm_records_raw_completion_token_ids_and_accounting(monkeypatch):
    text = "    return corrupted\n"
    ids = [11, 92, 763, 12]
    fake_backend(monkeypatch, text, ids)
    doc = audit_decode.run(["smoldlm-144m"], ["greedy-baseline-v0"],
                           config_path=audit_decode.DEFAULT_CONFIG,
                           max_new_tokens=4, limit_prompts=2)
    assert doc["schema"] == audit_decode.SCHEMA
    assert doc["prompt_set"]["n_prompts"] == 2
    run = doc["runs"][0]
    assert run["policy"]["policy_id"] == "decode-policy-v1:greedy-baseline-v0"
    assert run["policy_applied"] == {"checked": True,
                                     "settings": run["policy"]["settings"]}
    assert run["generation"]["max_new_tokens"] == 4
    assert run["aggregate"]["n_cases"] == 2
    case = run["cases"][0]
    # the raw completion is preserved verbatim, not trimmed for display
    assert case["continuation"] == text
    assert case["token_ids"] == ids
    assert case["tokens_emitted"] == len(ids)
    assert case["passes"] == 1 and case["blocks"] == 1
    assert case["metrics"]["rep4"] == 0.0
    assert run["timing"]["tokens_per_pass"] == 4.0


def test_results_yaml_round_trips_through_a_parser(monkeypatch):
    fake_backend(monkeypatch, "    return corrupted\n", [11, 92, 763, 12])
    doc = audit_decode.run(["smoldlm-144m"], ["greedy-baseline-v0"],
                           config_path=audit_decode.DEFAULT_CONFIG,
                           max_new_tokens=4, limit_prompts=1)
    payload = yaml.safe_dump(doc, sort_keys=False, allow_unicode=True,
                             width=1000)
    loaded = yaml.safe_load(payload)
    assert loaded == doc
