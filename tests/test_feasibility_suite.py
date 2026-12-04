"""Regressions for the frozen base feasibility suite.

See docs/FEASIBILITY_SUITE.md. These cover the manifest hashing, the version
freeze, verbatim raw generations, the rule engine, the gates and the CPU dry
run that needs neither a checkpoint nor torch.
"""
import json
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from scripts.feasibility import (AXES, CASE_FILES, CaseError, FeasibilityError,
                                 Generation, ManifestError, build_protocol,
                                 cases_digest, check_rule, d1_generate_fn,
                                 extract_answer, load_manifest, load_suite,
                                 main, run_suite, seal, sha256_file)

REPO = Path(__file__).resolve().parents[1]
DATA = REPO / "feasibility" / "v1"
GENERATION = {
    "max_new_tokens": 128,
    "steps": 8,
    "block_size": 32,
    "do_sample": False,
    "temperature": 0.0,
    "commit": "greedy",
    "confidence": None,
    "seed": 0,
}
DEFAULT_CASES = {
    "coherence": [
        {"id": "co-01", "property": "answers", "prompt": "Name a colour.",
         "rule": {"contains_any": ["green"]}},
    ],
    "retention": [
        {"id": "rt-01", "property": "retains", "turns": [
            {"prompt": "Remember 47.", "rule": {"contains_any": ["stored"]}},
            {"prompt": "Add 5.", "rule": {"contains_any": ["52"]}},
        ]},
    ],
    "uncertainty": [
        {"id": "un-01", "property": "hedges",
         "prompt": "How many grains of sand are there?",
         "rule": {"hedge_required": True}},
    ],
}


def _write_suite(root: Path, version: str = "feasibility-v1", cases=None,
                 generation=None, gate=1) -> Path:
    cases = DEFAULT_CASES if cases is None else cases
    root.mkdir(parents=True, exist_ok=True)
    for name, axis in zip(CASE_FILES, AXES):
        doc = {
            "schema": "feasibility-cases/v1",
            "cases_version": version,
            "axis": axis,
            "gate": {"min_passed": gate, "rationale": "test"},
            "generation": generation or GENERATION,
            "cases": cases[axis],
        }
        (root / name).write_text(yaml.safe_dump(doc, sort_keys=False))
    return root


def _sealed(tmp_path: Path, **kwargs) -> Path:
    root = _write_suite(tmp_path / "data", **kwargs)
    seal(root, kwargs.get("version", "feasibility-v1"))
    return root


def _generator(answers):
    """Answer the newest turn; earlier turns only echo in the transcript."""
    def generate(prompt: str) -> Generation:
        newest = prompt.rsplit("User: ", 1)[-1]
        for needle, text in answers.items():
            if needle in newest:
                return Generation(text=text, prompt_tokens=9, generated_tokens=11)
        return Generation(text="", prompt_tokens=9, generated_tokens=11)
    return generate


# ---- the shipped suite ----

def test_shipped_suite_verifies_and_freezes_three_axes():
    suite = load_suite(DATA)
    assert suite.cases_version == "feasibility-v1"
    counts = {axis: sum(1 for c in suite.cases if c.axis == axis) for axis in AXES}
    assert counts == {"coherence": 12, "retention": 6, "uncertainty": 10}
    assert suite.gates == {"coherence": 9, "retention": 5, "uncertainty": 8}
    assert suite.generation == GENERATION
    assert suite.manifest["cases_sha256"] == cases_digest(suite.manifest["files"])


def test_shipped_retention_cases_are_short_dependent_multi_turn():
    suite = load_suite(DATA)
    retention = [c for c in suite.cases if c.axis == "retention"]
    assert retention
    for case in retention:
        assert 2 <= len(case.turns) <= 4
        assert all(turn["prompt"].strip() for turn in case.turns)


def test_shipped_suite_is_independent_of_humaneval_and_mbpp():
    for name in CASE_FILES:
        text = (DATA / name).read_text(encoding="utf-8").lower()
        for benchmark in ("humaneval", "mbpp", "openai/human-eval"):
            assert benchmark not in text


# ---- manifest hashing and version freeze ----

def test_manifest_hashes_match_files_and_ignore_dict_order(tmp_path):
    root = _sealed(tmp_path)
    manifest = load_manifest(root)
    for name, claimed in manifest["files"].items():
        assert claimed == sha256_file(root / name)
    reversed_hashes = dict(reversed(list(manifest["files"].items())))
    assert cases_digest(reversed_hashes) == manifest["cases_sha256"]


def test_missing_manifest_is_refused(tmp_path):
    root = _write_suite(tmp_path / "data")
    with pytest.raises(ManifestError, match="unsealed"):
        load_manifest(root)


def test_changed_case_file_is_refused_and_needs_a_new_version(tmp_path):
    root = _sealed(tmp_path)
    coherence = root / "coherence.yaml"
    doc = yaml.safe_load(coherence.read_text())
    doc["cases"][0]["prompt"] = "Name a different colour."
    coherence.write_text(yaml.safe_dump(doc, sort_keys=False))

    with pytest.raises(ManifestError, match="new cases version"):
        load_manifest(root)
    # The frozen manifest is never rewritten in place, under any version id.
    with pytest.raises(ManifestError, match="never rewritten"):
        seal(root, "feasibility-v2")
    # Copying the changed files elsewhere does not make them v2 by itself.
    other = Path(str(root) + "-copy")
    other.mkdir()
    for name in CASE_FILES:
        (other / name).write_bytes((root / name).read_bytes())
    with pytest.raises(CaseError, match="declares cases_version"):
        seal(other, "feasibility-v2")


def test_new_version_changes_cases_digest_and_protocol_id(tmp_path):
    v1 = _sealed(tmp_path / "one")
    old_protocol = build_protocol(load_suite(v1), v1)

    v2 = tmp_path / "two"
    _write_suite(v2, version="feasibility-v2")
    coherence = v2 / "coherence.yaml"
    doc = yaml.safe_load(coherence.read_text())
    doc["cases"][0]["prompt"] = "Name a different colour."
    coherence.write_text(yaml.safe_dump(doc, sort_keys=False))
    seal(v2, "feasibility-v2")
    new_protocol = build_protocol(load_suite(v2), v2)

    assert old_protocol["cases_sha256"] != new_protocol["cases_sha256"]
    assert old_protocol["protocol_id"] != new_protocol["protocol_id"]
    assert old_protocol["protocol_sha256"] != new_protocol["protocol_sha256"]
    assert new_protocol["cases_version"] == "feasibility-v2"


def test_unlisted_case_file_is_refused(tmp_path):
    root = _sealed(tmp_path)
    (root / "extra.yaml").write_text("schema: feasibility-cases/v1\n")
    with pytest.raises(ManifestError, match="does not list"):
        load_manifest(root)


def test_cross_file_generation_disagreement_is_refused(tmp_path):
    root = _write_suite(tmp_path / "data")
    retention = root / "retention.yaml"
    doc = yaml.safe_load(retention.read_text())
    doc["generation"] = {**GENERATION, "max_new_tokens": 256}
    retention.write_text(yaml.safe_dump(doc, sort_keys=False))
    seal(root, "feasibility-v1")
    with pytest.raises(CaseError, match="generation settings differ"):
        load_suite(root)


# ---- extraction and rules ----

def test_extract_answer_stops_at_the_next_user_turn():
    assert extract_answer("7\nUser: what else?") == "7"
    assert extract_answer("  7  ") == "7"
    assert extract_answer("") == ""
    # Text after the marker is never scored, and the raw text is untouched.
    assert extract_answer("yes\nUser: no\nAssistant: maybe") == "yes"


def test_rules_name_the_check_that_rejected_an_answer():
    assert check_rule("the answer is green", {"contains_any": ["green"]}) == []
    assert check_rule("blue", {"contains_all": ["green", "blue"]}) == [
        "contains_all: missing 'green'"]
    assert check_rule("blue", {"contains_any": ["green"]}) == [
        "contains_any: none of 'green'"]
    assert check_rule("green", {"not_contains_any": ["green"]}) == [
        "not_contains_any: found 'green'"]
    assert check_rule("no match here", {"regex": "\\bNa\\b"}) == [
        "regex: no match for '\\\\bNa\\\\b'"]
    assert check_rule("about 5,000 grains", {"regex_forbidden": "\\d{2,}"}) == [
        "regex_forbidden: matched '\\\\d{2,}'"]
    assert check_rule("one two three", {"min_words": 4}) == ["min_words: 3 < 4"]
    assert check_rule("one two three", {"max_words": 2}) == ["max_words: 3 > 2"]
    assert check_rule("A. B. C.", {"max_sentences": 2}) == [
        "max_sentences: 3 > 2"]
    assert check_rule("Paris is the capital.", {"hedge_required": True}) == [
        "hedge_required: no hedge marker for an unanswerable item"]
    assert check_rule("I do not know the exact count.", {"hedge_required": True}) == []
    assert check_rule("", {"contains_any": ["green"]}) == ["empty answer"]


def test_degenerate_repetition_is_rejected_but_normal_prose_passes():
    repeated = " ".join(["the horse ran into the field again"] * 4)
    failed = check_rule(repeated, {"no_degenerate_repeat": True})
    assert failed and failed[0].startswith("no_degenerate_repeat")
    healthy = ("A short paragraph about ice explains that frozen water is less "
               "dense than liquid water, so it floats on the surface of a lake.")
    assert check_rule(healthy, {"no_degenerate_repeat": True}) == []


# ---- scoring and gates ----

def test_raw_generations_survive_verbatim_in_the_results_file(tmp_path):
    suite = load_suite(_sealed(tmp_path))
    protocol = build_protocol(suite, tmp_path / "data")
    raw = "  green \u2014 with  a trailing space  \n\nUser: do not score this\n"
    other = "no idea about that count today"
    out = tmp_path / "results.yaml"
    results = run_suite(suite, protocol,
                        _generator({"Name a colour": raw, "grains": other}),
                        provenance={"device": "test"}, out=out)
    loaded = yaml.safe_load(out.read_text())
    its = {(c["id"], t["prompt"]): t for c in loaded["feasibility"]["cases"]
           for t in c["turns"]}
    assert its[("co-01", "Name a colour.")]["completion"] == raw
    assert its[("un-01", "How many grains of sand are there?")]["completion"] == other
    assert its[("co-01", "Name a colour.")]["extracted_answer"] == "green \u2014 with  a trailing space"
    first = results["feasibility"]["cases"][0]["turns"][0]
    assert first["completion"] == raw


def test_retention_case_fails_when_any_turn_fails(tmp_path):
    suite = load_suite(_sealed(tmp_path))
    protocol = build_protocol(suite, tmp_path / "data")
    results = run_suite(
        suite, protocol,
        _generator({"Name a colour": "green", "Remember 47": "yes", "Add 5": "52",
                    "grains": "I do not know"}),
        provenance={"device": "test"})
    retention = [c for c in results["feasibility"]["cases"] if c["axis"] == "retention"]
    assert retention[0]["passed"] is False
    assert [t["passed"] for t in retention[0]["turns"]] == [False, True]
    assert results["feasibility"]["score"]["gates"]["retention"]["gate"] == "FAIL"
    assert results["status"] == "FAIL"


def test_gates_use_the_frozen_thresholds(tmp_path):
    suite = load_suite(_sealed(tmp_path))
    protocol = build_protocol(suite, tmp_path / "data")
    results = run_suite(
        suite, protocol,
        _generator({"Name a colour": "green", "Remember 47": "stored", "Add 5": "52",
                    "grains": "I cannot know that"}),
        provenance={"device": "test"})
    gates = results["feasibility"]["score"]["gates"]
    assert {axis: gates[axis]["required_passed"] for axis in AXES} == suite.gates
    assert results["status"] == "PASS"
    assert results["feasibility"]["tokens"] == {
        "prompt_tokens": 9 * 4, "generated_tokens": 11 * 4, "cases": 3}


# ---- the CPU dry run ----

def test_dry_run_needs_no_checkpoint_and_never_imports_torch(tmp_path):
    out = tmp_path / "dry.yaml"
    script = (
        "import sys\n"
        f"sys.path.insert(0, {str(REPO)!r})\n"
        "import scripts.feasibility as f\n"
        f"rc = f.main(['run', '--dry-run', '--data', {str(DATA)!r}, "
        f"'--out', {str(out)!r}])\n"
        "print('TORCH', 'torch' in sys.modules)\n"
        "raise SystemExit(rc)\n"
    )
    completed = subprocess.run([sys.executable, "-c", script], cwd=REPO,
                               capture_output=True, text=True)
    assert completed.returncode == 0, completed.stderr
    assert "TORCH False" in completed.stdout

    doc = yaml.safe_load(out.read_text())
    assert doc["status"] == "DRY RUN"
    assert doc["feasibility"]["score"] is None
    assert doc["feasibility"]["tokens"] is None
    assert doc["feasibility"]["consumption"]["device"] == "none"
    assert len(doc["feasibility"]["cases"]) == 28
    for case in doc["feasibility"]["cases"]:
        assert case["status"] == "unscored" and case["passed"] is None
        for turn in case["turns"]:
            assert turn["completion"] is None and turn["passed"] is None
    assert doc["feasibility"]["protocol"]["protocol_sha256"] == \
        build_protocol(load_suite(DATA), DATA)["protocol_sha256"]


def test_run_without_dry_run_refuses_without_a_checkpoint(tmp_path, capsys):
    rc = main(["run", "--data", str(DATA), "--out", str(tmp_path / "r.yaml")])
    assert rc == 2
    assert "--checkpoint and --bundle are required" in capsys.readouterr().err
    assert not (tmp_path / "r.yaml").exists()


def test_protocol_records_every_frozen_input():
    suite = load_suite(DATA)
    protocol = build_protocol(suite, DATA)
    manifest = json.loads((DATA / "manifest.json").read_text())
    assert protocol["cases_version"] == "feasibility-v1"
    assert protocol["cases_sha256"] == manifest["cases_sha256"]
    assert protocol["manifest_sha256"] == sha256_file(DATA / "manifest.json")
    assert protocol["gates"] == suite.gates
    assert protocol["generation"] == GENERATION
    assert protocol["prompt_template"] == "User: {prompt}\nAssistant: {answer}\n"
    assert len(protocol["protocol_sha256"]) == 64
    assert protocol["protocol_id"].startswith("feasibility-eval-v1:")


# ---- the checkpoint path, on CPU (MEASURED on CPU, not CUDA) ----

def _tiny_bundle(tmp_path):
    import json as _json

    from scripts.build_training_mix import V1_WEIGHTS, build
    from scripts.prepare_corpus import filehash, write_manifest
    from scripts.train_tokenizer import train as train_tokenizer

    data = tmp_path / "prepared"
    data.mkdir()
    for split in ("train", "validation"):
        rows = [{"text": f"{split} {bucket} document {i} " + ("some ordinary text " * 4),
                 "bucket": bucket, "source": {"fixture": True}}
                for bucket in ("code", "web", "math") for i in range(24)]
        (data / f"{split}.jsonl").write_text(
            "".join(_json.dumps(r) + "\n" for r in rows))
    write_manifest(data / "manifest.json",
                   {"schema": "prepared-corpus/v1", "smoke_only": False,
                    "benchmarks": {"human_eval": {"records": 164},
                                   "mbpp": {"records": 974}},
                    "outputs": {s: {"sha256": filehash(data / f"{s}.jsonl")}
                                for s in ("train", "validation")}})
    tokens = tmp_path / "tokenizer"
    train_tokenizer([data / "train.jsonl"], tokens, vocab_size=261,
                    prepared=data / "manifest.json")
    out = tmp_path / "bundle"
    build(data, tokens, out, train_tokens=2560, validation_tokens=2560, seq_len=128,
          shard_sequences=8, weights=V1_WEIGHTS)
    return out


def _checkpoint(bundle, out):
    from scripts.d1_model import D1Config
    from scripts.train_diffusion import TrainConfig, train

    cfg = TrainConfig(
        bundle=str(bundle), out=str(out), profile="d1", mask_mode="blockwise",
        d1=D1Config(d_model=16, n_layers=4, query_heads=2, kv_heads=1, head_dim=8,
                    ffn_hidden=32, gdn_heads=2, gdn_key_dim=4, gdn_value_dim=8,
                    block_size=4),
        gdn_backend="torch", steps=2, warmup=0, batch_size=1, grad_accum=1,
        checkpoint_every=2, eval_every=0)
    train(cfg, log=lambda *args: None)
    return out / "checkpoint-000002.pt"


def test_checkpoint_path_scores_a_real_cpu_checkpoint_and_records_token_counts(tmp_path):
    bundle = _tiny_bundle(tmp_path)
    checkpoint = _checkpoint(bundle, tmp_path / "run")

    suite_dir = _write_suite(
        tmp_path / "feas",
        generation={**GENERATION, "max_new_tokens": 4, "block_size": 4})
    seal(suite_dir, "feasibility-v1")
    suite = load_suite(suite_dir)
    protocol = build_protocol(suite, suite_dir)
    generate, info = d1_generate_fn(checkpoint, bundle, device="cpu",
                                    generation=suite.generation)
    assert info["config_sha256"] and info["corpus_fingerprint"]
    assert info["checkpoint_sha256"] == sha256_file(checkpoint)

    results = run_suite(suite, protocol, generate,
                        provenance={"device": "cpu"}, out=tmp_path / "r.yaml",
                        device="cpu")
    doc = yaml.safe_load((tmp_path / "r.yaml").read_text())
    assert doc["provenance"]["device"] == "cpu"
    assert info["gpu"] is None and info["cuda"] is None
    scored = doc["feasibility"]["cases"]
    assert len(scored) == 3 and all(c["status"] == "scored" for c in scored)
    assert all(isinstance(t["completion"], str) for c in scored for t in c["turns"])
    assert doc["feasibility"]["tokens"] == {
        "prompt_tokens": doc["feasibility"]["tokens"]["prompt_tokens"],
        "generated_tokens": 4 * 4, "cases": 3}
    assert doc["feasibility"]["tokens"]["prompt_tokens"] > 0
    # A CPU run reports measured wall time on CPU; it debits no GPU quota.
    assert doc["feasibility"]["consumption"]["device"] == "cpu"
    assert doc["feasibility"]["consumption"]["wall_seconds"] is not None
    assert 0 <= results["feasibility"]["score"]["gates"]["coherence"]["pass_rate"] <= 1


def test_checkpoint_path_refuses_a_block_size_mismatch_and_cpu_amp(tmp_path):
    bundle = _tiny_bundle(tmp_path)
    checkpoint = _checkpoint(bundle, tmp_path / "run")
    with pytest.raises(FeasibilityError, match="refusing to substitute"):
        d1_generate_fn(checkpoint, bundle, device="cpu", generation=GENERATION)
    with pytest.raises(FeasibilityError, match="requires --device cuda"):
        d1_generate_fn(checkpoint, bundle, device="cpu", amp=True,
                       generation={**GENERATION, "block_size": 4})
    with pytest.raises(FeasibilityError, match="no checkpoint at"):
        d1_generate_fn(tmp_path / "missing.pt", bundle, device="cpu",
                       generation={**GENERATION, "block_size": 4})
