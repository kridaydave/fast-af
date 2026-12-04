"""The results-record contract: parse-or-name-the-line, and name your prompt.

Two things are pinned here. A results document either parses, or the loader
fails with the file, line and column of the offending construct — never a bare
traceback that makes a person bisect a thousand-line file. And a generation row
carries its prompt text and the prompt's sha256, so `bench/run.py` refuses to
write a row it could not later audit.

Forward-only: the recorded files are inputs to these tests, never rewritten.
`results_t4.yaml` failing to parse is the recorded defect, and it stays
recorded.
"""
import importlib
from pathlib import Path

import pytest
import yaml

from bench import results
from bench.results import (GENERATION_ROW_KEYS, ResultsError, check_file,
                           check_generation_row, check_generation_rows,
                           generation_rows, load_results, sha256_text,
                           summary_line)

ROOT = Path(__file__).resolve().parents[1]


def good_row(**overrides):
    row = {"id": "m", "backend": "hf", "prompt": "def f(x):\n    return",
           "prompt_sha256": sha256_text("def f(x):\n    return"),
           "speed": {"median_tps": 1.0}}
    row.update(overrides)
    return row


def test_sha256_text_matches_known_vectors():
    assert sha256_text("") == (
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855")
    assert sha256_text("abc") == (
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad")


def test_the_recorded_file_failure_names_file_line_and_column():
    with pytest.raises(ResultsError) as caught:
        load_results(ROOT / "results_t4.yaml")
    message = str(caught.value)
    assert "results_t4.yaml:133:3" in message
    # the construct is named, not just the symptom
    assert "plain scalar that continues on an indented line" in message
    # and the offending line's text is quoted, so a person can go to it
    assert "risk / dLLM friction" in message


def test_the_defect_is_a_one_line_key_value_item_that_continues():
    # the shape results_t4.yaml uses: a list item that parses as a mapping
    # whose plain scalar continues on an indented line
    source = ("notes:\n"
              "- Not run: a, b (c; d\n"
              "  as plain e), f\n"
              "- next item\n")
    path = ROOT / "results_synthetic_continuation.yaml"
    try:
        path.write_text(source)
        with pytest.raises(ResultsError) as caught:
            load_results(path)
        assert "results_synthetic_continuation.yaml:3:3" in str(caught.value)
    finally:
        path.unlink(missing_ok=True)


def test_the_quoted_form_of_the_same_note_parses():
    doc = load_results(ROOT / "results_t4_corrected.yaml")
    assert isinstance(doc["results"], list)


# What the recorded files are, as found: this table is the caveat's data.
RECORDED = {
    "results_t4.yaml": (False, 0, 0),
    "results_t4_corrected.yaml": (True, 2, 0),
    "results_t4_smoldlm.yaml": (True, 1, 0),
    "results_t4_tier1.yaml": (True, 3, 0),
    "results_smoke.yaml": (True, 0, 0),
    "results_track_a.yaml": (True, 2, 0),
}


def test_every_historical_generation_row_is_counted_and_audited_or_named():
    files = sorted(ROOT.glob("results*.yaml"))
    assert files, "the repository's recorded results files are the fixture"
    by_name = {Path(report["path"]).name: report
               for report in (check_file(path) for path in files)}
    assert set(RECORDED) <= set(by_name)
    for name, (parsed, rows, auditable) in RECORDED.items():
        report = by_name[name]
        assert report["parsed"] is parsed, name
        assert report["rows"] == rows, name
        assert report["auditable"] == auditable, name
        # every generation row is either audited or named, never silently
        # skipped, and nothing recorded is rewritten to fit the new rule
        assert report["auditable"] + len(report["unauditable"]) == report["rows"]
    for name, report in by_name.items():
        if name in RECORDED:
            continue
        # forward-only: a results file written from now on is auditable
        assert report["parsed"] is True, name
        assert report["unauditable"] == [], name


def test_summary_line_says_what_cannot_be_audited():
    assert summary_line(check_file(ROOT / "results_t4.yaml")).startswith(
        "results_t4.yaml: does not parse")
    line = summary_line(check_file(ROOT / "results_t4_smoldlm.yaml"))
    assert "parses, 1 generation rows" in line
    assert "cannot be audited" in line


def test_a_row_without_a_prompt_is_refused():
    row = good_row()
    del row["prompt"]
    with pytest.raises(ResultsError, match="missing 'prompt'"):
        check_generation_row(row, "results[0]")


def test_a_row_without_a_hash_is_refused():
    row = good_row(prompt_sha256="")
    with pytest.raises(ResultsError, match="missing 'prompt_sha256'"):
        check_generation_row(row, "results[0]")


def test_a_row_whose_hash_disagrees_with_its_prompt_is_refused():
    row = good_row(prompt_sha256=sha256_text("something else"))
    with pytest.raises(ResultsError, match="hashes to"):
        check_generation_row(row, "results[0]")


def test_a_good_row_passes_and_errors_are_not_generation_rows():
    check_generation_rows({"results": [good_row()]})
    # a row that generated nothing needs no prompt
    doc = {"results": [{"id": "bad", "backend": "hf", "error": "RuntimeError('x')"}]}
    assert generation_rows(doc) == []
    check_generation_rows(doc)


def test_generation_rows_is_the_rows_with_a_speed_block():
    doc = {"results": [good_row(), {"id": "e", "error": "x"}, good_row()]}
    assert [where for where, _ in generation_rows(doc)] == [
        "results[0]", "results[2]"]


def test_the_contract_keys_are_the_two_the_issue_names():
    assert GENERATION_ROW_KEYS == ("prompt", "prompt_sha256")


def test_a_run_refuses_to_write_a_row_without_its_prompt(tmp_path, monkeypatch):
    run_module = importlib.import_module("bench.run")
    cfg = tmp_path / "config.yaml"
    cfg.write_text(yaml.safe_dump({
        "common": {"prompt_len": 8, "out_len": 8, "runs": 1, "batch": 1,
                   "warmup": 0, "seed": 0, "dtype": "float32"},
        "models": [{"id": "ok", "backend": "hf"}],
    }))
    monkeypatch.setattr(run_module, "run_model",
                        lambda model, common: {"id": "ok", "speed": {}})
    monkeypatch.setattr(run_module, "_provenance", lambda path: {
        "git_sha": "abc", "config_sha256": "hash"})
    out_path = tmp_path / "results.yaml"
    with pytest.raises(ResultsError, match="cannot name and hash its prompt"):
        run_module.run(str(cfg), str(out_path))
    assert not out_path.exists()  # nothing unauditable was left on disk


def test_the_cli_reports_and_exits_nonzero_for_an_unauditable_file(capsys):
    code = results.main(["check", str(ROOT / "results_t4.yaml")])
    printed = capsys.readouterr().out
    assert code == 1
    assert "does not parse" in printed


def test_the_cli_exits_two_for_a_missing_path(capsys):
    code = results.main(["check", str(ROOT / "results_does_not_exist.yaml")])
    assert code == 2
    assert "no such file" in capsys.readouterr().out
