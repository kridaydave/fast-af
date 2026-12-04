"""Results-record contract: parse-or-name-the-line, and every generation row
carries its prompt and the prompt's sha256.

Two defects made every historical row unauditable. `results_t4.yaml` does not
load under a YAML parser at all: a one-line `- Not run: …` list item whose
plain scalar continues on the next indented line is not valid YAML, so the
scanner demands a key it never finds. And no roster row stores the prompt text
or a hash of it, so a recorded `sample_text` cannot be tied to the prompt that
produced it — the row reports 1,024 tokens emitted while the sample is a
206-character prefix, and re-deriving the prompt means re-running
`fit_prompt()`.

This module is the forward-only fix. Recorded files are read and never
rewritten; the numbers in them stay exactly as recorded. What changes is the
contract for rows written from now on:

- A results document is YAML that parses. On failure the loader raises
  `ResultsError` naming ``file:line:column`` of the offending construct, the
  construct that opened it, and the line's text, so a person can go to the
  line instead of bisecting a 1,333-line file.
- A generation row (a row that carries a `speed` block) must carry `prompt`
  and `prompt_sha256`. `check_generation_row()` refuses one that does not, and
  `bench/run.py` calls it before every write, so a run cannot persist a row it
  could not later audit.
- A run that merely errored carries no `speed` block and needs no prompt: it
  generated nothing. Those rows are reported as `error` and are not counted as
  unauditable.

`check_file()` and `scripts/check_results.py check <paths>` report, per file,
whether it parses and how many generation rows name their prompt. Exit code is
0 when every row is auditable, 1 when any row cannot be, and 2 when a path
cannot be read — so the caveat in `docs/RESULTS_SCHEMA.md` is reproducible by a
command, not asserted in prose.
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import yaml

SCHEMA = "results-row/v1"
GENERATION_ROW_KEYS = ("prompt", "prompt_sha256")


class ResultsError(ValueError):
    """A results document that cannot be audited, with the reason named."""


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _line(source: str, index: int) -> str:
    lines = source.splitlines()
    if 0 <= index < len(lines):
        return lines[index].strip()
    return ""


def _hint(source: str, error: yaml.YAMLError) -> str:
    mark = error.problem_mark
    problem = getattr(error, "problem", "") or "unparsable YAML"
    if mark is not None and problem == "could not find expected ':'":
        line = _line(source, mark.line)
        if line and ":" not in line:
            context = getattr(error, "context_mark", None)
            opened = (_line(source, context.line) if context is not None
                      else "")
            return (
                "a plain scalar that continues on an indented line after a "
                "one-line `- key: value` list item is not valid YAML and the "
                "scanner looks for a key that never comes"
                + (f"; the item opened as {opened!r}" if opened else ""))
    return problem


def load_results(path: str | Path) -> dict:
    """Parse a results document, or raise with file:line:column of the fault."""
    path = Path(path)
    try:
        source = path.read_text()
    except OSError as error:
        raise ResultsError(f"{path}: cannot read ({error})") from error
    try:
        doc = yaml.safe_load(source)
    except yaml.YAMLError as error:
        mark = error.problem_mark
        if mark is None:  # pragma: no cover - a mark-less YAMLError
            raise ResultsError(f"{path}: unparsable YAML: {error}") from error
        context = getattr(error, "context_mark", None)
        opened = f" (opened at {path.name}:{context.line + 1}:{context.column + 1})" \
            if context is not None else ""
        raise ResultsError(
            f"{path}:{mark.line + 1}:{mark.column + 1}: "
            f"{getattr(error, 'context', '') or 'unparsable YAML'}: "
            f"{_hint(source, error)}{opened}; line reads "
            f"{_line(source, mark.line)!r}") from error
    if not isinstance(doc, dict):
        raise ResultsError(
            f"{path}: top level must be a mapping, got {type(doc).__name__}")
    return doc


def generation_rows(doc: dict) -> list[tuple[str, dict]]:
    """Return (where, row) for every row that actually generated tokens."""
    rows = doc.get("results")
    if rows is None:
        return []
    if not isinstance(rows, list):
        raise ResultsError("results must be a list of rows")
    return [(f"results[{index}]", row) for index, row in enumerate(rows)
            if isinstance(row, dict) and "speed" in row]


def check_generation_row(row: dict, where: str) -> None:
    """Refuse a generation row that does not name its prompt and hash it."""
    for key in GENERATION_ROW_KEYS:
        value = row.get(key)
        if not isinstance(value, str) or not value:
            raise ResultsError(
                f"{where}: generation row {row.get('id')!r} is missing {key!r}; "
                "a row that cannot name and hash its prompt cannot be audited "
                "later (see docs/RESULTS_SCHEMA.md)")
    if row["prompt_sha256"] != sha256_text(row["prompt"]):
        raise ResultsError(
            f"{where}: generation row {row.get('id')!r} has prompt_sha256 "
            f"{row['prompt_sha256'][:12]} but its prompt hashes to "
            f"{sha256_text(row['prompt'])[:12]}")


def check_generation_rows(doc: dict) -> None:
    for where, row in generation_rows(doc):
        check_generation_row(row, where)


def check_file(path: str | Path) -> dict:
    """Report whether one file parses and how many of its rows are auditable."""
    path = Path(path)
    report: dict = {"path": str(path), "parsed": False, "error": None,
                    "rows": 0, "error_rows": 0, "auditable": 0,
                    "unauditable": []}
    try:
        doc = load_results(path)
    except ResultsError as error:
        report["error"] = str(error)
        return report
    report["parsed"] = True
    raw_rows = doc.get("results") or []
    report["error_rows"] = sum(1 for row in raw_rows
                               if isinstance(row, dict) and "error" in row
                               and "speed" not in row)
    for where, row in generation_rows(doc):
        report["rows"] += 1
        try:
            check_generation_row(row, where)
        except ResultsError as error:
            report["unauditable"].append(str(error))
        else:
            report["auditable"] += 1
    return report


def summary_line(report: dict) -> str:
    name = Path(report["path"]).name
    if not report["parsed"]:
        return f"{name}: does not parse - {report['error']}"
    state = ("all rows auditable" if report["rows"] == report["auditable"]
             else f"{report['rows'] - report['auditable']} of {report['rows']} "
                  "generation rows cannot be audited")
    return (f"{name}: parses, {report['rows']} generation rows "
            f"({report['error_rows']} error rows), {state}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    check = sub.add_parser("check", help="check results documents")
    check.add_argument("paths", nargs="+")
    args = parser.parse_args(argv)
    worst = 0
    for item in args.paths:
        path = Path(item)
        if not path.is_file():
            print(f"{item}: no such file", flush=True)
            worst = max(worst, 2)
            continue
        report = check_file(path)
        print(summary_line(report), flush=True)
        for broken in report["unauditable"]:
            print(f"  {broken}", flush=True)
        if not report["parsed"]:
            worst = max(worst, 1)
        elif report["auditable"] != report["rows"]:
            worst = max(worst, 1)
    return worst


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
