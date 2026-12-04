"""Degeneration metrics for decode-policy audits.

Every number this module returns is a plain function of one generated
completion (and, for code prompts, the prefix it continued). Nothing here
loads a model, so the metrics can be tested on constructed strings and the
same code runs unchanged on CPU or on a Colab T4.

Definitions are frozen (they are pre-registered in `docs/DECODE_POLICY.md`
before any model output was inspected). Changing one changes every audit row
that carries it, so a change here needs a new prompt/metric set id:

- ``distinct_1``: unique generated token ids / generated tokens.
- ``distinct_2``: unique adjacent token pairs / adjacent pairs.
- ``rep4``: 1 - unique 4-grams / 4-grams over generated token ids. The
  hillclimb note's anchor: a repeating sampler sits near 1.0, coherent text
  below 0.10.
- ``max_token_run``: longest run of one repeated token id.
- ``max_char_run``: longest run of one repeated character in the raw text.
- ``soup_char_frac``: share of characters drawn from ``SOUP_CHARS``
  (``( ) [ ] { } = ;``) in the raw continuation. The quality fix-plan
  defined this at token level over the same member set; character level is
  used here so the metric depends only on the text and is identical under
  every tokenizer. Denominator is every character of the continuation,
  whitespace included, so a long newline run dilutes it rather than hiding.
- ``delimiter``: a naive character scan of the *assembled program*
  (prompt text + continuation). Strings and comments are not stripped, so a
  bracket inside a string counts; that is a stated limitation, not a bug.
  ``balanced`` is True only when no closer appears without its matching
  opener and no opener is left open at the end.
- ``parse_ok``: ``ast.parse(prompt + continuation)`` succeeds. Code prompts
  only; prose cases record ``None`` and are never counted as passes.

Verdict bars come from the quality fix-plan's anchors, not from a result
seen in this audit: ``rep4 >= 0.90`` or ``soup_char_frac >= 0.30`` is a
degenerate cell, ``rep4 <= 0.10`` and ``soup_char_frac <= 0.15`` is a
coherent one. They apply to code cases, which is what those anchors were
measured on.
"""
from __future__ import annotations

import ast
from collections import Counter

SOUP_CHARS = frozenset("()[]{}=;")
_OPEN_TO_CLOSE = {"(": ")", "[": "]", "{": "}"}
_CLOSE_TO_OPEN = {close: open_ for open_, close in _OPEN_TO_CLOSE.items()}

BARS = {
    "rep4_degenerate": 0.90,
    "soup_degenerate": 0.30,
    "rep4_coherent": 0.10,
    "soup_coherent": 0.15,
}

VERDICTS = ("degenerate", "coherent", "between")


def _ratio(numerator: int, denominator: int) -> float | None:
    if denominator <= 0:
        return None
    return round(numerator / denominator, 6)


def distinct_ratio(token_ids: list[int], n: int) -> float | None:
    """Unique n-grams / n-grams. ``distinct_1`` uses n=1, ``distinct_2`` n=2."""
    if n < 1:
        raise ValueError(f"n-gram size must be >= 1, got {n}")
    total = len(token_ids) - n + 1
    return _ratio(len({tuple(token_ids[i:i + n]) for i in range(total)}), total)


def repeated_ngram_rate(token_ids: list[int], n: int = 4) -> float | None:
    """1 - unique n-grams / n-grams: the share of n-grams that repeat."""
    ratio = distinct_ratio(token_ids, n)
    return None if ratio is None else round(1.0 - ratio, 6)


def longest_run(values: list) -> int:
    best = 0
    current = 0
    previous = object()
    for value in values:
        current = current + 1 if value == previous else 1
        previous = value
        best = max(best, current)
    return best


def soup_char_fraction(text: str) -> float | None:
    if not text:
        return None
    return _ratio(sum(1 for char in text if char in SOUP_CHARS), len(text))


def delimiter_scan(text: str) -> dict:
    """Naive bracket balance over ``text``; see the module docstring."""
    stack: list[tuple[str, int]] = []
    negative_at: int | None = None
    mismatch_at: int | None = None
    for index, char in enumerate(text):
        if char in _OPEN_TO_CLOSE:
            stack.append((char, index))
        elif char in _CLOSE_TO_OPEN:
            if not stack:
                negative_at = index if negative_at is None else negative_at
            elif stack[-1][0] != _CLOSE_TO_OPEN[char]:
                mismatch_at = index if mismatch_at is None else mismatch_at
            else:
                stack.pop()
    return {
        "balanced": negative_at is None and mismatch_at is None and not stack,
        "final_depth": len(stack),
        "unclosed_at": stack[0][1] if stack else None,
        "closer_without_opener_at": negative_at,
        "mismatched_closer_at": mismatch_at,
    }


def measure_case(kind: str, prompt_text: str, continuation: str,
                 token_ids: list[int]) -> dict:
    """Metrics for one (prompt, completion) pair. ``kind`` is code or prose."""
    if kind not in ("code", "prose"):
        raise ValueError(f"kind must be 'code' or 'prose', got {kind!r}")
    metrics: dict = {
        "tokens": len(token_ids),
        "distinct_1": distinct_ratio(token_ids, 1),
        "distinct_2": distinct_ratio(token_ids, 2),
        "rep4": repeated_ngram_rate(token_ids, 4),
        "max_token_run": longest_run(list(token_ids)),
        "max_char_run": longest_run(list(continuation)),
        "soup_char_frac": soup_char_fraction(continuation),
    }
    if kind == "code":
        assembled = prompt_text + continuation
        scan = delimiter_scan(assembled)
        metrics["delimiter"] = scan
        try:
            ast.parse(assembled)
        except (SyntaxError, ValueError):
            metrics["parse_ok"] = False
        else:
            metrics["parse_ok"] = True
        metrics["verdict"] = verdict(metrics)
    else:
        metrics["delimiter"] = None
        metrics["parse_ok"] = None
        metrics["verdict"] = None
    return metrics


def verdict(metrics: dict) -> str:
    """Pre-registered cell verdict; see the module docstring for the bars."""
    rep4 = metrics.get("rep4")
    soup = metrics.get("soup_char_frac")
    degenerate = ((rep4 is not None and rep4 >= BARS["rep4_degenerate"])
                  or (soup is not None and soup >= BARS["soup_degenerate"]))
    if degenerate:
        return "degenerate"
    coherent = ((rep4 is not None and rep4 <= BARS["rep4_coherent"])
                and (soup is not None and soup <= BARS["soup_coherent"]))
    return "coherent" if coherent else "between"


def _mean(values: list) -> float | None:
    present = [value for value in values if value is not None]
    if not present:
        return None
    return round(sum(present) / len(present), 6)


def _summarise(cases: list[dict]) -> dict:
    metrics = [case["metrics"] for case in cases]
    return {
        "n": len(cases),
        "distinct_1": _mean([m["distinct_1"] for m in metrics]),
        "distinct_2": _mean([m["distinct_2"] for m in metrics]),
        "rep4": _mean([m["rep4"] for m in metrics]),
        "soup_char_frac": _mean([m["soup_char_frac"] for m in metrics]),
        "max_token_run": _mean([m["max_token_run"] for m in metrics]),
        "max_char_run": _mean([m["max_char_run"] for m in metrics]),
    }


def aggregate(cases: list[dict]) -> dict:
    """Roll per-case metrics up for one (model, policy) arm.

    Means keep every case, ``None`` excluded. Parse and delimiter rates are
    reported over code cases only, with the denominator stated next to the
    count so a prose-only arm cannot look like a code result.
    """
    code = [case for case in cases
            if case["kind"] == "code"]
    prose = [case for case in cases
             if case["kind"] == "prose"]
    code_metrics = [case["metrics"] for case in code]
    verdicts = Counter(metrics["verdict"] for metrics in code_metrics)
    parse_passes = sum(1 for metrics in code_metrics if metrics["parse_ok"])
    balanced = sum(1 for metrics in code_metrics
                   if metrics["delimiter"] and metrics["delimiter"]["balanced"])
    tokens = sum(case["tokens_emitted"] for case in cases)
    passes = sum(case.get("passes") or 0 for case in cases)
    return {
        "n_cases": len(cases),
        "n_code": len(code),
        "n_prose": len(prose),
        "tokens_emitted": tokens,
        "passes": passes,
        "tokens_per_pass": (round(tokens / passes, 4) if passes else None),
        "fallback_commits": sum(case.get("fallback_commits") or 0
                                for case in cases),
        "all": _summarise(cases),
        "code": _summarise(code),
        "prose": _summarise(prose),
        "code_parse_ok": f"{parse_passes}/{len(code)}",
        "code_delimiter_balanced": f"{balanced}/{len(code)}",
        "code_verdicts": {name: verdicts.get(name, 0) for name in VERDICTS},
    }
