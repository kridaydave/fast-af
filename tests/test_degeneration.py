"""Degeneration metrics on constructed strings with known answers.

Nothing here loads a model. The point is that a metric which cannot separate a
hand-built degenerate string from a hand-built clean one cannot be trusted on
a real generation, so the two anchors are fixed before any model runs.
"""
import pytest

from bench.degeneration import (BARS, aggregate, delimiter_scan, distinct_ratio,
                                longest_run, measure_case, repeated_ngram_rate,
                                soup_char_fraction, verdict)

# A known-degenerate completion: the shape results_t4.yaml records, a repeated
# bracket run.
SOUP = "if =(([[]]]]" + "]]]]]]" * 40

# A known-clean completion: varied tokens, balanced brackets.
CLEAN = ("\n    if rng.random() < mask_prob:\n"
         "        corrupted[index] = 0\n    return corrupted\n")

CLEAN_IDS = [10, 3956, 62, 4211, 11, 92, 763, 4211, 15, 92, 763, 12, 38]
SOUP_IDS = [13, 44] + [44] * 40


PROMPT = "def f(tokens, rng, mask_prob):\n"


def code_case(text, ids):
    return {"kind": "code", "metrics": measure_case("code", PROMPT, text, ids),
            "tokens_emitted": len(ids)}


def test_distinct_and_repeat_rates_match_hand_arithmetic():
    ids = [1, 2, 3, 1, 2, 3, 1, 2, 3]
    # 3 unique unigrams of 9 tokens
    assert distinct_ratio(ids, 1) == pytest.approx(3 / 9)
    # bigrams: (1,2),(2,3),(3,1) repeat three times each -> 3 of 8
    assert distinct_ratio(ids, 2) == pytest.approx(3 / 8)
    assert repeated_ngram_rate(ids, 4) == pytest.approx(1 - 3 / 6)


def test_distinct_is_none_when_no_ngram_exists():
    assert distinct_ratio([], 1) is None
    assert distinct_ratio([7], 2) is None
    assert repeated_ngram_rate([7, 7], 4) is None


def test_longest_run_counts_consecutive_equals():
    assert longest_run([1, 1, 1, 2, 1]) == 3
    assert longest_run([]) == 0
    assert longest_run(list("ab")) == 1


def test_soup_fraction_is_a_character_share():
    # 3 soup characters out of 5 characters total
    assert soup_char_fraction("(=;ab") == pytest.approx(0.6)
    assert soup_char_fraction("abcdefgh") == 0.0
    assert soup_char_fraction("") is None


def test_delimiter_scan_accepts_balanced_and_names_each_failure():
    assert delimiter_scan("def f(x):\n    return g(x)\n")["balanced"] is True
    unclosed = delimiter_scan("def f(x:\n")
    assert unclosed["balanced"] is False and unclosed["final_depth"] == 1
    assert unclosed["unclosed_at"] == 5
    extra = delimiter_scan("x = 1)\n")
    assert extra["balanced"] is False
    assert extra["closer_without_opener_at"] == 5
    mismatched = delimiter_scan("([)]")
    assert mismatched["balanced"] is False
    assert mismatched["mismatched_closer_at"] == 2


def test_degenerate_string_scores_degenerate_and_clean_string_coherent():
    soup = measure_case("code", PROMPT, SOUP, SOUP_IDS)
    assert soup["rep4"] >= BARS["rep4_degenerate"]
    assert soup["soup_char_frac"] >= BARS["soup_degenerate"]
    assert soup["verdict"] == "degenerate"
    clean = measure_case("code", PROMPT, CLEAN, CLEAN_IDS)
    assert clean["rep4"] <= BARS["rep4_coherent"]
    assert clean["soup_char_frac"] <= BARS["soup_coherent"]
    assert clean["parse_ok"] is True
    assert clean["verdict"] == "coherent"


def test_parse_ok_is_false_for_bracket_soup_and_null_for_prose():
    soup = measure_case("code", PROMPT, SOUP, SOUP_IDS)
    assert soup["parse_ok"] is False
    prose = measure_case("prose", "", "The trade-off is real.", [5, 6, 7])
    assert prose["parse_ok"] is None
    assert prose["delimiter"] is None
    assert prose["verdict"] is None


def test_verdict_sits_exactly_on_the_pre_registered_bars():
    assert verdict({"rep4": 0.90, "soup_char_frac": 0.01}) == "degenerate"
    assert verdict({"rep4": 0.89, "soup_char_frac": 0.30}) == "degenerate"
    assert verdict({"rep4": 0.10, "soup_char_frac": 0.15}) == "coherent"
    assert verdict({"rep4": 0.11, "soup_char_frac": 0.15}) == "between"
    assert verdict({"rep4": 0.10, "soup_char_frac": 0.16}) == "between"


def test_aggregate_counts_only_code_cases_for_parse_and_verdicts():
    cases = [code_case(SOUP, SOUP_IDS), code_case(CLEAN, CLEAN_IDS),
             {"kind": "prose", "tokens_emitted": 3,
              "metrics": measure_case("prose", "", "abc def", [1, 2, 3])}]
    rollup = aggregate(cases)
    assert rollup["n_cases"] == 3 and rollup["n_code"] == 2
    assert rollup["code_parse_ok"] == "1/2"
    # the soup's "]]]]" run closes brackets it never opened
    assert rollup["code_delimiter_balanced"] == "1/2"
    assert rollup["code_verdicts"] == {"degenerate": 1, "coherent": 1,
                                       "between": 0}
    # the all-cases mean is diluted by prose, the code mean is not
    assert rollup["all"]["soup_char_frac"] != rollup["code"]["soup_char_frac"]
    assert rollup["tokens_emitted"] == len(SOUP_IDS) + len(CLEAN_IDS) + 3
