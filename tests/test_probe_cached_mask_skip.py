import pytest
import torch

from scripts import probe_cached_mask_skip
from scripts.d1_model import D1Config, D1LM


@pytest.fixture
def tiny():
    torch.set_num_threads(1)
    return D1Config(d_model=16, n_layers=4, attention_every=4, query_heads=2, kv_heads=1,
                    head_dim=8, ffn_hidden=32, gdn_heads=2, gdn_key_dim=4, gdn_value_dim=8,
                    conv_width=4, block_size=4)


def test_frozen_bar_is_the_approved_shortlist_bar():
    # research/approved-shortlist.md Track A #1. Frozen before any run.
    assert probe_cached_mask_skip.MAX_TOKEN_MISMATCHES == 0
    assert probe_cached_mask_skip.MIN_FORWARD_REDUCTION == 0.15
    assert probe_cached_mask_skip.TOKENS_COMPARED == 8192
    assert probe_cached_mask_skip.STEPS == 8


def test_verdict_needs_zero_mismatches_and_the_forward_cut():
    assert probe_cached_mask_skip.verdict(0, 0.15) == 'PASS'
    assert probe_cached_mask_skip.verdict(0, 0.1499) == 'FAIL'
    assert probe_cached_mask_skip.verdict(1, 0.90) == 'FAIL'


def test_reference_decoder_reproduces_d1lm_generate(tiny):
    torch.manual_seed(11)
    model = D1LM(64, 32, tiny).eval()
    prefix = torch.randint(5, 64, (1, 8))
    expected = model.generate(prefix, 8, steps=3)
    with torch.no_grad():
        actual = probe_cached_mask_skip.decode(model.forward_block, prefix, tiny.block_size, 8, 3)
    assert torch.equal(actual['tokens'], expected['tokens'])
    assert actual['passes'] == expected['passes']
    assert actual['prefill_passes'] == expected['prefill_passes']
    assert actual['denoise_rounds'] == expected['denoise_passes']
    assert actual['commit_passes'] == expected['commit_passes']


def test_skip_is_lossless_and_fires_when_predictions_repeat():
    def stable_forward(tokens, cache):
        # Logits depend only on position, never on the round: predictions repeat.
        logits = torch.zeros(tokens.shape[0], tokens.shape[1], 8)
        logits[..., 5] = 10.0 - tokens.shape[1]
        logits[..., 6] = 1.0
        return logits, cache

    prompt = torch.randint(5, 8, (1, 4))
    reference = probe_cached_mask_skip.decode(stable_forward, prompt, 4, 8, steps=4)
    variant = probe_cached_mask_skip.decode(stable_forward, prompt, 4, 8, steps=4, skip=True)
    assert torch.equal(reference['tokens'], variant['tokens'])
    assert variant['skip_events'] > 0
    assert variant['rounds_skipped'] == reference['passes'] - variant['passes']
    assert probe_cached_mask_skip.forward_reduction(
        reference['passes'], variant['passes']) >= probe_cached_mask_skip.MIN_FORWARD_REDUCTION


def test_skip_never_changes_tokens_when_the_rule_does_not_fire():
    calls = {'count': 0}

    def shifting_forward(tokens, cache):
        calls['count'] += 1
        logits = torch.zeros(tokens.shape[0], tokens.shape[1], 8)
        logits[..., 5 + calls['count'] % 3] = 10.0
        return logits, cache

    prompt = torch.randint(5, 8, (1, 4))
    reference = probe_cached_mask_skip.decode(shifting_forward, prompt, 4, 8, steps=4)
    calls['count'] = 0
    variant = probe_cached_mask_skip.decode(shifting_forward, prompt, 4, 8, steps=4, skip=True)
    assert variant['skip_events'] == 0
    assert variant['passes'] == reference['passes']
    assert torch.equal(reference['tokens'], variant['tokens'])


def test_probe_report_applies_the_frozen_bar(monkeypatch, tiny):
    torch.set_num_threads(1)

    def build(_seed, _context):
        torch.manual_seed(0)
        return D1LM(32000, 32, tiny).eval()

    monkeypatch.setattr(probe_cached_mask_skip, 'build_probe_model', build)
    monkeypatch.setattr(probe_cached_mask_skip, 'PROMPT_TOKENS', 4)
    monkeypatch.setattr(probe_cached_mask_skip, 'GENERATED_TOKENS', 8)
    monkeypatch.setattr(probe_cached_mask_skip, 'TOKENS_COMPARED', 16)
    monkeypatch.setattr(probe_cached_mask_skip, 'PROMPTS', 2)
    monkeypatch.setattr(probe_cached_mask_skip, 'CONTEXT', 12)
    report = probe_cached_mask_skip.probe()
    assert report['status'] in {'PASS', 'FAIL'}
    assert report['status'] == probe_cached_mask_skip.verdict(
        report['measured']['token_mismatches'], report['measured']['forward_reduction'])
    assert report['measured']['tokens_compared'] == 16
    assert len(report['per_prompt']) == 2
    assert report['measured']['reference_passes'] > report['measured']['variant_passes']
