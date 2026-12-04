import pytest
import torch

from scripts import probe_kv_eviction
from scripts.d1_model import AttentionState, D1Cache, D1Config, D1LM, GDNState


@pytest.fixture
def tiny():
    torch.set_num_threads(1)
    return D1Config(d_model=16, n_layers=4, attention_every=4, query_heads=2, kv_heads=1,
                    head_dim=8, ffn_hidden=32, gdn_heads=2, gdn_key_dim=4, gdn_value_dim=8,
                    conv_width=4, block_size=4)


def _fake_cache(positions, width=1):
    keys = torch.arange(positions, dtype=torch.float32).reshape(1, width, positions, 1)
    gdn = GDNState(torch.zeros(1, 2, 4, 8), (torch.zeros(1, 2, 3), torch.zeros(1, 2, 3)))
    return D1Cache((AttentionState(keys, -keys), gdn), positions), keys, gdn


def test_frozen_bar_is_the_approved_shortlist_bar():
    # research/approved-shortlist.md Track A #3. Frozen before any run.
    assert probe_kv_eviction.SINKS == 4
    assert probe_kv_eviction.WINDOW == 128
    assert probe_kv_eviction.FAIL_BELOW_TOP1_PARITY == 0.90
    assert probe_kv_eviction.CONTEXT == 1024


def test_eviction_keeps_sinks_and_window_and_passes_gdn_state_through():
    cache, keys, gdn = _fake_cache(300)
    evicted = probe_kv_eviction.evict_attention_cache(cache)
    assert evicted is not None
    assert evicted.tokens == 300  # position accounting is not what eviction drops
    assert evicted.layers[1] is gdn
    state = evicted.layers[0]
    assert isinstance(state, AttentionState)
    assert state.keys.shape[2] == probe_kv_eviction.SINKS + probe_kv_eviction.WINDOW
    torch.testing.assert_close(state.keys, torch.cat((keys[:, :, :4], keys[:, :, -128:]), dim=2),
                               rtol=0, atol=0)
    torch.testing.assert_close(state.values, state.keys.neg(), rtol=0, atol=0)
    again = probe_kv_eviction.evict_attention_cache(evicted)
    assert again is not None
    torch.testing.assert_close(again.layers[0].keys, state.keys, rtol=0, atol=0)


def test_eviction_is_identity_while_the_context_fits():
    cache, keys, _ = _fake_cache(132)
    assert probe_kv_eviction.evict_attention_cache(cache).layers[0].keys is keys
    assert probe_kv_eviction.evict_attention_cache(None) is None


def test_verdict_uses_only_the_frozen_top1_bar():
    assert probe_kv_eviction.verdict(1.0) == 'PASS'
    assert probe_kv_eviction.verdict(0.90) == 'PASS'
    assert probe_kv_eviction.verdict(0.8999) == 'FAIL'
    assert probe_kv_eviction.verdict(0.0) == 'FAIL'


def test_teacher_forced_forward_is_bit_identical_without_eviction(tiny):
    torch.manual_seed(3)
    model = D1LM(64, 16, tiny).eval()
    tokens = torch.randint(5, 64, (1, 16))
    with torch.no_grad():
        full, _ = probe_kv_eviction.teacher_forced(model, tokens, evict=False)
        noop, _ = probe_kv_eviction.teacher_forced(model, tokens, evict=True, window=16)
        evicted, cache = probe_kv_eviction.teacher_forced(model, tokens, evict=True, window=4, sinks=1)
    assert torch.equal(full, noop)
    assert probe_kv_eviction.top1_parity(full, noop) == 1.0
    assert cache is not None and cache.tokens == 16
    state = cache.layers[3]
    assert isinstance(state, AttentionState)
    assert state.keys.shape[2] == 1 + 4 + tiny.block_size
    assert evicted.shape == full.shape


def test_probe_report_applies_the_frozen_bar(monkeypatch, tiny):
    torch.set_num_threads(1)

    def build(_seed, _context):
        torch.manual_seed(0)
        return D1LM(32000, 80, tiny).eval()

    monkeypatch.setattr(probe_kv_eviction, 'build_model', build)
    monkeypatch.setattr(probe_kv_eviction, 'CONTEXT', 64)
    monkeypatch.setattr(probe_kv_eviction, 'GREEDY_TOKENS', 16)
    monkeypatch.setattr(probe_kv_eviction, 'WINDOW', 8)
    monkeypatch.setattr(probe_kv_eviction, 'SINKS', 2)
    report = probe_kv_eviction.probe()
    assert report['status'] in {'PASS', 'FAIL'}
    assert report['status'] == probe_kv_eviction.verdict(report['measured']['top1_parity'])
    assert report['measured']['positions'] == 64
    assert report['instrument_check']['identical_without_eviction'] is True
    assert report['instrument_check']['parity_without_eviction'] == 1.0
    assert report['frozen_bar']['fail_below'] == 0.90
    assert report['measured']['cache_bytes_evicted'] < report['measured']['cache_bytes_full']
