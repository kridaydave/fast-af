"""A probe must leave torch's grad mode exactly as it found it.

The merged probes called `torch.set_grad_enabled(False)` as a bare statement, so
every test that ran after a probe in the same process saw grad off and failed at
`.backward()` with "element 0 of tensors does not require grad" — the 19 failures
in tests/test_train_diffusion.py at fd0bfac.
"""
import pytest
import torch

from scripts import probe_cached_mask_skip, probe_kv_eviction
from scripts.d1_model import D1Config, D1LM

MODULES = (probe_kv_eviction, probe_cached_mask_skip)


@pytest.fixture
def tiny():
    torch.set_num_threads(1)
    return D1Config(d_model=16, n_layers=4, attention_every=4, query_heads=2, kv_heads=1,
                    head_dim=8, ffn_hidden=32, gdn_heads=2, gdn_key_dim=4, gdn_value_dim=8,
                    conv_width=4, block_size=4)


def _shrink(monkeypatch, module, tiny):
    """Point a probe at a tiny model and a single short prompt, so this file is seconds."""

    def build(_seed, _context):
        torch.manual_seed(0)
        return D1LM(32000, 8, tiny)

    if module is probe_kv_eviction:
        # The eviction probe builds a model of CONTEXT + GREEDY_TOKENS positions.
        monkeypatch.setattr(module, 'CONTEXT', 4)
        monkeypatch.setattr(module, 'build_model', build)
        monkeypatch.setattr(module, 'GREEDY_TOKENS', 4)
    else:
        monkeypatch.setattr(module, 'CONTEXT', 8)
        monkeypatch.setattr(module, 'build_probe_model', build)
        monkeypatch.setattr(module, 'PROMPT_TOKENS', 4)
        monkeypatch.setattr(module, 'GENERATED_TOKENS', 4)
        monkeypatch.setattr(module, 'TOKENS_COMPARED', 4)
        monkeypatch.setattr(module, 'PROMPTS', 1)


@pytest.mark.parametrize('module', MODULES, ids=lambda m: m.__name__.rsplit('.', 1)[-1])
def test_probe_restores_grad_mode_and_a_fresh_graph(monkeypatch, tiny, module):
    _shrink(monkeypatch, module, tiny)
    assert torch.is_grad_enabled()
    report = module.probe()
    assert report['status'] in {'PASS', 'FAIL'}
    assert torch.is_grad_enabled(), 'the probe left grad disabled for its caller'
    parameter = torch.ones(2, requires_grad=True)
    assert (parameter * 2).grad_fn is not None, 'a fresh op lost its grad_fn'


@pytest.mark.parametrize('module', MODULES, ids=lambda m: m.__name__.rsplit('.', 1)[-1])
def test_probe_preserves_a_disabled_caller(monkeypatch, tiny, module):
    _shrink(monkeypatch, module, tiny)
    with torch.set_grad_enabled(False):
        module.probe()
        assert not torch.is_grad_enabled()
    assert torch.is_grad_enabled()


@pytest.mark.parametrize('module', MODULES, ids=lambda m: m.__name__.rsplit('.', 1)[-1])
def test_backward_still_reaches_every_parameter_after_a_probe(monkeypatch, tiny, module):
    # The exact failure mode: "element 0 of tensors does not require grad" at .backward().
    _shrink(monkeypatch, module, tiny)
    module.probe()
    model = D1LM(32000, 8, tiny)
    tokens = torch.randint(5, 32000, (1, 8))
    loss = model(tokens).float().square().mean()
    loss.backward()
    for name, parameter in model.named_parameters():
        assert parameter.grad is not None, name
        assert bool(torch.isfinite(parameter.grad).all()), name


def _call_probe_inside_a_region(module, enabled):
    """Call a probe inside a grad region and report the flag at its boundaries."""
    with torch.set_grad_enabled(enabled):
        before = torch.is_grad_enabled()
        module.probe()
        inside = torch.is_grad_enabled()
    return before, inside, torch.is_grad_enabled()


@pytest.mark.parametrize('module', MODULES, ids=lambda m: m.__name__.rsplit('.', 1)[-1])
@pytest.mark.parametrize('enabled', (True, False), ids=('grad-on', 'grad-off'))
def test_the_probe_leaves_the_callers_grad_flag_unchanged(monkeypatch, tiny, module, enabled):
    # The invariant a future probe breaks: whatever the caller had, it still has
    # after the probe, inside the caller's own region and after it closes. A probe
    # that re-enables grad on the way out fails the grad-off case; one that leaves
    # it off fails the grad-on case. Both are the recorded defect, from either side.
    _shrink(monkeypatch, module, tiny)
    before, inside, after = _call_probe_inside_a_region(module, enabled)
    assert before is enabled
    assert inside is enabled, 'the probe changed grad mode inside its caller region'
    assert after is True, 'the probe left the process disabled after its caller region closed'


@pytest.mark.parametrize('module', MODULES, ids=lambda m: m.__name__.rsplit('.', 1)[-1])
def test_a_backward_after_a_probe_in_a_no_grad_region_still_reaches_parameters(
        monkeypatch, module, tiny):
    # The failing suite order, exactly: a probe runs while grad is off, then a
    # training step in the same process must still build a graph and backprop.
    _shrink(monkeypatch, module, tiny)
    with torch.no_grad():
        module.probe()
    model = D1LM(32000, 8, tiny)
    loss = model(torch.randint(5, 32000, (1, 8))).float().square().mean()
    assert loss.grad_fn is not None, 'the loss lost its graph after a probe in a no_grad region'
    loss.backward()
    for name, parameter in model.named_parameters():
        assert parameter.grad is not None, name
        assert bool(torch.isfinite(parameter.grad).all()), name
