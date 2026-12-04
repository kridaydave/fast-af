import json

import pytest

from scripts import collect_track_a_results


def _report(name, status='PASS', model=None):
    config = {'d_model': 320, 'n_layers': 8, 'block_size': 32, 'vocab_size': 32000,
              'context': 1024, 'seed': 0, 'batch': 1}
    if model is not None:
        config = {**config, 'model': model, 'steps': 8, 'prompts': 8,
                  'prompt_tokens': 128, 'generated_tokens_per_prompt': 1024,
                  'decoder': 'fixed-length greedy confidence decode (D1LM.generate)'}
    ids = {'kv-eviction': 'track-a-3-kv-eviction',
           'cached-mask-skip': 'track-a-1-cached-mask-skip'}
    report = {'id': ids[name], 'status': status,
              'frozen_bar': {'metric': 'frozen'}, 'measured': {'value': 0.5},
              'config': config, 'scope': 'CPU only', 'elapsed_seconds': 1.5,
              'provenance': {'git_commit': 'abc1234', 'device': 'cpu',
                             'dtype': 'float32', 'torch': '2.15.0+cpu', 'python': '3.14.8'},
              'frozen_source_sha256': {'probe.py': 'deadbeef'}}
    if name == 'cached-mask-skip':
        report['measured'].update(tokens_compared=8192, token_mismatches=0,
                                  reference_passes=2000, variant_passes=1500,
                                  forward_reduction=0.25)
        report['per_prompt'] = [{'reference_ms': 1000.0, 'variant_ms': 800.0}] * 4
    return report


def _write(directory, name, report):
    (directory / f'{name}.json').write_text(json.dumps(report))


def test_collect_carries_bars_beside_numbers_and_keeps_both_commits(tmp_path):
    _write(tmp_path, 'kv-eviction', _report('kv-eviction'))
    _write(tmp_path, 'cached-mask-skip', _report('cached-mask-skip', model={'d_model': 160}))
    out = collect_track_a_results.collect(tmp_path)
    assert [row['id'] for row in out['results']] == ['track-a-3-kv-eviction',
                                                     'track-a-1-cached-mask-skip']
    for row in out['results']:
        assert row['probe']['frozen_bar'] == {'metric': 'frozen'}
        assert row['probe']['measured']['value'] == 0.5
    eviction, skip = out['results']
    assert eviction['speed'] is None  # parity probe: no timed decode, no TPS row
    assert eviction['config']['d_model'] == 320
    # The decode probe states its own model, not the family's wider one.
    assert skip['config']['d_model'] == 160 and skip['config']['steps'] == 8
    assert skip['speed']['median_tps'] == pytest.approx(1280.0)
    assert out['provenance']['probe_git_commit'] == 'abc1234'
    assert out['common']['out_len'] == 1024 and out['common']['batch'] == 1


@pytest.mark.parametrize('missing,error', [('status', 'no PASS/FAIL'), ('frozen_bar', 'missing')])
def test_collect_refuses_an_unverdictable_probe(tmp_path, missing, error):
    broken = _report('kv-eviction')
    del broken[missing]
    _write(tmp_path, 'kv-eviction', broken)
    _write(tmp_path, 'cached-mask-skip', _report('cached-mask-skip'))
    with pytest.raises(ValueError, match=error):
        collect_track_a_results.collect(tmp_path)


def test_collect_writes_the_results_file(tmp_path):
    _write(tmp_path, 'kv-eviction', _report('kv-eviction'))
    _write(tmp_path, 'cached-mask-skip', _report('cached-mask-skip', model={'d_model': 160}))
    out = tmp_path / 'results.yaml'
    assert collect_track_a_results.main(['--dir', str(tmp_path), '--out', str(out)]) == 0
    import yaml
    data = yaml.safe_load(out.read_text())
    assert set(data) == {'elapsed_seconds', 'provenance', 'common', 'results', 'notes'}
    assert data['results'][1]['probe']['status'] == 'PASS'
