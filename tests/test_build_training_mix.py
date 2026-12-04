import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scripts.prepare_corpus import filehash,write_manifest
from scripts.train_tokenizer import train
from scripts.build_training_mix import build


def fixture(tmp_path,buckets=('web','math'),documents=4,evidence=False):
    data=tmp_path/'prepared';data.mkdir()
    for split in ('train','validation'):
        rows=[{'text':f'{split} {bucket} document {i} '+('some ordinary Unicode λ text ' * 4),'bucket':bucket,'source':{'fixture':True}} for bucket in buckets for i in range(documents)]
        (data/f'{split}.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    meta={'schema':'prepared-corpus/v1','smoke_only':False,'benchmarks':{'human_eval':{'records':164},'mbpp':{'records':974}},'outputs':{s:{'sha256':filehash(data/f'{s}.jsonl')} for s in ('train','validation')}}
    if evidence:
        raw=tmp_path/'raw';raw.mkdir()
        (raw/'SOURCE_README.md').write_text('card\n')
        write_manifest(raw/'export.json',{'schema':'source-export/v1',
                                         'source':{'bucket':'web'},
                                         'source_card_sha256':filehash(raw/'SOURCE_README.md')})
        meta['sources']=[{'bucket':'web','export_manifest':'raw/export.json',
                          'export_manifest_sha256':filehash(raw/'export.json')}]
    write_manifest(data/'manifest.json',meta)
    tokens=tmp_path/'tokenizer'
    train([data/'train.jsonl'],tokens,vocab_size=261,prepared=data/'manifest.json')
    return data,tokens


def test_exact_mixture_and_binary_hashes_and_reproducibility(tmp_path):
    data,tokens=fixture(tmp_path)
    for name in ('one','two'):
        build(data,tokens,tmp_path/name,train_tokens=337,validation_tokens=161,seq_len=8,shard_sequences=7)
    a=json.loads((tmp_path/'one/manifest.json').read_text())
    b=json.loads((tmp_path/'two/manifest.json').read_text())
    assert a==b
    assert not a['smoke_only'] and a['token_mix_enforced']
    assert a['mixture_weights']=={'web':7,'math':3} and a['mixture_buckets']==['math','web']
    assert a['token_mix']=={'web':.7,'math':.3}
    assert a['splits']['train']['tokens']==320
    for split in ('train','validation'):
        info=a['splits'][split]
        assert info['bucket_fractions']=={'web':.7,'math':.3}
        assert sum(info['bucket_tokens'].values())==info['tokens']
        for shard in info['shards']:
            path=tmp_path/'one'/shard['path']
            ids=np.fromfile(path,dtype='<u2')
            assert len(ids)==shard['tokens']
            assert filehash(path)==shard['sha256']
            assert not any(i in (0,2,3,4) for i in ids)
        assert not (tmp_path/'one/.pool').exists()


def test_the_v1_mixture_stays_buildable_by_name(tmp_path):
    # The v1 bundle is a frozen artifact: its 50/35/15 mixture must still build and
    # audit so its record can be reproduced, but it is not the default.
    from scripts.build_training_mix import V1_WEIGHTS
    from scripts.audit_training_data import audit
    data,tokens=fixture(tmp_path,buckets=('code','web','math'))
    bundle=tmp_path/'v1'
    build(data,tokens,bundle,train_tokens=320,validation_tokens=160,seq_len=8,
          weights=V1_WEIGHTS)
    manifest=json.loads((bundle/'manifest.json').read_text())
    assert manifest['mixture_weights']==V1_WEIGHTS
    assert manifest['splits']['train']['bucket_fractions']=={'code':.5,'web':.35,'math':.15}
    assert audit(bundle)['passed']


def test_a_bucket_the_mixture_does_not_weigh_is_refused(tmp_path):
    # The training-v1 corpus holds no code, and a corpus that still does cannot be
    # mixed under the two-bucket weights: the refusal names the bucket.
    data,tokens=fixture(tmp_path,buckets=('code','web','math'))
    with pytest.raises(ValueError,match="bucket 'code' carries no weight"):
        build(data,tokens,tmp_path/'out',train_tokens=160,validation_tokens=160,seq_len=8)
    assert not (tmp_path/'out').exists()


def test_insufficient_unique_tokens_never_repeats_or_publishes(tmp_path):
    data,tokens=fixture(tmp_path)
    with pytest.raises(ValueError,match='insufficient unique'):
        build(data,tokens,tmp_path/'out',train_tokens=100000,validation_tokens=160,seq_len=8)
    assert not (tmp_path/'out').exists()


def test_bundle_audit_rejects_modified_shard(tmp_path):
    from scripts.audit_training_data import audit
    data,tokens=fixture(tmp_path)
    build(data,tokens,tmp_path/'bundle',train_tokens=160,validation_tokens=160,seq_len=8)
    assert audit(tmp_path/'bundle')['passed']
    shard=next((tmp_path/'bundle').glob('train-*.bin'))
    contents=shard.read_bytes();shard.write_bytes(b'\0\0'+contents[2:])
    with pytest.raises(ValueError,match='shard hash'):
        audit(tmp_path/'bundle')


def test_feasibility_suite_is_held_out_of_every_packing_input(tmp_path):
    import shutil

    from scripts.prepare_corpus import feasibility_path, pack, prepare, refuse_feasibility

    assert feasibility_path("feasibility/v1/coherence.yaml")
    assert feasibility_path(Path("feasibility/v2/cases.yaml"))
    # A path that merely mentions the word is not the held-out directory.
    assert not feasibility_path("data/feasibility.jsonl")
    with pytest.raises(ValueError, match="held-out feasibility"):
        refuse_feasibility(Path("feasibility/v1/manifest.json"), "source 0")

    # A prepared corpus copied under feasibility/ never packs.
    data, tokens = fixture(tmp_path)
    shadow = tmp_path / "feasibility" / "prepared"
    shutil.copytree(data, shadow)
    with pytest.raises(ValueError, match="held-out feasibility"):
        build(shadow, tokens, tmp_path / "out", train_tokens=160,
              validation_tokens=160, seq_len=8)
    assert not (tmp_path / "out").exists()

    # Token packing refuses a feasibility input before it loads the tokenizer.
    args = SimpleNamespace(seq_len=8, tokenizer=tmp_path / "missing-tokenizer.json",
                           train=tmp_path / "feasibility/v1/coherence.yaml",
                           validation=tmp_path / "validation.jsonl",
                           output=tmp_path / "packed", prepared_manifest=None,
                           tokenizer_manifest=None)
    with pytest.raises(ValueError, match="held-out feasibility"):
        pack(args)

    # Source preparation refuses a benchmark entry inside feasibility/.
    (tmp_path / "feasibility/v1").mkdir(parents=True)
    case = tmp_path / "feasibility/v1/coherence.yaml"
    case.write_text("schema: feasibility-cases/v1\n")
    manifest = tmp_path / "sources.json"
    manifest.write_text(json.dumps({
        "schema": "source-config/v1",
        "benchmarks": {"human_eval": {"path": "feasibility/v1/coherence.yaml"}},
        "sources": [{"bucket": "web", "dataset_repo": "fixture/web", "revision": "0" * 40,
                      "license": "MIT", "source_file": "web.jsonl"}]}))
    with pytest.raises(ValueError, match="held-out feasibility"):
        prepare(manifest, tmp_path / "prepared-out", smoke=True)


def test_source_evidence_resolves_beside_the_prepared_corpus(tmp_path):
    # Source export paths are recorded relative to the source config beside the
    # prepared directory, so the build must not depend on the process's cwd.
    data,tokens=fixture(tmp_path,evidence=True)
    build(data,tokens,tmp_path/'bundle',train_tokens=160,validation_tokens=160,seq_len=8)
    manifest=json.loads((tmp_path/'bundle/manifest.json').read_text())
    raw=tmp_path/'raw'
    assert manifest['source_evidence']==[
        {'path':'source-provenance/0-web-export.json','sha256':filehash(raw/'export.json')},
        {'path':'source-provenance/0-web-README.md','sha256':filehash(raw/'SOURCE_README.md')}]
    assert filehash(tmp_path/'bundle/source-provenance/0-web-export.json')==filehash(raw/'export.json')
