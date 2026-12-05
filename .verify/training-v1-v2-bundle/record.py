#!/usr/bin/env python3
"""Record the v2 packed bundle built from the 768-entry tokenizer.

Every hash is recomputed from the files on disk; the token counts come from the
measurements the run wrote, so nothing here restates a number it did not read.
"""
import argparse
import hashlib
import json
from pathlib import Path


def filehash(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def unpinned(path):
    document = load(path)
    return document, document.pop('fingerprint', None)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--run-dir', default='artifacts/training-v1')
    p.add_argument('--corpus-record', default='.verify/training-v1-corpus/manifest.json')
    p.add_argument('--output', required=True)
    a = p.parse_args()
    run = Path(a.run_dir)

    bundle, bundle_fp = unpinned(run / 'final-v2-768/manifest.json')
    tokenizer, tokenizer_fp = unpinned(run / 'tokenizer-768/config/manifest.json')
    corpus_768 = {split: load(run / f'{split}-tokens-768.json') for split in ('train', 'validation')}
    corpus_32k = {split: load(run / f'{split}-tokens.json') for split in ('train', 'validation')}
    audit = load(run / 'final-v2-768/audit.json')

    per_token = {}
    for split in ('train', 'validation'):
        now, before = corpus_768[split], corpus_32k[split]
        bytes_total = sum(b['utf8_bytes'] for b in now['buckets'].values())
        bytes_32k = sum(b['utf8_bytes'] for b in before['buckets'].values())
        if bytes_total != bytes_32k:
            raise SystemExit(f'{split}: the two tokenizers measured different bytes')
        per_token[split] = {'utf8_bytes': bytes_total, 'tokens_768': now['total_tokens'],
                            'tokens_32k': before['total_tokens'],
                            'bytes_per_token_768': bytes_total / now['total_tokens'],
                            'bytes_per_token_32k': bytes_total / before['total_tokens']}

    splits = {}
    for split, info in bundle['splits'].items():
        cycle = sum(bundle['mixture_weights'].values())
        splits[split] = {
            'tokens': info['tokens'], 'sequences': info['sequences'],
            'bucket_tokens': info['bucket_tokens'],
            'bucket_sequences': {b: t // bundle['seq_len'] for b, t in info['bucket_tokens'].items()},
            'candidate_tokens': info['candidate_tokens'],
            'unused_candidate_tokens': info['unused_candidate_tokens'],
            'included_documents': info['included_documents'],
            'partially_used_documents': info['partially_used_documents'],
            'cycles': info['tokens'] // (cycle * bundle['seq_len']),
            'shards': [{'path': s['path'], 'sequences': s['sequences'], 'tokens': s['tokens'],
                        'sha256': filehash(run / 'final-v2-768' / s['path'])} for s in info['shards']],
        }

    record = {
        'schema': 'training-v1-v2-bundle-record/v1',
        'labels': {
            'token_counts': 'MEASURED by encoding every written document with the saved tokenizer',
            'bytes_per_token': 'MEASURED: UTF-8 bytes over encoded tokens on the written corpus',
            'packed': 'MEASURED by build_training_mix.py, copied from its manifest',
            'audit': 'MEASURED by audit_training_data.py over the full prepared candidate corpus',
        },
        'corpus_record': {'path': a.corpus_record, 'sha256': filehash(a.corpus_record),
                          'note': 'the 32k corpus remains the artifact of record; this sits beside it'},
        'tokenizer': {
            'path': 'artifacts/training-v1/tokenizer-768/tokenizer.json',
            'sha256': filehash(run / 'tokenizer-768/tokenizer.json'),
            'manifest_sha256': filehash(run / 'tokenizer-768/config/manifest.json'),
            'fingerprint': tokenizer_fp, 'vocab_size': tokenizer['vocab_size'],
            'seed': tokenizer['seed'], 'sample_docs': tokenizer['sample_docs'],
            'sample_bytes': tokenizer['sample_bytes'], 'special_ids': tokenizer['special_ids'],
            'tokenizers_version': tokenizer['tokenizers_version'],
            'prepared_manifest_sha256': tokenizer['prepared_manifest_sha256'],
        },
        'measurable_under_768': {
            'corpus': per_token,
            'context_bytes_768': 1024 * per_token['train']['bytes_per_token_768'],
            'context_bytes_32k': 1024 * per_token['train']['bytes_per_token_32k'],
            'one_seed_tokens': bundle['splits']['train']['tokens'],
            'one_seed_bytes_768': bundle['splits']['train']['tokens'] * per_token['train']['bytes_per_token_768'],
            'one_seed_fraction_of_corpus_bytes': (bundle['splits']['train']['tokens']
                                                 * per_token['train']['bytes_per_token_768']
                                                 / per_token['train']['utf8_bytes']),
        },
        'packed': {
            'command': ('python scripts/build_training_mix.py --prepared artifacts/training-v1/prepared '
                        '--tokenizer-dir artifacts/training-v1/tokenizer-768 '
                        '--output artifacts/training-v1/final-v2-768 '
                        '--train-tokens 9799680 --validation-tokens 245760 --seq-len 1024'),
            'path': 'artifacts/training-v1/final-v2-768',
            'mixture_weights': bundle['mixture_weights'], 'mixture_buckets': bundle['mixture_buckets'],
            'seq_len': bundle['seq_len'], 'oversampling': bundle['oversampling'],
            'token_mix_enforced': bundle['token_mix_enforced'],
            'manifest_sha256': filehash(run / 'final-v2-768/manifest.json'), 'fingerprint': bundle_fp,
            'tokenizer_sha256': bundle['tokenizer_sha256'],
            'tokenizer_manifest_sha256': bundle['tokenizer_manifest_sha256'],
            'prepared_manifest_sha256': bundle['prepared_manifest_sha256'],
            'splits': splits,
        },
        'audit': {
            'path': 'artifacts/training-v1/final-v2-768/audit.json',
            'sha256': filehash(run / 'final-v2-768/audit.json'),
            'passed': audit['passed'], 'documents_audited': audit['documents_audited'],
            'detected_benchmark_overlaps': audit['detected_benchmark_overlaps'],
            'detected_exact_or_near_duplicates': audit['detected_exact_or_near_duplicates'],
            'scope': audit['scope'],
        },
        'freeze_fields_for_v2': {
            'tokenizer_sha256': filehash(run / 'final-v2-768/tokenizer.json'),
            'fixture_manifest_sha256': filehash(run / 'final-v2-768/manifest.json'),
            'shard_sha256s': {f'{split}/{s["path"]}': s['sha256']
                              for split, info in splits.items() for s in info['shards']},
            'vocab_size': tokenizer['vocab_size'],
            'note': ('these are the three fields FROZEN["v2"] leaves None: freeze_pins hashes '
                     'bundle/tokenizer.json and bundle/manifest.json, and shard_sha256s are '
                     'the packed .bin hashes below'),
        },
    }
    Path(a.output).write_text(json.dumps(record, indent=1, sort_keys=True) + '\n')
    print(json.dumps({'output': a.output, 'sha256': filehash(a.output),
                      'train_tokens': splits['train']['tokens'],
                      'validation_tokens': splits['validation']['tokens'],
                      'bytes_per_token_768': round(per_token['train']['bytes_per_token_768'], 6)}))


if __name__ == '__main__':
    main()
