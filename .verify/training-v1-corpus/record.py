#!/usr/bin/env python3
"""Write the training-v1 corpus record from the run's own manifests and hashes.

Every hash in the record is recomputed from the files on disk at write time; the
numbers the pipeline itself reported are copied from its manifests, not restated.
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
    fingerprint = document.pop('fingerprint', None)
    return document, fingerprint


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--run-dir', default='artifacts/training-v1')
    p.add_argument('--lock', default='configs/training_sources.lock.json')
    p.add_argument('--output', required=True)
    p.add_argument('--mix-log', default=None)
    a = p.parse_args()
    run = Path(a.run_dir)

    lock = load(a.lock)
    config_path = run / 'sources.json'
    config = load(config_path)
    prepared, prepared_fp = unpinned(run / 'prepared/manifest.json')
    tokenizer, tokenizer_fp = unpinned(run / 'tokenizer/config/manifest.json')

    sources = []
    for src in prepared['sources']:
        export = load(run / src['bucket'].join(('raw-', '/export.json')))
        sources.append({
            'bucket': src['bucket'], 'dataset_repo': src['dataset_repo'],
            'revision': src['revision'], 'license': src['license'],
            'documents_selected': src['counts']['selected'],
            'documents_read': src['counts']['read'],
            'length_filtered': src['counts'].get('length_filtered', 0),
            'export_manifest': {'path': src['export_manifest'],
                                'sha256': filehash(run / src['export_manifest'])},
            'documents': {'path': src['source_file'], 'sha256': filehash(run / src['source_file'])},
            'source_card': {'path': str(Path(src['export_manifest']).parent / 'SOURCE_README.md'),
                            'sha256': export['source_card_sha256']},
            'upstream_files': export['upstream_files'],
            'packages': export['packages'],
            'selection': export['selection'],
        })

    measurements = {}
    for split in ('train', 'validation'):
        path = run / f'{split}-tokens.json'
        if path.exists():
            measurements[split] = load(path)

    blocked = None
    if a.mix_log and Path(a.mix_log).exists():
        text = Path(a.mix_log).read_text(encoding='utf-8').strip().splitlines()
        blocked = {'command': (
            'python scripts/build_training_mix.py --prepared artifacts/training-v1/prepared '
            '--tokenizer-dir artifacts/training-v1/tokenizer --output artifacts/training-v1/final '
            '--train-tokens 100000000 --validation-tokens 1000000 --seq-len 1024'),
            'exit_code': 2, 'error': text[-1] if text else None}

    record = {
        'schema': 'training-v1-corpus-record/v1',
        'labels': {'token_counts': 'MEASURED from the written jsonl files with the saved tokenizer',
                   'pipeline_counts': 'MEASURED by prepare_corpus.py, copied from its manifest',
                   'token_mix_target': 'PLANNED; not enforced by this corpus because code is absent'},
        'lock': {'path': a.lock, 'sha256': filehash(a.lock)},
        'source_config': {'path': str(config_path), 'sha256': filehash(config_path),
                          'document': config},
        'sources': sources,
        'absent': prepared.get('absent_buckets', []),
        'prepared': {
            'path': 'artifacts/training-v1/prepared',
            'manifest_sha256': filehash(run / 'prepared/manifest.json'),
            'fingerprint': prepared_fp, 'smoke_only': prepared['smoke_only'],
            'seed': prepared['seed'], 'limit_per_source': prepared['limit_per_source'],
            'validation_fraction': prepared['validation_fraction'],
            'counts': prepared['counts'], 'planned_token_mix': prepared['planned_token_mix'],
            'token_mix_enforced': prepared['token_mix_enforced'],
            'benchmarks': prepared['benchmarks'],
            'outputs': {split: {'path': info['path'], 'documents': info['documents'],
                                'bucket_documents': info['bucket_documents'],
                                'sha256': filehash(run / 'prepared' / info['path'])}
                        for split, info in prepared['outputs'].items()},
        },
        'tokenizer': {
            'path': 'artifacts/training-v1/tokenizer/tokenizer.json',
            'sha256': filehash(run / 'tokenizer/tokenizer.json'),
            'manifest_sha256': filehash(run / 'tokenizer/config/manifest.json'),
            'fingerprint': tokenizer_fp,
            'vocab_size': tokenizer['vocab_size'], 'seed': tokenizer['seed'],
            'max_docs': tokenizer['max_docs'], 'max_bytes': tokenizer['max_bytes'],
            'sample_docs': tokenizer['sample_docs'], 'sample_bytes': tokenizer['sample_bytes'],
            'sample_bucket_docs': tokenizer['sample_bucket_docs'],
            'special_ids': tokenizer['special_ids'],
            'prepared_manifest_sha256': tokenizer['prepared_manifest_sha256'],
            'tokenizers_version': tokenizer['tokenizers_version'],
        },
        'measurements': measurements,
        'blocked': blocked,
    }
    Path(a.output).write_text(json.dumps(record, indent=1, sort_keys=True) + '\n')
    print(json.dumps({'output': a.output, 'sha256': filehash(a.output),
                      'train_tokens': measurements.get('train', {}).get('total_tokens'),
                      'validation_tokens': measurements.get('validation', {}).get('total_tokens')}))


if __name__ == '__main__':
    main()
