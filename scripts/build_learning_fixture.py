#!/usr/bin/env python3
"""Build the deterministic smoke-only fixture bundle for the learning comparison.

The fixture is synthetic: three generators (web-like prose, Python-like code,
worked arithmetic) emit text from a seeded RNG, so the exact bytes are
reproducible offline with no download and no external license. The bundle uses
the real ``training-mixture/v1`` layout and the real tokenizer contract, so
``ShardLoader`` validates it exactly like the training-v1 bundle. It is marked
``smoke_only: true`` on purpose: it is an infrastructure screen, not a corpus.

This is a *screen* fixture. It is not natural text, its bits-per-byte floor is
not a model-quality result, and nothing measured on it transfers to the real
corpus.
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
from collections import Counter
from pathlib import Path

import numpy as np

if __package__:
    from .prepare_corpus import BUCKETS, SPECIAL, canonical, digest, filehash, write_manifest
    from .train_tokenizer import train as train_tokenizer
else:
    from prepare_corpus import BUCKETS, SPECIAL, canonical, digest, filehash, write_manifest
    from train_tokenizer import train as train_tokenizer

SCHEMA = 'training-mixture/v1'
WEIGHTS = {'code': 10, 'web': 7, 'math': 3}
EOS_ID = 1
VOCAB_SIZE = 768

WORDS = (
    'signal window lattice drift beam harvest quantum fold trace margin ledger '
    'tensor gradient packet stream anchor pivot vector domain cluster buffer '
    'ridge canyon harbor meadow ember willow tundra current harbor glacier '
    'measure observe compare predict revise describe explain retain forget '
    'quiet steady narrow distant bright hollow sudden patient fragile ordinary '
    'the a an this that each every some many few most other such same new old'
).split()
# Duplicates above collapse; keep the distinct word list sorted for determinism.
WORDS = sorted(set(WORDS))

CLOSERS = [', and', '. But', '; yet', ', so', '. While', ', because']
OPENERS = ['When', 'If', 'Because', 'As', 'After', 'Before', 'Although', 'Since']


def clause(rng: random.Random) -> str:
    return ' '.join(rng.choice(WORDS) for _ in range(rng.randint(3, 9)))


def web_document(rng: random.Random, serial: int) -> str:
    paragraphs = []
    for _ in range(rng.randint(2, 5)):
        sentences = []
        for _ in range(rng.randint(3, 7)):
            head = rng.choice(OPENERS) if rng.random() < 0.35 else ''
            body = clause(rng)
            if rng.random() < 0.5:
                body = body + rng.choice(CLOSERS) + ' ' + clause(rng)
            sentences.append((head + ' ' + body).strip().capitalize() + '.')
        paragraphs.append(' '.join(sentences))
    return f'note {serial}\n' + '\n\n'.join(paragraphs) + '\n'


def code_document(rng: random.Random, serial: int) -> str:
    lines = [f'# unit {serial}']
    for index in range(rng.randint(2, 4)):
        name = rng.choice(WORDS) + '_' + rng.choice(WORDS) + f'_{index}'
        arg = rng.choice(WORDS)
        constant = rng.randint(2, 97)
        lines.append(f'def {name}({arg}, scale={constant}):')
        lines.append(f'    total = {arg} * {constant}')
        if rng.random() < 0.6:
            bound = rng.randint(2, 12)
            lines.append(f'    for step in range({bound}):')
            lines.append(f'        total = total + step // {rng.randint(2, 5)}')
            lines.append('        if total > scale:')
            lines.append('            break')
        else:
            lines.append('    while total % 3:')
            lines.append('        total = total - 1')
        lines.append(f'    return total, "{rng.choice(WORDS)}"')
        lines.append('')
    return '\n'.join(lines).rstrip('\n') + '\n'


def math_document(rng: random.Random, serial: int) -> str:
    a, b, c = rng.randint(3, 89), rng.randint(2, 47), rng.randint(2, 9)
    op = rng.choice(['+', '-', '*'])
    product = {'+': a + b, '-': a - b, '*': a * b}[op]
    return (
        f'problem {serial}\n'
        f'A crate holds {a} bolts. A worker adds {b} bolts and then packs them '
        f'{c} to a box. How many boxes are filled, and how many bolts remain?\n'
        f'solution\n'
        f'First compute {a} {op} {b} = {product}.\n'
        f'Then divide {product} by {c}: {product // c} boxes with {product % c} left over.\n'
        f'answer {product // c} boxes, remainder {product % c}\n'
    )


def generate(seed: int, documents_per_bucket: int) -> dict[str, list[str]]:
    rng = random.Random(seed)
    makers = {'web': web_document, 'code': code_document, 'math': math_document}
    return {bucket: [makers[bucket](rng, i) for i in range(documents_per_bucket)]
            for bucket in BUCKETS}


def pack(bucket_ids: dict[str, list[int]], cycles: int, seq_len: int, rng: random.Random) -> np.ndarray:
    """Interleave seeded 20-sequence mixture cycles exactly like training-v1."""
    cursor = Counter()
    rows = []
    for _ in range(cycles):
        order = [bucket for bucket, weight in WEIGHTS.items() for _ in range(weight)]
        rng.shuffle(order)
        for bucket in order:
            start = cursor[bucket]
            chunk = bucket_ids[bucket][start:start + seq_len]
            if len(chunk) != seq_len:
                raise ValueError(f'insufficient {bucket} tokens: need {cycles * WEIGHTS[bucket] * seq_len}')
            rows.append(chunk)
            cursor[bucket] += seq_len
    return np.asarray(rows, dtype='<u2')


def build(out, *, seed=41, train_tokens=409_600, validation_tokens=102_400, seq_len=128,
          documents_per_bucket=4000, vocab_size=VOCAB_SIZE):
    out = Path(out)
    if out.exists():
        raise ValueError(f'output already exists: {out}')
    if train_tokens % (20 * seq_len) or validation_tokens % (20 * seq_len):
        raise ValueError('token budgets must cover whole 20-sequence mixture cycles')
    train_docs = generate(seed, documents_per_bucket)
    validation_docs = generate(seed + 1, max(64, documents_per_bucket // 4))
    if set(train_docs['web']) & set(validation_docs['web']):
        raise ValueError('train/validation document overlap')
    out.mkdir(parents=True)
    encoder = out / 'tokenizer-src'
    texts = out / 'tokenizer-input.jsonl'
    sample = [(text, bucket) for bucket in BUCKETS for text in train_docs[bucket][:200]]
    texts.write_text(''.join(canonical({'text': text, 'bucket': bucket}) + '\n'
                             for text, bucket in sample), encoding='utf-8')
    tok, token_manifest = train_tokenizer([texts], encoder, vocab_size=vocab_size,
                                          max_docs=10_000, max_bytes=100_000_000, seed=seed)
    shutil.copyfile(encoder / 'tokenizer.json', out / 'tokenizer.json')
    shutil.copyfile(encoder / 'config/manifest.json', out / 'tokenizer_manifest.json')
    texts.unlink()
    shutil.rmtree(encoder)

    splits = {}
    for split, docs, budget in (('train', train_docs, train_tokens),
                                ('validation', validation_docs, validation_tokens)):
        bucket_ids = {}
        for bucket in BUCKETS:
            ids = []
            for text in docs[bucket]:
                encoded = tok.encode(text, add_special_tokens=False).ids
                if any(token in (0, 2, 3, 4) for token in encoded):
                    raise ValueError(f'{bucket}: control/unknown id in fixture text')
                ids.extend(encoded)
                ids.append(EOS_ID)
            bucket_ids[bucket] = ids
        cycles = budget // (20 * seq_len)
        rows = pack(bucket_ids, cycles, seq_len, random.Random(seed * 1_000_003 + cycles
                                                                + (0 if split == 'train' else 1)))
        path = out / f'{split}-00000.bin'
        rows.tofile(path)
        splits[split] = {'tokens': int(rows.size), 'sequences': int(rows.shape[0]),
                         'shards': [{'path': path.name, 'tokens': int(rows.size),
                                     'sequences': int(rows.shape[0]),
                                     'sha256': filehash(path)}]}
    write_manifest(out / 'manifest.json', {
        'schema': SCHEMA, 'smoke_only': True, 'dtype': '<u2', 'seq_len': seq_len,
        'special_ids': dict(zip(SPECIAL, range(5))),
        'tokenizer_manifest_sha256': filehash(out / 'tokenizer_manifest.json'),
        'tokenizer_sha256': filehash(out / 'tokenizer.json'),
        'mixture': {'weights': WEIGHTS, 'interleave': 'seeded 20-sequence cycles'},
        'splits': splits,
        'fixture': {'kind': 'synthetic learning-comparison fixture',
                    'generator': 'scripts/build_learning_fixture.py',
                    'generator_sha256': filehash(__file__), 'seed': seed,
                    'documents_per_bucket': documents_per_bucket,
                    'note': 'synthetic screen fixture; not the real corpus'},
        'sources': [{'dataset_repo': 'authored in-repo synthetic generator',
                     'revision': 'working tree', 'license': 'inherited from repository',
                     'bucket': bucket} for bucket in BUCKETS],
        'counts': {},
        'benchmarks': {}, 'outputs': {split: {'path': f'{split}-00000.bin',
                                              'sha256': info['shards'][0]['sha256']}
                                      for split, info in splits.items()},
    })
    manifest = json.loads((out / 'manifest.json').read_text(encoding='utf-8'))
    return {'bundle': str(out), 'manifest_sha256': filehash(out / 'manifest.json'),
            'fingerprint': manifest['fingerprint'],
            'tokenizer_sha256': manifest['tokenizer_sha256'],
            'vocab_size': token_manifest['vocab_size'], 'splits': splits}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True)
    parser.add_argument('--seed', type=int, default=41)
    parser.add_argument('--train-tokens', type=int, default=409_600)
    parser.add_argument('--validation-tokens', type=int, default=102_400)
    parser.add_argument('--seq-len', type=int, default=128)
    parser.add_argument('--documents-per-bucket', type=int, default=4000)
    args = parser.parse_args(argv)
    print(json.dumps(build(args.out, seed=args.seed, train_tokens=args.train_tokens,
                           validation_tokens=args.validation_tokens, seq_len=args.seq_len,
                           documents_per_bucket=args.documents_per_bucket), indent=2))


if __name__ == '__main__':
    main()
