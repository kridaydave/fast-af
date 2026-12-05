#!/usr/bin/env python3
"""Build an explicitly synthetic qualification fixture, never training data.

The frozen training-v1 bundle is not on every device that can reach a GPU, but
the dense model's computational shape depends only on context, block size,
vocabulary and sequence count. This fixture fills those shapes with seeded
random token ids in [5, 32000) so the delivered trainer can be measured on
real hardware and its resume path exercised. Every result that uses it is
labelled synthetic: scored-target rates differ from real text, and none of it
is evidence about the training corpus or model quality.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.train_diffusion import SPECIAL_IDS, load_manifest, bundle_vocab

SCOPE = 'synthetic-qualification-fixture'


def filehash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False)


def write_manifest(path, meta):
    meta['fingerprint'] = hashlib.sha256(canonical(meta).encode()).hexdigest()
    Path(path).write_text(json.dumps(meta, ensure_ascii=False, sort_keys=True, indent=2) + '\n',
                          encoding='utf-8')


def build(out, train_sequences=128, validation_sequences=32, seq_len=1024, vocab=32000,
          shard_sequences=32, seed=23):
    if not 5 < vocab <= 65536 or seq_len < 1 or min(train_sequences, validation_sequences) < 1:
        raise ValueError('invalid synthetic fixture shape')
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(seed)
    splits = {}
    for name, total in (('train', train_sequences), ('validation', validation_sequences)):
        shards, remaining, index = [], total, 0
        while remaining:
            sequences = min(shard_sequences, remaining)
            tokens = sequences * seq_len
            ids = rng.integers(5, vocab, size=tokens, dtype=np.uint16)
            path = out/f'{name}-{index:05d}.bin'
            path.write_bytes(ids.tobytes())
            shards.append({'path': path.name, 'tokens': tokens, 'sequences': sequences,
                           'sha256': filehash(path)})
            remaining -= sequences
            index += 1
        splits[name] = {'shards': shards, 'tokens': total * seq_len,
                        'sequences': total}
    write_manifest(out/'manifest.json', {
        'schema': 'training-mixture/v1', 'dtype': '<u2', 'seq_len': seq_len,
        'special_ids': SPECIAL_IDS, 'scope': SCOPE, 'seed': seed,
        'note': ('seeded random uint16 ids; qualification fixture only, not a '
                 'training corpus or a real-token prefix'),
        'splits': splits})
    write_manifest(out/'tokenizer_manifest.json', {
        'schema': 'tokenizer/v1', 'vocab_size': vocab, 'special_ids': SPECIAL_IDS,
        'scope': SCOPE, 'note': 'vocabulary size only; no tokenizer model is used'})
    meta = load_manifest(out, verify_hashes=True)
    assert bundle_vocab(out) == vocab
    (out/'fixture.json').write_text(json.dumps({
        'schema': 'synthetic-qualification-fixture/v1', 'scope': SCOPE,
        'seq_len': seq_len, 'vocab': vocab, 'seed': seed,
        'train_sequences': train_sequences, 'validation_sequences': validation_sequences,
        'manifest_sha256': filehash(out/'manifest.json')}, indent=2) + '\n')
    return meta


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--train-sequences', type=int, default=128)
    parser.add_argument('--validation-sequences', type=int, default=32)
    parser.add_argument('--seq-len', type=int, default=1024)
    parser.add_argument('--vocab', type=int, default=32000)
    parser.add_argument('--seed', type=int, default=23)
    args = parser.parse_args()
    build(args.out, args.train_sequences, args.validation_sequences, args.seq_len,
          args.vocab, seed=args.seed)
    print(args.out)
