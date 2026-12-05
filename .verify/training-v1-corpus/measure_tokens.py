#!/usr/bin/env python3
"""MEASURED unique corpus token counts from the files written by prepare_corpus.

Counts exactly what build_training_mix.py would consume: one EOS per document,
in the same document order, so the totals are comparable to its candidate pools.
"""
import argparse, json
from collections import Counter
from pathlib import Path
from tokenizers import Tokenizer

p = argparse.ArgumentParser()
p.add_argument('--tokenizer', required=True)
p.add_argument('--prepared', required=True)
p.add_argument('--split', required=True)
p.add_argument('--output', required=True)
a = p.parse_args()

tok = Tokenizer.from_file(a.tokenizer)
if tok.truncation is not None or tok.padding is not None:
    raise SystemExit('tokenizer must not truncate or pad')
docs, toks, byts = Counter(), Counter(), Counter()
unknown = Counter()
with Path(a.prepared, a.split + '.jsonl').open(encoding='utf-8') as stream:
    for number, line in enumerate(stream, 1):
        row = json.loads(line)
        text, bucket = row['text'], row['bucket']
        ids = tok.encode(text, add_special_tokens=False).ids
        ids.append(1)
        unknown[bucket] += ids.count(3)
        docs[bucket] += 1
        toks[bucket] += len(ids)
        byts[bucket] += len(text.encode('utf-8'))
total = sum(toks.values())
result = {'schema': 'corpus-token-measure/v1', 'split': a.split, 'tokenizer': a.tokenizer,
          'eos_per_document': 1,
          'buckets': {b: {'documents': docs[b], 'utf8_bytes': byts[b], 'tokens': toks[b],
                          'unknown_tokens': unknown[b],
                          'token_fraction': toks[b] / total if total else 0.0} for b in sorted(toks)},
          'total_tokens': total}
Path(a.output).write_text(json.dumps(result, indent=1, sort_keys=True) + '\n')
print(json.dumps(result, indent=1, sort_keys=True))
