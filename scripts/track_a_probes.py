"""Shared fixtures for the Track A probes: one random-weight D1 and provenance.

Both probes run the same reduced-width D1 hybrid on CPU with no checkpoint, so a
probe result is a property of the model code and the decode policy, not of a
trained model. A CPU parity result says nothing about CUDA, T4 or model quality.
"""
from dataclasses import asdict
import hashlib
import json
import platform
from pathlib import Path
import subprocess

import torch

from scripts.d1_model import D1Config, D1LM

PROBE_CONFIG = D1Config(d_model=320, n_layers=8, attention_every=4, query_heads=5,
                        kv_heads=1, head_dim=64, ffn_hidden=864, gdn_heads=2,
                        gdn_key_dim=64, gdn_value_dim=128, conv_width=4, block_size=32)
VOCAB_SIZE = 32000
# Token ids below 5 are reserved (PAD/BOS/EOS/MASK/UNK); generation and probes use 5+.
FIRST_TOKEN = 5


def build_model(seed: int, context: int, vocab_size: int = VOCAB_SIZE) -> D1LM:
    """Random-weight reduced-width D1, deterministic for a fixed seed and torch build."""
    if context % PROBE_CONFIG.block_size:
        raise ValueError('context must be a whole number of blocks')
    torch.manual_seed(seed)
    return D1LM(vocab_size, context, PROBE_CONFIG, 'torch').eval()


def config_dict(context: int, vocab_size: int = VOCAB_SIZE) -> dict:
    return {**asdict(PROBE_CONFIG), 'vocab_size': vocab_size, 'context': context}


def source_sha256(*names: str) -> dict[str, str]:
    """Hashes of a probe's own sources, taken before its measurement runs."""
    here = Path(__file__).parent
    return {name: hashlib.sha256((here / name).read_bytes()).hexdigest() for name in names}


def provenance(device: torch.device) -> dict:
    try:
        commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=Path(__file__).parent,
                                         text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    return {'device': str(device), 'dtype': 'float32', 'torch': torch.__version__,
            'python': platform.python_version(), 'threads': torch.get_num_threads(),
            'machine': platform.machine(), 'cuda_available': torch.cuda.is_available(),
            'git_commit': commit, 'weights': 'random initialization; no checkpoint'}


def write_report(path: Path | None, report: dict) -> None:
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + '\n')
