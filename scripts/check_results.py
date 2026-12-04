"""Check recorded results documents against the results-record contract.

    python scripts/check_results.py check results_t4*.yaml

`bench.results` holds the loader and the checks; this file is only the entry
point, kept out of `bench` so that running it does not import the harness's
`bench/__init__` and the runpy warning it brings. Exit code is 0 when every
generation row is auditable, 1 when any row cannot be, and 2 when a path
cannot be read.

See docs/RESULTS_SCHEMA.md for the rule and the caveat on which recorded rows
predate it.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bench.results import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
