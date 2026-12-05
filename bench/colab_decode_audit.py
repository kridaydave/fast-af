"""Colab entry for the decode-policy degeneration audit.

`colab run` executes one local file on a fresh GPU VM, so this file fetches
the pinned commit of `kridaydave/fast-af` it names and runs the audit from
that checkout. The code that produces a result is therefore the committed
code, not a possibly-dirty working copy, and the result row records the commit
it ran from.

One session, batched: every model and every declared policy in one call, then
the VM is released. Keep the session minutes and report them; `colab usage`
does not report them for us.

    colab run --gpu T4 bench/colab_decode_audit.py \\
        --ref <40-char commit on kridaydave/fast-af> \\
        --models smoldlm-144m,smollm2-135m \\
        --policies greedy-baseline-v0,card-tau0.7-topk-v1,card-tau0.7-confidence-v1 \\
        --max-new-tokens 256 --out /tmp/results_decode_audit.yaml

The results YAML is printed between markers so a `colab run` capture keeps the
raw generations; with `--keep` the file can also be pulled off the VM.
"""
from __future__ import annotations

import argparse
import importlib
import io
import re
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.request
from pathlib import Path

REPO = "kridaydave/fast-af"
SHA = re.compile(r"[0-9a-f]{40}\Z")

# torch is the only heavy package the runtime already ships; these are the rest
# of what the audit's two backends import. Installing a missing one inside the
# session is cheaper than a second session that finds it missing.
MODULES = {
    "yaml": "pyyaml",
    "tokenizers": "tokenizers",
    "safetensors": "safetensors",
    "huggingface_hub": "huggingface_hub",
    "transformers": "transformers>=5.6.0,<6.0",
}


def ensure_imports(modules: dict[str, str] = MODULES) -> list[str]:
    """Import each module, installing the ones a fresh VM lacks."""
    missing = []
    for module, spec in modules.items():
        try:
            importlib.import_module(module)
        except ImportError:
            missing.append(spec)
    if missing:
        print(f"installing {', '.join(missing)}", flush=True)
        try:
            subprocess.check_call([sys.executable, "-m", "pip", "install",
                                   "--quiet", *missing])
        except (OSError, subprocess.CalledProcessError) as error:
            raise RuntimeError(
                f"this runtime cannot install {missing} ({error}); the audit "
                "needs transformers, tokenizers, safetensors, huggingface_hub "
                "and pyyaml") from error
    return missing


def fetch_checkout(ref: str, dest: Path) -> Path:
    """Download the pinned commit's tarball and return the checkout root."""
    if not SHA.fullmatch(ref or ""):
        raise ValueError(
            f"--ref must be an immutable 40-character commit, got {ref!r}; a "
            "branch name cannot identify what ran")
    url = f"https://codeload.github.com/{REPO}/tar.gz/{ref}"
    started = time.time()
    with urllib.request.urlopen(url) as response:
        payload = response.read()
    print(f"fetched {REPO}@{ref[:12]} ({len(payload)} bytes) in "
          f"{time.time() - started:.1f}s", flush=True)
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(payload), mode="r:gz") as archive:
        archive.extractall(dest, filter="data")
    roots = [path for path in dest.iterdir() if path.is_dir()]
    if len(roots) != 1:
        raise RuntimeError(f"expected one checkout in {dest}, got {roots}")
    root = roots[0]
    if not (root / "bench/audit_decode.py").is_file():
        raise RuntimeError(f"{root} does not hold bench/audit_decode.py")
    return root


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ref", required=True,
                        help="immutable 40-character commit of kridaydave/fast-af")
    parser.add_argument("--models", required=True)
    parser.add_argument("--policies", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--limit-prompts", type=int, default=None)
    parser.add_argument("--out", default="/tmp/results_decode_audit.yaml")
    args = parser.parse_args(argv)

    session_t0 = time.time()
    installed = ensure_imports()
    with tempfile.TemporaryDirectory(prefix="faaf-audit-") as temporary:
        root = fetch_checkout(args.ref, Path(temporary))
        sys.path.insert(0, str(root))
        from bench import audit_decode

        doc = audit_decode.run(
            [item.strip() for item in args.models.split(",") if item.strip()],
            [item.strip() for item in args.policies.split(",") if item.strip()],
            config_path=root / "bench/config.yaml",
            max_new_tokens=args.max_new_tokens, seed=args.seed,
            limit_prompts=args.limit_prompts, ref=args.ref)
        doc["colab"] = {
            "repo": REPO,
            "ref": args.ref,
            "session_seconds_to_results": round(time.time() - session_t0, 3),
            "packages_installed_in_session": installed,
            "note": ("session minutes are counted by this wrapper, not read "
                     "from `colab usage`; per-case generation seconds are in "
                     "the runs below, and the fixed cost is the two model "
                     "downloads plus one model load per arm"),
        }
        out, doc_sha = audit_decode.write_results(doc, args.out)
        for line in audit_decode.summary_lines(doc):
            print(line)
        print(f"results written to {out} (yaml sha256 {doc_sha})")
        print(f"=== BEGIN decode-audit YAML (sha256 {doc_sha}) ===")
        sys.stdout.write(out.read_text())
        print(f"=== END decode-audit YAML (sha256 {doc_sha}) ===")
    print(f"total session seconds {time.time() - session_t0:.1f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
