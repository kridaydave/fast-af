#!/usr/bin/env python3
"""Package the dense D1 qualification kit as a self-contained Colab notebook.

The notebook embeds the exact sources and a verified small real-token probe
bundle, so it needs no internet, no dataset and no credentials in the package.
It writes files locally and never authenticates, uploads, or starts a runtime.
The primary runtime is one Colab T4 through the Colab CLI; the documented
two-T4 option runs the same notebook with `--world-size 2` on a paired runtime.
"""
from __future__ import annotations
import argparse
import base64
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import zipfile

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.train_diffusion import load_manifest, bundle_vocab, bundle_provenance

SOURCE = Path(__file__).resolve().parents[2]
NOTEBOOK = 'd1-dense-qualification.ipynb'
KIT_DIR = 'd1-dense-qualification'

SUMMARY = '''import json
result = json.loads((root / "run" / "qualification.json").read_text())
print(json.dumps(result.get("metrics", {}), indent=2))
print(json.dumps({"verdict": result.get("verdict"),
                  "phases": result.get("phases")}, indent=2))
assert result["status"] == "PASS", result.get("error") or result["status"]
'''


def git_commit():
    try:
        return subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=SOURCE, text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def collect_sources():
    files = {}
    for root in (SOURCE/'scripts', SOURCE/'experiments'/'d1_two_t4'):
        for path in sorted(root.glob('*.py')):
            files[str(path.relative_to(SOURCE))] = path
    return files


def bundle_files(bundle, meta):
    names = {'manifest.json', 'tokenizer_manifest.json', 'tokenizer.json'}
    for split in meta['splits'].values():
        names.update(shard['path'] for shard in split['shards'])
    resolved = {}
    for name in sorted(names):
        path = (bundle / name).resolve()
        if not path.is_relative_to(bundle.resolve()):
            raise ValueError('bundle path escapes its directory')
        if path.exists():
            resolved[name] = path
    return resolved


def notebook_payload(blob):
    extract = f'''from pathlib import Path
import base64, hashlib, io, zipfile
base = Path("/content") if Path("/content").is_dir() else Path.cwd()
root = base / "{KIT_DIR}"
root.mkdir(parents=True, exist_ok=True)
blob = base64.b64decode({blob!r})
print("embedded_sha256", hashlib.sha256(blob).hexdigest())
with zipfile.ZipFile(io.BytesIO(blob)) as archive:
    names = archive.namelist()
    archive.extractall(root / "src")
print("files", len(names),
      "bundle", (root / "src" / "probe-bundle" / "manifest.json").is_file())
'''
    host = '''import json, os, platform, socket, sys, datetime
build = json.loads((root / "src" / "BUILD.json").read_text())
host = {
    "source_commit": build.get("source_commit"),
    "embedded_sha256": build.get("embedded_sha256"),
    "device": {
        "hostname": socket.gethostname(),
        "machine": platform.platform(),
        "cpu_count": os.cpu_count(),
        "python": sys.version.split()[0],
    },
    "session": {
        "provider": "Google Colab via the Colab CLI",
        "accelerator": "T4",
        "recorded_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    },
}
(root / "host.json").write_text(json.dumps(host, indent=2) + chr(10))
print(json.dumps(host))
'''
    launch = '''import subprocess, sys

# The only settings: the bundle path and the two session caps.
BUNDLE = root / "src" / "probe-bundle"
ATTEMPT_CAP = 1200   # provider session cap, seconds
JOB_CAP = 1100       # internal phase budget, seconds
WORLD_SIZE = 1       # 1 = Colab T4 (primary); 2 = documented paired-T4 option

command = [sys.executable, "-u", "-m", "experiments.d1_two_t4.qualify",
           "--bundle", str(BUNDLE), "--out", str(root / "run"),
           "--world-size", str(WORLD_SIZE), "--attempt-cap", str(ATTEMPT_CAP),
           "--job-cap", str(JOB_CAP)]
process = subprocess.Popen(command, cwd=root / "src", stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT, text=True)
for line in process.stdout:
    print(line, end="")
print("CONTROLLER_EXIT", process.wait())
assert process.returncode == 0
'''
    return {
        'cells': [
            {'cell_type': 'markdown', 'metadata': {}, 'source': [
                '# D1 dense GPU qualification\n',
                '\n',
                'One bounded session measures the dense all-block D1 profile on the\n',
                'hardware it actually gets: bundle hashes, the micro-batch selected from\n',
                'measured peak allocation, process-resume continuity, and throughput.\n',
                '\n',
                'The controller stops on a failed correctness check and never starts\n',
                'pretraining. Thresholds: **6,000 processed input tokens/s stop** and\n',
                '**13,000 green band**. A short screen is not production P0 and does not\n',
                'qualify model quality.\n',
                '\n',
                'Primary runtime, one Colab T4 through the Colab CLI:\n',
                '\n',
                '```bash\n',
                'uv tool install google-colab-cli\n',
                'colab new -s d1-qual --gpu T4\n',
                f'colab exec -s d1-qual -f {KIT_DIR}/{NOTEBOOK}\n',
                f'colab download -s d1-qual /content/{KIT_DIR}/d1-dense-evidence.zip ./d1-dense-evidence.zip\n',
                'colab log -s d1-qual -o d1-session.ipynb\n',
                'colab stop -s d1-qual\n',
                '```\n',
                '\n',
                'Paired-T4 option: set `WORLD_SIZE = 2` in the launch cell and run the\n',
                'same notebook on a runtime that provides two T4s. See\n',
                '`docs/T4_QUALIFICATION.md` for the accept gate and the JSON schema.\n']},
            {'cell_type': 'code', 'metadata': {}, 'execution_count': None, 'outputs': [],
             'source': extract.splitlines(keepends=True)},
            {'cell_type': 'code', 'metadata': {}, 'execution_count': None, 'outputs': [],
             'source': host.splitlines(keepends=True)},
            {'cell_type': 'code', 'metadata': {}, 'execution_count': None, 'outputs': [],
             'source': launch.splitlines(keepends=True)},
            {'cell_type': 'code', 'metadata': {}, 'execution_count': None, 'outputs': [],
             'source': SUMMARY.splitlines(keepends=True)},
        ],
        'metadata': {
            'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
            'language_info': {'name': 'python'},
            'accelerator': 'GPU',
            'colab': {'gpuType': 'T4'},
        },
        'nbformat': 4,
        'nbformat_minor': 5,
    }


def git_dirty():
    try:
        return bool(subprocess.check_output(['git', 'status', '--porcelain'], cwd=SOURCE,
                                            text=True, stderr=subprocess.DEVNULL).strip())
    except (OSError, subprocess.SubprocessError):
        return None


def embedded_files(bundle, meta):
    """The exact bytes the kit embeds: sources first, then the bundle, sorted by name."""
    files = {name: path.read_bytes() for name, path in sorted(collect_sources().items())}
    if bundle is not None:
        for name, path in sorted(bundle_files(bundle, meta).items()):
            files['probe-bundle/' + name] = path.read_bytes()
    return files


def sources_sha256(files):
    """A hash of what is embedded, so provenance survives building from an uncommitted tree.

    The commit is not enough: a kernel packaged from a dirty worktree records a commit
    that does not contain the code it ran. This hash does.
    """
    digest = hashlib.sha256()
    for name, data in sorted(files.items()):
        digest.update(name.encode() + b'\0' + hashlib.sha256(data).hexdigest().encode() + b'\n')
    return digest.hexdigest()


def provenance_record(files):
    """The three facts a run must be able to name: what was embedded, from which tree."""
    return {'sources_sha256': sources_sha256(files), 'git_head': git_commit(),
            'git_dirty': git_dirty(), 'files': len(files)}


def package(bundle, output, owner=None, slug='d1-dense-qualification'):
    bundle, output = Path(bundle), Path(output)
    meta = load_manifest(bundle, verify_hashes=True)
    provenance = bundle_provenance(bundle, meta)
    if (meta['seq_len'] != 1024 or bundle_vocab(bundle) != 32000
            or meta['splits']['train']['tokens'] > 262144
            or meta['splits']['validation']['tokens'] > 65536):
        raise ValueError('use build_probe_bundle.py to create a context-1024 / vocab-32000 subset')
    if (not slug or any(character not in 'abcdefghijklmnopqrstuvwxyz0123456789-'
                        for character in slug)):
        raise ValueError('expected a lowercase slug')
    output.mkdir(parents=True, exist_ok=False)
    buffer = io.BytesIO()
    sources = collect_sources()
    commit = git_commit()
    with zipfile.ZipFile(buffer, 'w', zipfile.ZIP_DEFLATED) as archive:
        for name, path in sorted(sources.items()):
            archive.write(path, name)
        for name, path in sorted(bundle_files(bundle, meta).items()):
            archive.write(path, 'probe-bundle/' + name)
        archive.writestr('BUILD.json', json.dumps({
            'source_commit': commit,
            'embedded_sha256': hashlib.sha256(buffer.getvalue()).hexdigest(),
            **provenance_record(embedded_files(bundle, meta))}) + '\n')
    blob = base64.b64encode(buffer.getvalue()).decode('ascii')
    (output/NOTEBOOK).write_text(json.dumps(notebook_payload(blob), indent=1) + '\n',
                                 encoding='utf-8')
    (output/'package.json').write_text(json.dumps({
        'schema': 'd1-dense-package/v1', 'notebook': NOTEBOOK,
        'embedded_sha256': hashlib.sha256(buffer.getvalue()).hexdigest(),
        'source_commit': commit, 'sources': {name: hashlib.sha256(path.read_bytes()).hexdigest()
                    for name, path in sorted(sources.items())},
        'bundle': provenance}, indent=2) + '\n', encoding='utf-8')
    if owner:
        (output/'kernel-metadata.json').write_text(json.dumps({
            'id': f'{owner}/{slug}', 'title': slug.replace('-', ' '), 'code_file': NOTEBOOK,
            'language': 'python', 'kernel_type': 'script', 'is_private': True,
            'enable_gpu': True, 'enable_internet': False,
            'machine_shape': 'NvidiaTeslaT4', 'dataset_sources': [],
            'competition_sources': [], 'kernel_sources': []}, indent=2) + '\n',
            encoding='utf-8')
    return output


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--owner', help='Kaggle owner, only for the paired-T4 option')
    parser.add_argument('--slug', default='d1-dense-qualification')
    args = parser.parse_args()
    print(package(args.bundle, args.out, args.owner, args.slug))
