#!/usr/bin/env python3
"""Package the dense D1 qualification kit for a Kaggle kernel.

Same batch, same caps, same tolerance and same stop as the Colab kit; only the
host moves. Two artifacts come out of here:

- a **script kernel** (`kernel.py` + `kernel-metadata.json`) pushed with
  `kaggle kernels push` and read back with `kaggle kernels output`, which is how a
  GPU run is actually driven now; and
- a **notebook kernel** (`d1-dense-qualification-kaggle.ipynb`) for running the
  same cells by hand.

Both embed the exact sources and the probe bundle as a base64 zip, so a kernel with
internet switched off still runs, and neither needs a CLI, root or a credential. A
real-token bundle too large to embed arrives as a Kaggle dataset instead, copied out
of the read-only mount and hashed before anything is timed.

Two environment facts are recorded rather than assumed. Kaggle's GPU kernels present
**two** T4s while the frozen 6,000 stop is a **single-T4** number, so the script pins
`CUDA_VISIBLE_DEVICES=0` and records that the second card was present and unused. And
Kaggle's image carries a different torch build from the one the gate was measured on,
so `torch.__version__`, `torch.version.cuda` and the driver go into the evidence beside
every rate.

The hardware guard runs first and names the device. On a card that is not a Tesla T4
the run is a separate measured configuration whose verdict is `REFERENCE_ONLY_DEVICE`,
and that has to be asked for on purpose.
"""
from __future__ import annotations
import argparse
import base64
import hashlib
import io
import json
from pathlib import Path
import sys
import zipfile

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.train_diffusion import load_manifest
from experiments.d1_two_t4 import package as colab_package

NOTEBOOK = 'd1-dense-qualification-kaggle.ipynb'
KERNEL = 'd1-dense-qualification.py'
METADATA = 'kernel-metadata.json'
KIT_DIR = 'd1-dense-qualification'
WORKING = '/kaggle/working'

EXTRACT = '''from pathlib import Path
import base64, hashlib, io, zipfile
base = Path("/kaggle/working") if Path("/kaggle/working").is_dir() else Path.cwd()
base.mkdir(parents=True, exist_ok=True)
root = base / "{kit}"
root.mkdir(parents=True, exist_ok=True)
blob = base64.b64decode({blob!r})
print("embedded_sha256", hashlib.sha256(blob).hexdigest())
with zipfile.ZipFile(io.BytesIO(blob)) as archive:
    archive.extractall(root / "src")
print("kit", root / "src", "committed", Path(root / "src" / "BUILD.json").is_file())
'''

DATASET = '''from pathlib import Path
base = Path("/kaggle/working") if Path("/kaggle/working").is_dir() else Path.cwd()
base.mkdir(parents=True, exist_ok=True)
root = base / "{kit}"
root.mkdir(parents=True, exist_ok=True)
# Sources come from this kernel; only the bundle comes from the dataset, which
# Kaggle mounts read-only and which is never written to.
import zipfile, io, base64
blob = base64.b64decode({blob!r})
with zipfile.ZipFile(io.BytesIO(blob)) as archive:
    archive.extractall(root / "src")
source = Path("{dataset}")
target = root / "src" / "probe-bundle"
target.mkdir(parents=True, exist_ok=True)
for path in sorted(source.iterdir()):
    if path.is_file():
        (target / path.name).write_bytes(path.read_bytes())
print("bundle from", source, "files", len(list(target.iterdir())))
'''

GUARD = '''import json, os, platform, socket, subprocess, sys, datetime, torch

build = json.loads((root / "src" / "BUILD.json").read_text())
smi = subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout
devices = [{{"name": torch.cuda.get_device_name(i),
            "capability": list(torch.cuda.get_device_capability(i)),
            "total_memory": torch.cuda.get_device_properties(i).total_memory}}
           for i in range(torch.cuda.device_count())]
REFERENCE = {reference!r}
T4 = all(d["name"] == "Tesla T4" and tuple(d["capability"]) == (7, 5) for d in devices) and bool(devices)
host = {{
    "source_commit": build.get("source_commit"),
    "embedded_sha256": build.get("embedded_sha256"),
    "device": {{"hostname": socket.gethostname(), "machine": platform.platform(),
               "cpu_count": os.cpu_count(), "python": sys.version.split()[0]}},
    "gpu": {{"devices": devices, "present": PRESENT, "visible": len(devices),
             "unused": max(0, len(PRESENT) - len(devices)), "t4": T4, "nvidia_smi": smi,
             "torch": torch.__version__, "cuda": torch.version.cuda}},
    "session": {{"provider": "Kaggle kernel", "accelerator": devices[0]["name"] if devices else None,
                "reference_device": REFERENCE,
                "recorded_utc": datetime.datetime.now(datetime.timezone.utc).isoformat()}},
}}
(root / "host.json").write_text(json.dumps(host, indent=2) + chr(10))
print(json.dumps(host["gpu"]))
assert devices, "no CUDA device: this kernel was started without an accelerator"
if not T4 and not REFERENCE:
    raise SystemExit(
        f'measured device is {{devices[0]["name"]}} {{tuple(devices[0]["capability"])}}, not a '
        'Tesla T4: the frozen 6,000 stop is a T4 number. Set REFERENCE = True in this cell to '
        'record this host as a separate configuration, which cannot clear the T4 bar.')
'''

LAUNCH = '''import subprocess, sys

# The only settings: the bundle path and the two session caps. Unchanged from the
# Colab kit; a Kaggle kernel's own timeout is not ours to extend either.
BUNDLE = root / "src" / "probe-bundle"
ATTEMPT_CAP = 1200   # recorded provider cap, seconds
JOB_CAP = 1100       # internal phase budget, seconds
WORLD_SIZE = 1       # 1 = one GPU; 2 is the documented paired-T4 option
GLOBAL_MICRO = 2     # the micro-batch the frozen gate selected on this shape
REFERENCE = {reference!r}

TASK = {task!r}
if TASK == 'amortised':
    # A named configuration with no threshold: guard and compiled over 24 timed
    # updates, so the one-time compile is amortised instead of judged inside a
    # six-update window. The frozen gate is not reproduced and no bar is attached.
    module = "experiments.d1_two_t4.amortised"
    command = [sys.executable, "-u", "-m", module, "--bundle", str(BUNDLE),
               "--out", str(root / "run"), "--micro", str(GLOBAL_MICRO)]
else:
    module = "experiments.d1_two_t4.qualify"
    command = [sys.executable, "-u", "-m", module,
               "--bundle", str(BUNDLE), "--out", str(root / "run"),
               "--world-size", str(WORLD_SIZE), "--attempt-cap", str(ATTEMPT_CAP),
               "--job-cap", str(JOB_CAP)]
command += (["--reference-device"] if REFERENCE else [])
process = subprocess.Popen(command, cwd=root / "src", stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT, text=True)
for line in process.stdout:
    print(line, end="")
print("CONTROLLER_EXIT", process.wait())
'''

SUMMARY = '''import json, zipfile
from pathlib import Path
if TASK == 'amortised':
    result = json.loads((root / "run" / "amortised.json").read_text())
    print(json.dumps({"configuration": result.get("configuration"),
                      "timed_updates": result.get("timed_updates"),
                      "conditions": result.get("conditions"), "lever": result.get("lever"),
                      "phases": result.get("phases")}, indent=2))
else:
    result = json.loads((root / "run" / "qualification.json").read_text())
    print(json.dumps(result.get("metrics", {}), indent=2))
    print(json.dumps({"verdict": result.get("verdict"), "device": result.get("device"),
                      "phases": result.get("phases")}, indent=2))
out = Path("/kaggle/working") if Path("/kaggle/working").is_dir() else Path.cwd()
evidence = out / "d1-dense-evidence.zip"
with zipfile.ZipFile(evidence, "w", zipfile.ZIP_DEFLATED) as archive:
    for path in sorted((root / "run").rglob("*")):
        if path.is_file() and path.suffix in (".json", ".log", ".txt"):
            archive.write(path, str(path.relative_to(root / "run")))
print("EVIDENCE:", evidence)
print("STATUS:", result["status"])
'''

# A Kaggle GPU kernel presents two T4s; the frozen stop is a single-T4 number. The
# pin happens before torch is imported so no context is created on the second card,
# and the cards that were present are recorded under CUDA_VISIBLE_DEVICES.
PIN = '''import os, subprocess
PRESENT = [line for line in
           subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout.splitlines()
           if line.strip()]
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
print("gpus present", len(PRESENT), PRESENT, "using 0 only")
'''

MARKDOWN = '''# D1 dense qualification on a Kaggle kernel

Same batch, same phase caps (420 s compile, 300 s throughput inside a 1,100 s job
budget), same tolerance (1e-3 relative `masked_ce`, 5e-3 `grad_norm`) and the same
frozen stop as the Colab kit. **Only the host moves.**

**One T4 is used, and the notebook says so.** A Kaggle GPU kernel presents two T4s
while the frozen 6,000 processed-token/s stop is a single-T4 number, so the kernel
pins `CUDA_VISIBLE_DEVICES=0` before torch starts and records that the second card was
present and unused. A two-GPU rate is not comparable to a one-GPU bar.

**The device is named before anything is timed.** `hardware` runs first and reads
`nvidia-smi`. A card that is not a Tesla T4 is refused unless `REFERENCE = True` is
set on purpose, and then every rate is labelled with that card and the verdict is
`REFERENCE_ONLY_DEVICE` with `clears_t4_stop: false` — **it does not clear the T4
bar.**

**The torch build is recorded beside every rate.** Kaggle's image is not the image the
gate was measured on, and a throughput number moving a percent between torch versions
is plausible and must not read as a code change.

How the bundle arrives, stated rather than assumed:

- **Embedded (default).** The fixture is inside this kernel as a base64 zip, so no
  dataset and no internet is needed. `embedded_sha256` is printed by the extract cell
  and the controller asserts the bundle hashes before any update.
- **Dataset.** For a real-token bundle too large to embed, add it as a Kaggle dataset:
  sources still come from this kernel, the bundle is copied out of `/kaggle/input`
  (read-only) into the working directory and hashed before anything is timed.

Nothing is written outside `/kaggle/working`, no package is installed and no credential
is used. The evidence zip lands in `/kaggle/working`, which Kaggle keeps as output.
'''


def _blob(bundle, meta, commit):
    files = colab_package.embedded_files(bundle, meta)
    record = colab_package.provenance_record(files)
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, 'w', zipfile.ZIP_DEFLATED) as archive:
        for name, data in sorted(files.items()):
            archive.writestr(name, data)
        archive.writestr('BUILD.json', json.dumps({'source_commit': commit, **record}))
    raw = buffer.getvalue()
    return base64.b64encode(raw).decode(), hashlib.sha256(raw).hexdigest(), record


def _prepare(bundle, dataset, reference):
    if bundle is not None and dataset is not None:
        raise ValueError('pass either an embedded bundle or a dataset, not both')
    if bundle is None and not dataset:
        raise ValueError('a dataset path is required when no bundle is embedded')
    meta = load_manifest(bundle, verify_hashes=True) if bundle is not None else None
    commit = colab_package.git_commit()
    encoded, digest, record = _blob(bundle, meta, commit)
    setup = (EXTRACT if dataset is None else DATASET).format(
        kit=KIT_DIR, blob=encoded, dataset=dataset)
    return setup, digest, commit, record


def kaggle_notebook(bundle, dataset=None, reference=False, task='qualify'):
    """The notebook form: the same cells, run by hand in a Kaggle editor."""
    setup, digest, _, record = _prepare(bundle, dataset, reference)
    return {
        'cells': [
            {'cell_type': 'markdown', 'metadata': {}, 'source': MARKDOWN.splitlines(keepends=True)},
            {'cell_type': 'code', 'metadata': {}, 'execution_count': None, 'outputs': [],
             'source': (PIN + setup).splitlines(keepends=True)},
            {'cell_type': 'code', 'metadata': {}, 'execution_count': None, 'outputs': [],
             'source': GUARD.format(reference=bool(reference)).splitlines(keepends=True)},
            {'cell_type': 'code', 'metadata': {}, 'execution_count': None, 'outputs': [],
             'source': LAUNCH.format(reference=bool(reference),
                                     task=task).splitlines(keepends=True)},
            {'cell_type': 'code', 'metadata': {}, 'execution_count': None, 'outputs': [],
             'source': SUMMARY.splitlines(keepends=True)},
        ],
        'metadata': {
            'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
            'language_info': {'name': 'python'},
            'kaggle': {'accelerator': 'GPU T4 x2', 'dataSources': [] if dataset is None else [dataset],
                       'isInternetEnabled': False},
        },
        'nbformat': 4,
        'nbformat_minor': 5,
    }, digest


def kaggle_script(bundle, dataset=None, reference=False, task='qualify'):
    """The script form a `kaggle kernels push` runs unattended, in this order."""
    setup, digest, _, record = _prepare(bundle, dataset, reference)
    body = '\n'.join((
        '#!/usr/bin/env python3',
        '"""D1 dense qualification on one Kaggle T4. Generated by kaggle.py."""',
        PIN.rstrip('\n'),
        '',
        setup.rstrip('\n'),
        '',
        GUARD.format(reference=bool(reference)).rstrip('\n'),
        '',
        LAUNCH.format(reference=bool(reference), task=task).rstrip('\n'),
        '# The controller writes qualification.json in its own finally block, so the\n'
        '# evidence is collected whether the run PASSed, rejected or failed.',
        '',
        SUMMARY.rstrip('\n'),
        '',
    ))
    compile(body, KERNEL, 'exec')
    return body, digest, record


def kernel_metadata(slug, dataset=None):
    """`kernel-metadata.json` for a private script kernel with the GPU enabled."""
    if (not slug or slug.count('/') != 1
            or any(character not in 'abcdefghijklmnopqrstuvwxyz0123456789-/'
                   for character in slug)):
        raise ValueError('expected a lowercase owner/slug id')
    return {
        'id': slug, 'title': slug.split('/', 1)[1].replace('-', ' '),
        'code_file': KERNEL, 'language': 'python', 'kernel_type': 'script',
        'is_private': True, 'enable_gpu': True, 'enable_internet': False,
        'dataset_sources': [] if dataset is None else [dataset],
        'competition_sources': [], 'kernel_sources': [], 'model_sources': [],
    }


def package(bundle, output, dataset=None, reference=False, slug='kridaydave/faaf-d1-compile',
            mode='script', task='qualify'):
    """Write the kernel directory: the script or notebook, the metadata and the record."""
    if mode not in ('script', 'notebook'):
        raise ValueError('mode must be script or notebook')
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    if mode == 'script':
        body, digest, record = kaggle_script(bundle, dataset, reference, task)
        (output/KERNEL).write_text(body)
        (output/METADATA).write_text(json.dumps(kernel_metadata(slug, dataset), indent=2) + '\n')
        artifact = KERNEL
    else:
        notebook, digest = kaggle_notebook(bundle, dataset, reference, task)
        record = None
        (output/NOTEBOOK).write_text(json.dumps(notebook, indent=1) + '\n')
        artifact = NOTEBOOK
    (output/'package.json').write_text(json.dumps({
        'schema': 'd1-dense-kaggle-package/v1', 'mode': mode, 'artifact': artifact,
        'embedded_sha256': digest, 'source_commit': colab_package.git_commit(),
        'sources_sha256': (record or {}).get('sources_sha256'),
        'git_dirty': (record or {}).get('git_dirty'),
        'bundle': 'embedded' if dataset is None else f'dataset:{dataset}',
        'reference_device': bool(reference), 'provider': 'Kaggle kernel',
        'task': task, 'gpus_pinned': 1,
        'phase_caps': ({'compile': 420, 'guard': 900, 'compiled': 900, 'job': 2400}
                       if task == 'amortised' else
                       {'compile': 420, 'throughput': 300, 'job': 1100}),
        'stop_processed_tokens_per_second': 6000.0}, indent=2) + '\n')
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', type=Path,
                        help='bundle to embed; omit with --dataset to read it from the input mount')
    parser.add_argument('--dataset', help='Kaggle dataset path holding the bundle, e.g. '
                                          '/kaggle/input/d1-probe-bundle')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--task', choices=('qualify', 'amortised'), default='qualify',
                        help='qualify runs the frozen gate batch; amortised runs the named '
                             '24-update configuration with no threshold attached')
    parser.add_argument('--mode', choices=('script', 'notebook'), default='script',
                        help='script for `kaggle kernels push`, notebook for running cells by hand')
    parser.add_argument('--slug', default='kridaydave/faaf-d1-compile',
                        help='owner/slug of the private kernel')
    parser.add_argument('--reference-device', action='store_true',
                        help='write the kernel for a non-T4 host; its verdict is '
                             'REFERENCE_ONLY_DEVICE and never clears the 6,000 T4 stop')
    args = parser.parse_args(argv)
    package(args.bundle, args.out, args.dataset, args.reference_device, args.slug, args.mode,
            args.task)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
