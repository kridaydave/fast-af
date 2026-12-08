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
from experiments.d1_two_t4.qualify import STOP_PROCESSED_TOKENS_PER_SECOND

# The gate's own caps, named once so the package and the tests read the same numbers.
COMPILE_CAP = 420
THROUGHPUT_CAP = 300
AUDIT_CAP = 2400
GATE_JOB_CAP = 1100   # the gate task's phase budget, as the generated kernel states it


def amortised_caps():
    """The amortised configuration's caps, read from the module that enforces them.

    Not a copy: 630 s is the probe's 600 s ceiling plus its boot allowance, so a
    literal here would be a second place to keep right when the ceiling moves.
    """
    from experiments.d1_two_t4.amortised import JOB_CAP as amortised_job_cap
    from experiments.d1_two_t4.amortised import PHASE_CAPS as amortised_phase_caps
    return {'compile': amortised_phase_caps['compile'],
            'guard': amortised_phase_caps['guard'],
            'compiled': amortised_phase_caps['compiled'],
            'job': amortised_job_cap}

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

WEIGHTS = '''from pathlib import Path
base = Path("/kaggle/working") if Path("/kaggle/working").is_dir() else Path.cwd()
base.mkdir(parents=True, exist_ok=True)
root = base / "{kit}"
root.mkdir(parents=True, exist_ok=True)
# Sources come from this kernel. The weights arrive read-only under a dataset mount
# and are never copied, written to, or fetched: this kernel has no internet, so a
# Hub call would only fail late.
import zipfile, io, base64
blob = base64.b64decode({blob!r})
with zipfile.ZipFile(io.BytesIO(blob)) as archive:
    archive.extractall(root / "src")
mount = Path("{mount}")
present = sorted(path.name for path in mount.iterdir()
                 if (path / "config.json").is_file()) if mount.is_dir() else []
print("weights mount", mount, "models", present)
if not present:
    raise SystemExit(
        f"no model snapshot with a config.json under {mount}: add the weights dataset "
        "as a kernel source before this kernel is pushed")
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
        'Tesla T4: {claim}. Set REFERENCE = True in this cell to record this host as a separate '
        'configuration, which cannot clear the T4 bar.')
'''

LAUNCH = '''import subprocess, sys

# The only settings: the bundle path and the two session caps. Unchanged from the
# Colab kit; a Kaggle kernel's own timeout is not ours to extend either.
BUNDLE = root / "src" / "probe-bundle"
WEIGHTS = {weights!r}
ATTEMPT_CAP = 1200   # recorded provider cap, seconds
JOB_CAP = 1100       # internal phase budget, seconds
WORLD_SIZE = 1       # 1 = one GPU; 2 is the documented paired-T4 option
GLOBAL_MICRO = 2     # the micro-batch the frozen gate selected on this shape
REFERENCE = {reference!r}

TASK = {task!r}
if TASK == 'amortised':
    # A named configuration with no threshold: guard and compiled over 18 timed
    # updates, so the one-time compile is amortised instead of judged inside a
    # six-update window. The frozen gate is not reproduced and no bar is attached.
    module = "experiments.d1_two_t4.amortised"
    command = [sys.executable, "-u", "-m", module, "--bundle", str(BUNDLE),
               "--out", str(root / "run"), "--micro", str(GLOBAL_MICRO)]
elif TASK == 'decode-audit':
    # The decode-side measurement: every arm declared before the first starts, and an
    # arm that the job budget never reaches is recorded as NOT_TRIED_BUDGET, not
    # inferred. The weights are the read-only dataset mount; nothing is fetched.
    module = "experiments.d1_two_t4.decode_audit"
    command = [sys.executable, "-u", "-m", module, "--weights", str(WEIGHTS),
               "--out", str(root / "run")]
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
elif TASK == 'decode-audit':
    result = json.loads((root / "run" / "decode-audit.json").read_text())
    print(json.dumps(result.get("verdict"), indent=2))
    print(json.dumps({"status": result.get("status"), "arms": result.get("arms"),
                      "provenance": result.get("provenance")}, indent=2))
else:
    result = json.loads((root / "run" / "qualification.json").read_text())
    print(json.dumps(result.get("metrics", {}), indent=2))
    print(json.dumps({"verdict": result.get("verdict"), "device": result.get("device"),
                      "phases": result.get("phases")}, indent=2))
out = Path("/kaggle/working") if Path("/kaggle/working").is_dir() else Path.cwd()
evidence = out / ("decode-audit-evidence.zip" if TASK == 'decode-audit'
                  else "d1-dense-evidence.zip")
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

CLAIMS = {'qualify': 'the frozen 6,000 stop is a T4 number',
          'amortised': 'the frozen 6,000 stop is a T4 number',
          'decode-audit': ('the audit is a T4 measurement, and a row from another card is a '
                           'substitution rather than a T4 number')}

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

MARKDOWN_DECODE_AUDIT = '''# Decode-policy degeneration audit on a Kaggle kernel

The decode-side measurement: does the fast-af decode loop turn a frozen prompt set
into text, at which policies, and what does a fixed degeneracy screen score it? The
instrument is the one `#10` measures on Colab — same frozen prompt set, same frozen
policies, same screen — carried with this kit's provenance and evidence shape so its
rows sit beside `throughput-*.json`.

**One T4 is used, and the notebook says so.** A Kaggle GPU kernel presents two T4s, so
the kernel pins `CUDA_VISIBLE_DEVICES=0` before torch starts and records that the
second card was present and unused.

**The device is named before anything is measured.** A card that is not a Tesla T4 is
refused unless `REFERENCE = True` is set on purpose, and then the verdict is
`REFERENCE_ONLY_DEVICE`. A CPU row is a substitution, never a T4 number.

**The weights arrive read-only.** The two model repositories are a Kaggle dataset
mounted under `/kaggle/input`; the kernel has no internet and fetches nothing. The task
refuses to start if a snapshot has no `config.json`, so a mount mistake is a clear
failure rather than a late Hub error.

**What this proves and what it does not.** It measures the decode loop at the embedded
source hash, on this card, at this generation length, over a frozen prompt set. It says
nothing about training quality, nothing about the 1k-in/1k-out speed contract, and
nothing about a prompt outside that set. The only bars it quotes are the screen's own,
fixed before any of these runs; there is no quality pass/fail here and no
policy-versus-policy bar — `comparison_bar` is `NOT_SET` and says why.

Every arm is declared before the first one starts. An arm the job budget never reaches
is recorded as `NOT_TRIED_BUDGET`, with its remaining seconds; it is never inferred.

Evidence: `decode-audit.json` (the verdict and every arm's numbers), one
`decode-audit-<model>-<policy>.json` per measured arm with the raw continuations,
`hardware.json` and `host.json`.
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


def _prepare(bundle, dataset, reference, task='qualify'):
    commit = colab_package.git_commit()
    if task == 'decode-audit':
        # The audit measures a decoder, not a training batch: it has no probe bundle,
        # and the dataset it names is the weights mount rather than a bundle mount.
        if bundle is not None:
            raise ValueError('the decode audit reads its weights from a dataset mount; '
                             'pass --dataset, not --bundle')
        if not dataset:
            raise ValueError('the decode audit needs --dataset: the read-only mount holding '
                             'one snapshot directory per model id')
        encoded, digest, record = _blob(None, None, commit)
        return WEIGHTS.format(kit=KIT_DIR, blob=encoded, mount=dataset), digest, commit, record
    if bundle is not None and dataset is not None:
        raise ValueError('pass either an embedded bundle or a dataset, not both')
    if bundle is None and not dataset:
        raise ValueError('a dataset path is required when no bundle is embedded')
    meta = load_manifest(bundle, verify_hashes=True) if bundle is not None else None
    encoded, digest, record = _blob(bundle, meta, commit)
    setup = (EXTRACT if dataset is None else DATASET).format(
        kit=KIT_DIR, blob=encoded, dataset=dataset)
    return setup, digest, commit, record


def kaggle_notebook(bundle, dataset=None, reference=False, task='qualify'):
    """The notebook form: the same cells, run by hand in a Kaggle editor."""
    setup, digest, _, record = _prepare(bundle, dataset, reference, task)
    markdown = MARKDOWN_DECODE_AUDIT if task == 'decode-audit' else MARKDOWN
    return {
        'cells': [
            {'cell_type': 'markdown', 'metadata': {}, 'source': markdown.splitlines(keepends=True)},
            {'cell_type': 'code', 'metadata': {}, 'execution_count': None, 'outputs': [],
             'source': (PIN + setup).splitlines(keepends=True)},
            {'cell_type': 'code', 'metadata': {}, 'execution_count': None, 'outputs': [],
             'source': GUARD.format(reference=bool(reference),
                                    claim=CLAIMS[task]).splitlines(keepends=True)},
            {'cell_type': 'code', 'metadata': {}, 'execution_count': None, 'outputs': [],
             'source': LAUNCH.format(reference=bool(reference), task=task,
                                     weights=dataset or '').splitlines(keepends=True)},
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
    setup, digest, _, record = _prepare(bundle, dataset, reference, task)
    title = ('Decode-policy degeneration audit on one Kaggle T4' if task == 'decode-audit'
             else 'D1 dense qualification on one Kaggle T4')
    body = '\n'.join((
        '#!/usr/bin/env python3',
        f'"""{title}. Generated by kaggle.py."""',
        PIN.rstrip('\n'),
        '',
        setup.rstrip('\n'),
        '',
        GUARD.format(reference=bool(reference), claim=CLAIMS[task]).rstrip('\n'),
        '',
        LAUNCH.format(reference=bool(reference), task=task,
                      weights=dataset or '').rstrip('\n'),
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
        'bundle': 'weights-dataset' if task == 'decode-audit' else (
            'embedded' if dataset is None else f'dataset:{dataset}'),
        'reference_device': bool(reference), 'provider': 'Kaggle kernel',
        'task': task, 'gpus_pinned': 1,
        'phase_caps': (amortised_caps() if task == 'amortised' else
                       {'hardware': 60, 'audit': AUDIT_CAP} if task == 'decode-audit' else
                       {'compile': COMPILE_CAP, 'throughput': THROUGHPUT_CAP, 'job': GATE_JOB_CAP}),
        # The audit carries no throughput stop: it measures degeneracy at a fixed
        # generation length, so a processed-token rate has nothing to clear here.
        'stop_processed_tokens_per_second': (None if task == 'decode-audit'
                                             else STOP_PROCESSED_TOKENS_PER_SECOND)},
        indent=2) + '\n')
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', type=Path,
                        help='bundle to embed; omit with --dataset to read it from the input mount')
    parser.add_argument('--dataset', help='Kaggle dataset path holding the bundle, e.g. '
                                          '/kaggle/input/d1-probe-bundle')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--task', choices=('qualify', 'amortised', 'decode-audit'),
                        default='qualify',
                        help='qualify runs the frozen gate batch; amortised runs the named '
                             '18-update configuration with no threshold attached; '
                             'decode-audit runs the decode-policy degeneration audit against '
                             'a weights dataset')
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
