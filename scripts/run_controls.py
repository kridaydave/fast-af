"""Operational controls for a bounded D1 training session.

These are the operational prerequisites the ``--p1`` guard in
``scripts/train_diffusion.py`` names. None of them touches the model, the
objective or the training arithmetic:

- ``CheckpointStore`` applies a retention policy over one run directory (keep the
  last N, the best by ``val_masked_ce``, every K-th step) and prunes only after
  the newest checkpoint verifies. Writes stay atomic elsewhere: a ``.tmp`` file
  is never a readable checkpoint.
- ``ExportSink`` delivers each kept checkpoint to a directory or a command hook,
  verifies its SHA-256 and appends a manifest entry. There is no cloud SDK.
- ``WeeklyLedger`` reads the provider's quota snapshot and charges session hours
  against the renewable weekly allowance. A stage whose declared session chunk
  the remaining allowance cannot cover is refused, not warned about. A fresh
  quota window starts a fresh ledger; earlier weeks' usage is not carried.
- ``WallTimeController`` holds a session budget below the provider's 12-hour
  session cap and reports when to stop at a checkpoint boundary.

Quota accounting follows ``docs/PROJECT_PLAN.md``: the provider charges one
GPU-enabled session hour per wall-clock hour with both T4s included, so nothing
here multiplies by device count and nothing computes physical GPU-hours.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

RETENTION_SCHEMA = 'checkpoint-retention/v1'
EXPORT_SCHEMA = 'checkpoint-export/v1'
LEDGER_SCHEMA = 'weekly-quota-ledger/v1'
PROGRESS_SCHEMA = 'run-progress/v1'
CHECKPOINT_GLOB = 'checkpoint-*.pt'
SIDECAR_SUFFIX = '.sha256'
# Kaggle documents a 12-hour CPU/GPU session limit; a session budget must stop
# ahead of it, never at or past it. The controller takes the cap as a parameter,
# so another provider's session limit is passed in rather than hard-coded.
PROVIDER_SESSION_CAP_MINUTES = 720.0
# Session hours are charged in the units the provider reports.
CHARGE_KINDS = ('training', 'evaluation', 'transfer')


class ControlError(ValueError):
    """A control refused the request; the message names the failing rule."""


class QuotaExceeded(ControlError):
    """The remaining weekly allowance cannot cover the declared session chunk."""


class ExportError(ControlError):
    """A checkpoint could not be delivered or its bytes did not verify."""


def utc_now():
    """Current UTC time as an ISO-8601 string, the form the snapshots use."""
    return datetime.now(timezone.utc).isoformat()


def parse_utc(text, what='timestamp'):
    """Parse an ISO-8601 instant.

    The provider reports these in UTC and its own snapshots write them without an
    offset (``.verify/d1-t4-parallel/weekly-budget.json`` records
    ``2026-11-21T00:00:00`` for a reset documented as UTC), so a naive value is
    read as UTC rather than refused. The reading is recorded as an assumption
    beside the ledger entry, never silently.
    """
    if not isinstance(text, str) or not text:
        raise ControlError(f'{what} must be an ISO-8601 string')
    try:
        value = datetime.fromisoformat(text)
    except ValueError as error:
        raise ControlError(f'{what} is not ISO-8601: {text!r}') from error
    return value if value.tzinfo is not None else value.replace(tzinfo=timezone.utc)


def sha256_file(path):
    """SHA-256 over the file's bytes, matching ``prepare_corpus.filehash``."""
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def write_json_atomic(path, payload):
    """Write JSON through a sibling temp file, fsync, then rename."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    with open(tmp, 'w', encoding='utf-8') as stream:
        stream.write(json.dumps(payload, indent=2, sort_keys=True) + '\n')
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)


def checkpoint_step(name):
    """Step number from ``checkpoint-000250.pt``, or None for another name."""
    stem = Path(name).name
    if not stem.startswith('checkpoint-') or not stem.endswith('.pt'):
        return None
    digits = stem[len('checkpoint-'):-len('.pt')]
    return int(digits) if digits.isdigit() else None


@dataclass(frozen=True)
class RetentionPolicy:
    """Which checkpoints one run directory keeps.

    ``keep_last`` is required: without it nothing protects the checkpoint a
    resume needs. ``keep_every`` keeps steps congruent to 0 modulo K, and
    ``keep_best`` keeps the lowest ``val_masked_ce`` seen, both optional.
    """

    keep_last: int = 3
    keep_best: int = 1
    keep_every: int = 0

    def __post_init__(self):
        for name in ('keep_last', 'keep_best', 'keep_every'):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ControlError(f'{name} must be a nonnegative integer')
        if self.keep_last < 1:
            raise ControlError('keep_last must be >= 1 so a resume always has a checkpoint')


def select_retained(entries, policy):
    """Names the policy keeps, in step order.

    Entries are mappings with ``name``, ``step`` and an optional
    ``val_masked_ce``; an unscored checkpoint is never selected as best.
    """
    ordered = sorted(entries, key=lambda entry: (entry['step'], entry['name']))
    if not ordered:
        return []
    keep = {entry['name'] for entry in ordered[-policy.keep_last:]}
    if policy.keep_every:
        keep |= {entry['name'] for entry in ordered if entry['step'] % policy.keep_every == 0}
    if policy.keep_best:
        scored = sorted((entry for entry in ordered if entry.get('val_masked_ce') is not None),
                        key=lambda entry: (entry['val_masked_ce'], entry['step']))
        keep |= {entry['name'] for entry in scored[:policy.keep_best]}
    return [entry['name'] for entry in ordered if entry['name'] in keep]


class CheckpointStore:
    """The retention index and pruning pass for one run directory.

    The index records step, consumed tokens and the validation score of every
    checkpoint the run wrote, so a resumed session can still apply the policy
    to checkpoints from earlier sessions. Files on disk that the index does not
    know are adopted without a score rather than deleted.
    """

    def __init__(self, out, policy):
        self.out = Path(out)
        self.policy = policy
        self.index_path = self.out / 'retention.json'
        self.entries = {}
        self.pruned = []
        self.session_pruned = []
        self._load()

    def _load(self):
        if not self.index_path.exists():
            return
        state = json.loads(self.index_path.read_text(encoding='utf-8'))
        if not isinstance(state, dict) or state.get('schema') != RETENTION_SCHEMA:
            raise ControlError(f'not a retention index: {self.index_path}')
        for entry in state.get('entries', []):
            self.entries[entry['name']] = dict(entry)
        self.pruned = [dict(entry) for entry in state.get('pruned', [])]

    def _scan(self):
        """Adopt checkpoint files the index does not know, with no score."""
        if not self.out.is_dir():
            return
        for path in sorted(self.out.glob(CHECKPOINT_GLOB)):
            step = checkpoint_step(path.name)
            if step is None or path.name in self.entries:
                continue
            self.entries[path.name] = {'name': path.name, 'step': step,
                                       'tokens_seen': None, 'val_masked_ce': None,
                                       'exported': False}

    def record(self, name, step, tokens_seen, val_masked_ce=None):
        """Record a written checkpoint; repeated records replace the entry."""
        if checkpoint_step(name) != step:
            raise ControlError(f'checkpoint name {name!r} does not name step {step}')
        entry = self.entries.get(name, {'name': name, 'exported': False})
        entry.update({'step': step, 'tokens_seen': tokens_seen,
                      'val_masked_ce': float(val_masked_ce) if val_masked_ce is not None else None})
        self.entries[name] = entry
        self.save()
        return entry

    def mark_exported(self, name, delivered):
        """Record that a checkpoint reached the export sink."""
        entry = self.entries.get(name)
        if entry is None:
            raise ControlError(f'unknown checkpoint {name!r}')
        entry['exported'] = bool(delivered)
        self.save()

    def plan(self):
        """(kept, pruned) names for the current index, in step order."""
        self._scan()
        ordered = sorted(self.entries.values(), key=lambda entry: (entry['step'], entry['name']))
        kept = select_retained(ordered, self.policy)
        kept_set = set(kept)
        return kept, [entry['name'] for entry in ordered if entry['name'] not in kept_set]

    def apply(self, verify):
        """Prune every checkpoint the policy drops, after ``verify`` accepts the newest.

        ``verify`` receives the newest checkpoint's path and must raise if the
        file or its sidecar is broken; nothing is deleted when it does.
        """
        kept, pruned = self.plan()
        if pruned:
            newest = max(kept, key=lambda name: self.entries[name]['step'])
            verify(self.out / newest)
        for name in pruned:
            path = self.out / name
            sidecar = path.with_name(path.name + SIDECAR_SUFFIX)
            for victim in (path, sidecar):
                if victim.exists():
                    victim.unlink()
            self.entries.pop(name, None)
            self.pruned.append({'name': name, 'utc': utc_now()})
            self.session_pruned.append(name)
        self.save()
        return {'kept': kept, 'pruned': pruned}

    def summary(self):
        """What the policy kept now and what this session removed."""
        kept, _ = self.plan()
        return {'kept': kept, 'pruned': list(self.session_pruned)}

    def save(self):
        ordered = sorted(self.entries.values(), key=lambda entry: (entry['step'], entry['name']))
        write_json_atomic(self.index_path, {
            'schema': RETENTION_SCHEMA,
            'policy': {'keep_last': self.policy.keep_last, 'keep_best': self.policy.keep_best,
                       'keep_every': self.policy.keep_every},
            'entries': ordered,
            'pruned': self.pruned,
            'utc': utc_now(),
        })


@dataclass(frozen=True)
class ExportSink:
    """Where retained checkpoints go: one directory, or one command hook.

    A directory sink copies with a temp file and rename and re-hashes the copy.
    A command sink runs ``command`` with ``{path}``, ``{sha256}``, ``{name}`` and
    ``{step}`` substituted and requires exit status 0; the command is the
    operator's own transfer tool (for example an rsync or a Drive sync), so no
    cloud SDK is part of this repository.
    """

    directory: str | None = None
    command: str | None = None
    manifest: str | None = None

    def __post_init__(self):
        if (self.directory is None) == (self.command is None):
            raise ControlError('an export sink takes exactly one of directory or command')
        if self.command is not None:
            if '{path}' not in self.command:
                raise ControlError('the export command must name the checkpoint as {path}')
            if not self.manifest:
                raise ControlError('a command sink needs an explicit manifest path')
        elif not self.manifest:
            object.__setattr__(self, 'manifest', str(Path(self.directory or '.') / 'manifest.json'))

    @property
    def manifest_path(self):
        assert self.manifest is not None
        return Path(self.manifest)

    def describe(self):
        return {'kind': 'directory' if self.directory else 'command',
                'directory': self.directory,
                'command': None if self.command is None else '<command>',
                'manifest': str(self.manifest_path)}

    def export(self, path, *, step, tokens_seen, sha256=None):
        """Deliver one checkpoint and append its manifest entry."""
        path = Path(path)
        if not path.is_file():
            raise ExportError(f'no checkpoint to export: {path}')
        digest = sha256_file(path)
        if sha256 is not None and sha256 != digest:
            raise ExportError(f'checkpoint checksum mismatch before export: {path}')
        entry = {'name': path.name, 'step': step, 'tokens_seen': tokens_seen,
                 'size_bytes': path.stat().st_size, 'sha256': digest,
                 'exported_utc': utc_now(), 'delivered': False}
        if self.directory is not None:
            destination = Path(self.directory)
            destination.mkdir(parents=True, exist_ok=True)
            tmp = destination / (path.name + '.tmp')
            data = path.read_bytes()
            with open(tmp, 'wb') as stream:
                stream.write(data)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(tmp, destination / path.name)
            if sha256_file(destination / path.name) != digest:
                raise ExportError(f'exported checkpoint does not verify: {destination / path.name}')
            entry.update({'delivered': True, 'location': str(destination / path.name)})
        else:
            assert self.command is not None
            rendered = (self.command.replace('{path}', str(path))
                        .replace('{sha256}', digest).replace('{name}', path.name)
                        .replace('{step}', str(step)))
            completed = subprocess.run(rendered, shell=True, text=True,
                                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            entry['location'] = rendered
            entry['exit_code'] = completed.returncode
            if completed.returncode != 0:
                self._append(entry)
                raise ExportError(f'export command failed with {completed.returncode}: '
                                  f'{completed.stdout.strip()[-400:]}')
            entry['delivered'] = True
        self._append(entry)
        return entry

    def _append(self, entry):
        manifest = self.manifest_path
        state = {'schema': EXPORT_SCHEMA, 'sink': self.describe(), 'entries': []}
        if manifest.exists():
            state = json.loads(manifest.read_text(encoding='utf-8'))
            if state.get('schema') != EXPORT_SCHEMA:
                raise ExportError(f'not an export manifest: {manifest}')
        state['entries'] = [item for item in state['entries'] if item['name'] != entry['name']]
        state['entries'].append(entry)
        state['entries'].sort(key=lambda item: item['step'])
        state['utc'] = utc_now()
        write_json_atomic(manifest, state)

    def verify(self):
        """Re-hash every manifest entry the sink holds.

        A directory sink verifies its own copies. A command sink cannot: the
        delivered bytes are outside this process, so its entries report as
        unverifiable unless the operator records a directory to check.
        """
        manifest = self.manifest_path
        if not manifest.exists():
            return {'ok': [], 'missing': [], 'mismatched': [], 'unverifiable': []}
        state = json.loads(manifest.read_text(encoding='utf-8'))
        report = {'ok': [], 'missing': [], 'mismatched': [], 'unverifiable': []}
        for entry in state.get('entries', []):
            if self.directory is None:
                report['unverifiable'].append(entry['name'])
                continue
            path = Path(self.directory) / entry['name']
            if not path.exists():
                report['missing'].append(entry['name'])
            elif sha256_file(path) != entry['sha256']:
                report['mismatched'].append(entry['name'])
            else:
                report['ok'].append(entry['name'])
        return report


DEFAULT_PROVIDER = 'kaggle'
DEFAULT_UNIT = 'GPU-enabled session wall-clock hours'
# Every reader takes the raw JSON object and the path it came from.
SNAPSHOT_READERS = {}


def register_snapshot_reader(name):
    """Register a snapshot reader under a format name.

    A provider whose quota file has its own shape registers a reader here and is
    charged by the same ledger: the format is a name, never an assumption.
    """
    def register(func):
        SNAPSHOT_READERS[name] = func
        return func
    return register


def get_snapshot_reader(name):
    """The reader registered for a format name."""
    try:
        return SNAPSHOT_READERS[name]
    except KeyError:
        raise ControlError(f'unknown quota snapshot format {name!r}; registered: '
                           f'{sorted(SNAPSHOT_READERS)}') from None


@dataclass(frozen=True)
class QuotaSnapshot:
    """One provider reading of an allowance and its usage.

    ``unit`` is the provider's own planning unit and is copied into the ledger,
    so the same ledger never mixes two providers' units. There is no device-count
    multiplier anywhere: one session hour is one hour of the allowance.
    """

    allowed_hours: float
    used_hours: float
    reserved_hours: float = 0.0
    next_reset_utc: str = ''
    checked_utc: str | None = None
    source: str | None = None
    provider: str = DEFAULT_PROVIDER
    unit: str = DEFAULT_UNIT
    format: str = 'kaggle-weekly'

    def __post_init__(self):
        for name in ('allowed_hours', 'used_hours', 'reserved_hours'):
            value = getattr(self, name)
            if not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                raise ControlError(f'quota snapshot {name} must be finite and >= 0')
        if self.allowed_hours <= 0:
            raise ControlError('quota snapshot allowed_hours must be > 0')
        if not isinstance(self.provider, str) or not self.provider:
            raise ControlError('quota snapshot provider must be a non-empty string')
        if not isinstance(self.unit, str) or not self.unit:
            raise ControlError('quota snapshot unit must name the provider\'s billing unit')
        parse_utc(self.next_reset_utc, 'quota snapshot next_reset_utc')
        if self.checked_utc is not None:
            parse_utc(self.checked_utc, 'quota snapshot checked_utc')

    @property
    def reset_utc_assumed(self):
        """True when the provider's reset time carried no offset and was read as UTC."""
        return datetime.fromisoformat(self.next_reset_utc).tzinfo is None

    @property
    def remaining_hours(self):
        """Allowance not yet used or reserved by the provider, after this snapshot."""
        return max(0.0, float(self.allowed_hours) - float(self.used_hours) - float(self.reserved_hours))


_SNAPSHOT_FIELDS = {
    'allowed': ('allowed_weekly_hours', 'weekly_allowed_h', 'quota_allowed_h', 'allowed_hours'),
    'used': ('used_this_week_hours', 'weekly_used_h', 'quota_used_h', 'used_hours'),
    'reserved': ('provider_reserved_hours', 'provider_reserved_h', 'quota_reserved_h',
                 'reserved_hours'),
    'reset': ('next_reset_utc', 'refresh_utc', 'reset_utc'),
    'checked': ('checked_utc', 'utc'),
}


def _first(mapping, names):
    for name in names:
        if name in mapping:
            return mapping[name]
    return None


def _body(raw, path):
    if not isinstance(raw, dict):
        raise ControlError(f'quota snapshot must be a JSON object: {path}')
    body = raw.get('snapshot') if isinstance(raw.get('snapshot'), dict) else raw
    assert isinstance(body, dict)
    return body


def _snapshot_times(body, path):
    reset = _first(body, _SNAPSHOT_FIELDS['reset'])
    if reset is None:
        raise ControlError(f'quota snapshot has no next reset time, so it cannot seed a ledger: '
                           f'{path}')
    return str(reset), _first(body, _SNAPSHOT_FIELDS['checked'])


@register_snapshot_reader('kaggle-weekly')
def _read_kaggle_weekly(raw, path):
    """The Kaggle weekly allowance.

    ``.verify/d1-t4-parallel/weekly-budget.json`` nests the reading under
    ``snapshot``; ``weekly-quota.json`` and ``current-quota.json`` are flat. The
    allowance is Kaggle GPU-enabled session wall-clock hours, charged once with
    both T4s participating, and the window is renewable weekly.
    """
    body = _body(raw, path)
    allowed = _first(body, _SNAPSHOT_FIELDS['allowed'])
    used = _first(body, _SNAPSHOT_FIELDS['used'])
    reserved = _first(body, _SNAPSHOT_FIELDS['reserved'])
    if allowed is None or used is None:
        raise ControlError(f'quota snapshot has no allowance or usage: {path}')
    reset, checked = _snapshot_times(body, path)
    return QuotaSnapshot(allowed_hours=float(allowed), used_hours=float(used),
                         reserved_hours=0.0 if reserved is None else float(reserved),
                         next_reset_utc=reset,
                         checked_utc=None if checked is None else str(checked),
                         source=str(path), provider=DEFAULT_PROVIDER, unit=DEFAULT_UNIT,
                         format='kaggle-weekly')


@register_snapshot_reader('provider-line')
def _read_provider_line(raw, path):
    """One provider's own quota line, tagged with its provider and unit.

    A Colab usage line is charged exactly like the Kaggle weekly one, into its
    own ledger: ``provider`` and ``unit`` say whose hours these are, and
    ``next_reset_utc`` says when the allowance renews.
    """
    body = _body(raw, path)
    provider = _first(body, ('provider',))
    unit = _first(body, ('unit',))
    if provider is None or unit is None:
        raise ControlError(f'a provider-line snapshot names its provider and unit: {path}')
    allowed = _first(body, _SNAPSHOT_FIELDS['allowed'])
    used = _first(body, _SNAPSHOT_FIELDS['used'])
    reserved = _first(body, _SNAPSHOT_FIELDS['reserved'])
    if allowed is None or used is None:
        raise ControlError(f'quota snapshot has no allowance or usage: {path}')
    reset, checked = _snapshot_times(body, path)
    return QuotaSnapshot(allowed_hours=float(allowed), used_hours=float(used),
                         reserved_hours=0.0 if reserved is None else float(reserved),
                         next_reset_utc=reset,
                         checked_utc=None if checked is None else str(checked),
                         source=str(path), provider=str(provider), unit=str(unit),
                         format='provider-line')


def _detect_format(raw, path):
    body = _body(raw, path)
    if 'provider' in body:
        return 'provider-line'
    if isinstance(raw.get('snapshot'), dict):
        return 'kaggle-weekly'
    return 'kaggle-weekly'


def read_quota_snapshot(path, format=None):
    """Read a provider quota snapshot through the reader for its format.

    ``format=None`` (or ``'auto'``) detects the shape: a line naming its
    ``provider`` is read as a provider line, anything else as the Kaggle weekly
    allowance. A reading with no next reset time cannot seed a ledger and is
    refused, because usage would never renew.
    """
    path = Path(path)
    raw = json.loads(path.read_text(encoding='utf-8'))
    name = _detect_format(raw, path) if format in (None, 'auto') else str(format)
    return get_snapshot_reader(name)(raw, path)


class WeeklyLedger:
    """Charges session hours against one renewable weekly allowance.

    The ledger is keyed by the provider's next reset time. A different window
    discards the stored entries: the weekly allowance is renewable, so earlier
    weeks' usage never reduces this week's. Provider-reported usage is read from
    the snapshot at session start and is never inferred from local events.
    """

    def __init__(self, path, snapshot, readonly=False):
        self.path = Path(path)
        self.snapshot = snapshot
        self.readonly = bool(readonly)
        self.renewed = False
        self.state = self._load()
        if self.renewed and not self.readonly:
            # Persist the new window at once so a crash cannot resurrect the
            # previous week's charges under this window's reset time.
            self.save()

    def _fresh(self):
        return {'schema': LEDGER_SCHEMA, 'window': self.snapshot.next_reset_utc,
                'provider': self.snapshot.provider, 'unit': self.snapshot.unit,
                'snapshot_format': self.snapshot.format,
                'window_reset_utc_assumed': self.snapshot.reset_utc_assumed,
                'window_reset_utc': self.snapshot.next_reset_utc,
                'checked_utc': self.snapshot.checked_utc,
                'allowed_hours': float(self.snapshot.allowed_hours),
                'provider_used_hours': float(self.snapshot.used_hours),
                'provider_reserved_hours': float(self.snapshot.reserved_hours),
                'entries': [], 'previous_windows': []}

    def _load(self):
        if not self.path.exists():
            return self._fresh()
        state = json.loads(self.path.read_text(encoding='utf-8'))
        if not isinstance(state, dict) or state.get('schema') != LEDGER_SCHEMA:
            raise ControlError(f'not a quota ledger: {self.path}')
        if state.get('provider') != self.snapshot.provider or state.get('unit') != self.snapshot.unit:
            # Two providers' units never share a ledger: their hours are not the
            # same quantity and the provider counters are separate.
            raise ControlError(f'the ledger at {self.path} holds {state.get("provider")!r} '
                               f'{state.get("unit")!r}, not {self.snapshot.provider!r} '
                               f'{self.snapshot.unit!r}')
        if state.get('window') != self.snapshot.next_reset_utc:
            self.renewed = True
            fresh = self._fresh()
            fresh['previous_windows'] = state.get('previous_windows', []) + [
                {'window': state.get('window'),
                 'charged_hours': sum(entry['hours'] for entry in state.get('entries', [])
                                      if entry.get('state') == 'charged')}]
            return fresh
        state.update({'allowed_hours': float(self.snapshot.allowed_hours),
                      'provider_used_hours': float(self.snapshot.used_hours),
                      'provider_reserved_hours': float(self.snapshot.reserved_hours),
                      'checked_utc': self.snapshot.checked_utc})
        return state

    def _total(self, state):
        # Refused stages are recorded for audit and consume no allowance.
        return sum(entry['hours'] for entry in self.state['entries'] if entry.get('state') == state)

    @property
    def charged_hours(self):
        return self._total('charged')

    @property
    def reserved_hours(self):
        return self._total('reserved')

    @property
    def remaining_hours(self):
        """Allowance left after provider usage, local charges and reservations."""
        return max(0.0, float(self.snapshot.allowed_hours) - float(self.snapshot.used_hours)
                   - float(self.snapshot.reserved_hours) - self.charged_hours - self.reserved_hours)

    def _validate_admission(self, hours, kind):
        if kind not in CHARGE_KINDS:
            raise ControlError(f'charge kind must be one of {CHARGE_KINDS}')
        if not isinstance(hours, (int, float)) or not math.isfinite(hours) or hours <= 0:
            raise ControlError('a declared session chunk must be a positive number of hours')

    def _refusal(self, label, hours):
        return (f'refusing session {label!r}: the declared {hours:.4f} h chunk exceeds the '
                f'{self.remaining_hours:.4f} h left in the weekly allowance (allowed '
                f'{self.snapshot.allowed_hours:.2f} h, provider used '
                f'{self.snapshot.used_hours:.4f} h, provider reserved '
                f'{self.snapshot.reserved_hours:.4f} h, charged {self.charged_hours:.4f} h, '
                f'reserved {self._total("reserved"):.4f} h; next reset '
                f'{self.snapshot.next_reset_utc})')

    def check(self, label, hours, kind='training'):
        """Refuse an unfunded stage without writing anything; the read-only path."""
        self._validate_admission(hours, kind)
        if hours > self.remaining_hours:
            raise QuotaExceeded(self._refusal(label, hours))

    def admit(self, label, hours, kind='training'):
        """Reserve a declared session chunk, refusing when it does not fit."""
        self._validate_admission(hours, kind)
        # Re-admitting the same session replaces its reservation rather than
        # charging the same job twice, so a crash followed by a resume does not
        # double-debit the allowance.
        self.state['entries'] = [entry for entry in self.state['entries']
                                 if not (entry['label'] == label and entry.get('state') == 'reserved')]
        if hours > self.remaining_hours:
            self.state['entries'].append({'label': label, 'kind': kind, 'hours': float(hours),
                                          'state': 'refused', 'utc': utc_now()})
            self.save()
            raise QuotaExceeded(self._refusal(label, hours))
        entry = {'label': label, 'kind': kind, 'hours': float(hours), 'state': 'reserved',
                 'utc': utc_now()}
        self.state['entries'].append(entry)
        self.save()
        return entry

    def labels(self, state):
        return {entry['label'] for entry in self.state['entries'] if entry.get('state') == state}

    def settle(self, label, hours, parts=None, failed=False):
        """Replace a session's reservation with its actual charge.

        The session is charged once, in provider wall-clock units; ``parts``
        records how the hour split across training, evaluation and transfer
        without charging those again.
        """
        if parts is not None:
            unknown = set(parts) - set(CHARGE_KINDS)
            if unknown:
                raise ControlError(f'unknown charge parts: {sorted(unknown)}')
            if any(not math.isfinite(value) or value < 0 for value in parts.values()):
                raise ControlError('charge parts must be finite and >= 0')
            total = sum(float(value) for value in parts.values())
            if abs(total - hours) > 1e-6:
                raise ControlError('charge parts must sum to the session hours')
        if not math.isfinite(hours) or hours < 0:
            raise ControlError('a session charge must be finite and >= 0')
        self.state['entries'] = [entry for entry in self.state['entries']
                                 if not (entry['label'] == label and entry.get('state') == 'reserved')]
        entry = {'label': label, 'kind': 'failed' if failed else 'training', 'hours': float(hours),
                 'state': 'charged', 'utc': utc_now()}
        if parts is not None:
            entry['parts'] = {key: float(value) for key, value in parts.items()}
        self.state['entries'].append(entry)
        self.save()
        return entry

    def save(self):
        if self.readonly:
            raise ControlError(f'this weekly quota ledger is read-only: {self.path}')
        self.state['utc'] = utc_now()
        self.state['remaining_hours'] = self.remaining_hours
        write_json_atomic(self.path, self.state)


class WallTimeController:
    """A session budget that stops at a checkpoint boundary below the provider cap.

    ``cap_minutes`` is the provider's own per-session limit and stays the
    caller's: the Kaggle runtime documents 720 minutes, another provider brings
    its own. The controller is runner-side and provider-agnostic: it only knows a
    budget, a clock and the cap it must stop ahead of.
    """

    def __init__(self, max_minutes, clock=time.monotonic, cap_minutes=PROVIDER_SESSION_CAP_MINUTES):
        if not isinstance(max_minutes, (int, float)) or not math.isfinite(max_minutes) \
                or max_minutes <= 0:
            raise ControlError('max_session_minutes must be a positive number of minutes')
        if not isinstance(cap_minutes, (int, float)) or not math.isfinite(cap_minutes) \
                or cap_minutes <= 0:
            raise ControlError('the provider session cap must be a positive number of minutes')
        if max_minutes >= cap_minutes:
            raise ControlError(f'max_session_minutes must stay below the '
                               f'{cap_minutes:.0f}-minute provider session cap, '
                               f'so a session can stop before the provider ends it')
        self.max_minutes = float(max_minutes)
        self.cap_minutes = float(cap_minutes)
        self.clock = clock
        self.started = float(clock())
        self.marked = self.started

    @property
    def budget_seconds(self):
        return self.max_minutes * 60.0

    def elapsed_seconds(self):
        return float(self.clock()) - self.started

    def interval_seconds(self):
        """Seconds since the previous checkpoint boundary."""
        return float(self.clock()) - self.marked

    def mark(self):
        """Record that a checkpoint boundary was just written."""
        self.marked = float(self.clock())

    def should_stop(self, seconds_per_interval):
        """True when the next interval would cross the budget."""
        return self.elapsed_seconds() + max(0.0, float(seconds_per_interval)) > self.budget_seconds

    def describe(self):
        return {'max_session_minutes': self.max_minutes,
                'provider_session_cap_minutes': self.cap_minutes,
                'elapsed_seconds': round(self.elapsed_seconds(), 3),
                'budget_seconds': self.budget_seconds}


def write_run_progress(out, *, bundle, label, **fields):
    """Write the resume record a stopped or finished session leaves behind."""
    state = {'schema': PROGRESS_SCHEMA, 'session': label, 'bundle': bundle,
             'utc': utc_now(), **fields}
    path = Path(out) / 'run-progress.json'
    write_json_atomic(path, state)
    return path
