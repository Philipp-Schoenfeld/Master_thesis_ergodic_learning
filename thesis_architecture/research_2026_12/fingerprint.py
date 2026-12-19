"""Configuration fingerprints, run manifests and resume refusal (plan P11, spec 3a.12).

Every experiment writes into its own directory with a ``manifest.json``. The manifest holds
the *identity* of the run (everything that changes the numbers) and informational fields
(git commit, timestamps, resume history):

identity (compared on resume, hashed into ``fingerprint``):
    - ``config``       experiment configuration: methods, solver and parameters, observation
                       settings, seeds, budgets, shape set ... (any JSON-serializable dict)
    - ``checkpoints``  sha256 of every model checkpoint file used
    - ``code``         sha256 of the source files whose behaviour determines the numbers
                       (explicit list, e.g. the runner, belief, solver modules)

informational (recorded, not compared):
    - ``git``          commit and dirty flag at creation, plus one entry per resume

Decision (logged in decisions.md): the git commit is *not* part of the identity. Workers
commit STATUS.md and reports every session, so a commit-based identity would refuse every
legitimate resume. Code identity comes from hashing the numerically relevant files instead.

``prepare_run_dir`` checks compatibility **before** anything is written: an existing
manifest with a different fingerprint raises ``IncompatibleResumeError`` and the directory
stays untouched.
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import math
import pathlib
import subprocess
from typing import Iterable, Mapping

__all__ = ['IncompatibleResumeError', 'RunDirExistsError', 'canonical_json', 'file_sha256',
           'git_state', 'build_identity', 'fingerprint_of', 'prepare_run_dir', 'diff_identity',
           'MANIFEST_NAME']

MANIFEST_NAME = 'manifest.json'
_HASH_CACHE: dict[tuple, str] = {}


class IncompatibleResumeError(RuntimeError):
    """The run directory belongs to a different configuration."""


class RunDirExistsError(RuntimeError):
    """The run directory exists but ``resume`` was not requested."""


def _normalize(obj):
    """Turn numpy scalars/arrays, tuples, sets and paths into plain JSON types."""
    try:
        import numpy as np
        if isinstance(obj, np.generic):
            obj = obj.item()
        elif isinstance(obj, np.ndarray):
            obj = obj.tolist()
    except ImportError:  # pragma: no cover
        pass
    if isinstance(obj, Mapping):
        return {str(k): _normalize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_normalize(v) for v in obj]
    if isinstance(obj, (set, frozenset)):
        return sorted(_normalize(v) for v in obj)
    if isinstance(obj, pathlib.PurePath):
        return obj.as_posix()
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            return repr(obj)
        return float(repr(obj))  # stable round trip
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    raise TypeError(f'not fingerprintable: {type(obj).__name__} ({obj!r})')


def canonical_json(obj) -> str:
    """Deterministic JSON (sorted keys, no whitespace) used for hashing."""
    return json.dumps(_normalize(obj), sort_keys=True, separators=(',', ':'), ensure_ascii=True)


def file_sha256(path, chunk: int = 1 << 20) -> str:
    """sha256 of a file's content; cached per (path, size, mtime) within the process."""
    p = pathlib.Path(path).resolve()
    st = p.stat()
    key = (str(p), st.st_size, st.st_mtime_ns)
    if key in _HASH_CACHE:
        return _HASH_CACHE[key]
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for block in iter(lambda: f.read(chunk), b''):
            h.update(block)
    _HASH_CACHE[key] = h.hexdigest()
    return _HASH_CACHE[key]


def git_state(repo=None) -> dict:
    """Current commit and whether tracked files are modified. Never raises."""
    cwd = str(repo) if repo else str(pathlib.Path(__file__).resolve().parent)
    try:
        commit = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=cwd, capture_output=True,
                                text=True, timeout=20).stdout.strip()
        dirty = bool(subprocess.run(['git', 'status', '--porcelain', '--untracked-files=no'],
                                    cwd=cwd, capture_output=True, text=True,
                                    timeout=20).stdout.strip())
        return dict(commit=commit or None, dirty=dirty)
    except (OSError, subprocess.SubprocessError):
        return dict(commit=None, dirty=None)


def _labelled_hashes(files: Iterable | Mapping | None) -> dict:
    if not files:
        return {}
    if isinstance(files, Mapping):
        items = files.items()
    else:
        items = ((pathlib.Path(f).name, f) for f in files)
    out = {}
    for label, f in items:
        if str(label) in out:
            raise ValueError(f'duplicate label {label!r}; pass a dict label -> path')
        out[str(label)] = file_sha256(f)
    return out


def build_identity(config: Mapping, checkpoints=None, code_files=None) -> dict:
    """Identity block of a manifest. ``checkpoints``/``code_files``: list of paths (labelled by
    file name) or dict label -> path."""
    return dict(config=_normalize(config), checkpoints=_labelled_hashes(checkpoints),
                code=_labelled_hashes(code_files))


def fingerprint_of(identity: Mapping) -> str:
    return hashlib.sha256(canonical_json(identity).encode('ascii')).hexdigest()


def diff_identity(a: Mapping, b: Mapping, prefix: str = '') -> list[str]:
    """Human-readable list of differing keys between two identity blocks."""
    out = []
    for k in sorted(set(a) | set(b)):
        key = f'{prefix}{k}'
        if k not in a:
            out.append(f'{key}: missing in existing manifest')
        elif k not in b:
            out.append(f'{key}: missing in new configuration')
        elif isinstance(a[k], Mapping) and isinstance(b[k], Mapping):
            out.extend(diff_identity(a[k], b[k], key + '.'))
        elif canonical_json(a[k]) != canonical_json(b[k]):
            out.append(f'{key}: {a[k]!r} -> {b[k]!r}')
    return out


def _now() -> str:
    return _dt.datetime.now().isoformat(timespec='seconds')


def prepare_run_dir(out_dir, config: Mapping, checkpoints=None, code_files=None,
                    resume: bool = False, extra: Mapping | None = None) -> dict:
    """Create or resume a run directory. Returns the manifest dict.

    - Directory without manifest (or missing): created, manifest written.
    - Manifest present and ``resume`` False: ``RunDirExistsError`` (nothing written).
    - Manifest present, ``resume`` True, fingerprint differs: ``IncompatibleResumeError``
      listing the differences (nothing written).
    - Manifest present, ``resume`` True, fingerprint equal: a resume entry (time, git state)
      is appended to the manifest.

    A non-empty directory without a manifest is refused as well (unknown content).
    """
    out = pathlib.Path(out_dir)
    identity = build_identity(config, checkpoints, code_files)
    fp = fingerprint_of(identity)
    man_path = out / MANIFEST_NAME
    if man_path.is_file():
        existing = json.loads(man_path.read_text(encoding='utf-8'))
        if not resume:
            raise RunDirExistsError(f'{out} already holds a run; pass resume=True or use a new directory')
        if existing.get('fingerprint') != fp:
            diffs = diff_identity(existing.get('identity', {}), identity)
            raise IncompatibleResumeError(
                f'{out}: configuration differs from the existing run, refusing to resume:\n  '
                + '\n  '.join(diffs or ['(fingerprint differs)']))
        existing.setdefault('resumes', []).append(dict(time=_now(), git=git_state()))
        man_path.write_text(json.dumps(existing, indent=2, sort_keys=True), encoding='utf-8')
        return existing
    if out.exists() and any(out.iterdir()):
        raise RunDirExistsError(f'{out} is not empty and has no {MANIFEST_NAME}; refusing to write')
    out.mkdir(parents=True, exist_ok=True)
    manifest = dict(fingerprint=fp, identity=identity, created=_now(), git=git_state(),
                    resumes=[], extra=_normalize(extra or {}))
    man_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding='utf-8')
    return manifest
