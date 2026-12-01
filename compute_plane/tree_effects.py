"""Bounded, symlink-safe before/after directory snapshots for per-command file attribution.

Pure observational metadata: snapshot bounds or I/O errors never abort or alter a command's
outcome or cleanup contract, and report `changed_paths_unavailable` instead of an empty list.
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import stat
import time


IGNORED_DIRS = frozenset({
    '.git', '.hg', '.svn',
    '__pycache__', '.pytest_cache', '.mypy_cache', '.ruff_cache',
    'node_modules', '.venv', 'venv', '.tox', '.nox',
    'target', 'build', 'dist', '.next', '.nuxt', '.reconciliation',
})

MAX_ENTRIES = 20000
MAX_SECONDS = 1.5
HASH_FILE_LIMIT = 262144       # 256 KiB per file
HASH_TOTAL_LIMIT = 32 * 1024 * 1024  # 32 MiB total hashed per snapshot
CHANGED_LIMIT = 200

_REPARSE_ATTR = getattr(stat, 'FILE_ATTRIBUTE_REPARSE_POINT', 0)
_O_NOFOLLOW = getattr(os, 'O_NOFOLLOW', 0)
_O_NONBLOCK = getattr(os, 'O_NONBLOCK', 0)


def _is_reparse_or_link(st) -> bool:
    if stat.S_ISLNK(st.st_mode):
        return True
    if _REPARSE_ATTR and (getattr(st, 'st_file_attributes', 0) & _REPARSE_ATTR):
        return True
    return False


def _hash_regular_file(path: str, expected_dev: int, expected_ino: int, limit: int) -> str | None:
    flags = os.O_RDONLY | getattr(os, 'O_BINARY', 0) | _O_NOFOLLOW | _O_NONBLOCK
    try:
        fd = os.open(path, flags)
    except OSError:
        return None
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            return None
        if expected_ino and (st.st_dev != expected_dev or st.st_ino != expected_ino):
            return None
        if st.st_size > limit:
            return None
        hasher = hashlib.blake2b(digest_size=16)
        remaining = limit + 1
        while remaining > 0:
            chunk = os.read(fd, min(65536, remaining))
            if not chunk:
                break
            hasher.update(chunk)
            remaining -= len(chunk)
        if remaining <= 0:
            return None
        return hasher.hexdigest()
    except OSError:
        return None
    finally:
        try:
            os.close(fd)
        except OSError:
            pass


def snapshot_tree(
    root: str | Path,
    *,
    max_entries: int = MAX_ENTRIES,
    max_seconds: float = MAX_SECONDS,
    hash_file_limit: int = HASH_FILE_LIMIT,
    hash_total_limit: int = HASH_TOTAL_LIMIT,
) -> tuple[dict[str, tuple] | None, str | None]:
    """Return `(entries, None)` mapping POSIX relative paths to fingerprints, or `(None, reason)`."""
    try:
        base = Path(root).resolve()
        if not base.is_dir():
            return None, 'root_unavailable'
    except OSError:
        return None, 'root_unavailable'

    deadline = time.monotonic() + max_seconds
    entries: dict[str, tuple] = {}
    visited = 0
    hashed_bytes = 0
    stack: list[tuple[str, str, int, int]] = [(str(base), '', 0, 0)]

    while stack:
        if time.monotonic() > deadline:
            return None, 'time_limit'
        current_dir, rel_prefix, expected_dev, expected_ino = stack.pop()
        if rel_prefix:
            try:
                dir_st = os.lstat(current_dir)
            except OSError:
                return None, 'subtree_unreadable'
            if not stat.S_ISDIR(dir_st.st_mode) or _is_reparse_or_link(dir_st):
                return None, 'directory_changed'
            if expected_ino and (dir_st.st_dev != expected_dev or dir_st.st_ino != expected_ino):
                return None, 'directory_changed'
            try:
                if not Path(current_dir).resolve().is_relative_to(base):
                    return None, 'directory_changed'
            except OSError:
                return None, 'directory_changed'
        try:
            with os.scandir(current_dir) as it:
                for entry in it:
                    visited += 1
                    if visited > max_entries:
                        return None, 'entry_limit'
                    if (visited & 255) == 0 and time.monotonic() > deadline:
                        return None, 'time_limit'
                    name = entry.name
                    try:
                        st = entry.stat(follow_symlinks=False)
                    except OSError:
                        return None, 'entry_unreadable'
                    if name in IGNORED_DIRS and stat.S_ISDIR(st.st_mode) and not _is_reparse_or_link(st):
                        continue
                    rel = f'{rel_prefix}/{name}' if rel_prefix else name
                    if _is_reparse_or_link(st):
                        try:
                            target = os.readlink(entry.path)
                        except OSError:
                            target = None
                        entries[rel] = ('link', target)
                        continue
                    if stat.S_ISDIR(st.st_mode):
                        stack.append((entry.path, rel, st.st_dev, st.st_ino))
                        continue
                    if stat.S_ISREG(st.st_mode):
                        digest = None
                        if st.st_size <= hash_file_limit and hashed_bytes + st.st_size <= hash_total_limit:
                            digest = _hash_regular_file(entry.path, st.st_dev, st.st_ino, hash_file_limit)
                            if digest is not None:
                                hashed_bytes += st.st_size
                        entries[rel] = ('file', st.st_size, st.st_mtime_ns, digest)
                    else:
                        entries[rel] = ('other', st.st_mode, st.st_mtime_ns)
        except OSError:
            return None, 'root_unreadable' if not rel_prefix else 'subtree_unreadable'
    return entries, None


def _entry_equal(a: tuple | None, b: tuple | None) -> bool:
    if a is None or b is None:
        return a is b
    if a[0] != b[0]:
        return False
    if a[0] == 'file':
        # When both snapshots computed a content digest, ignore mtime-only touches.
        if a[3] is not None and b[3] is not None:
            return a[1] == b[1] and a[3] == b[3]
        return a[1] == b[1] and a[2] == b[2]
    return a == b


def diff_trees(
    before: dict[str, tuple],
    after: dict[str, tuple],
    *,
    limit: int = CHANGED_LIMIT,
) -> dict:
    """Compute bounded sorted `changed_paths` and optional `deleted_paths`/`changed_paths_truncated`."""
    all_keys = sorted(before.keys() | after.keys())
    changed: list[str] = []
    deleted: list[str] = []
    truncated = False
    for key in all_keys:
        old = before.get(key)
        new = after.get(key)
        if _entry_equal(old, new):
            continue
        if len(changed) < limit:
            changed.append(key)
            if new is None:
                deleted.append(key)
        else:
            truncated = True
    result: dict = {'changed_paths': changed}
    if deleted:
        result['deleted_paths'] = deleted
    if truncated:
        result['changed_paths_truncated'] = True
    return result


def compare_tree_snapshot(
    root: str | Path,
    before: dict[str, tuple] | None,
    before_gap: str | None,
    *,
    max_entries: int = MAX_ENTRIES,
    max_seconds: float = MAX_SECONDS,
    limit: int = CHANGED_LIMIT,
) -> dict:
    """Take the after-snapshot and return the structured file-effect fields for a completed command."""
    if before is None:
        return {'changed_paths_unavailable': before_gap or 'before_snapshot_unavailable'}
    after, after_gap = snapshot_tree(root, max_entries=max_entries, max_seconds=max_seconds)
    if after is None:
        return {'changed_paths_unavailable': after_gap or 'after_snapshot_unavailable'}
    return diff_trees(before, after, limit=limit)
