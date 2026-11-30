"""OS-level filesystem confinement for implementer file tools (TCP-04 / relay-confinement).

Executes implementer repository file operations (`list`, `read`, `stat_sha256`, `write`,
`delete`, `rename`) inside a real OS sandbox rather than the host Python process:
- Windows 11 (`windows-mxc`): Windows Process Security Environment (`WindowsMxcProfile` /
  `MxcPolicy`) granting access only to the exact target path(s) for each operation and
  explicitly denying `.git` and declared secret paths at the kernel level.
- Windows (`windows-lpac`): Disposable Less Privileged AppContainer (`AppContainerProfile`)
  granting least-privilege ACLs only to the exact single target path(s) per operation and
  revoking every granted ACE in `finally:` and `close()`. Because Windows AppContainers
  are default-deny and no ACE is ever placed on `.git`, sibling files, or outside paths,
  any access outside the exact target returns `PermissionError` from the kernel.
- Linux (`linux-bwrap`): Bubblewrap (`LinuxBwrapProfile` / `BwrapPolicy`) with unshared
  user/PID/IPC/net namespaces, seccomp BPF, `--cap-drop ALL`, `prlimit`, exact path binds,
  and mode-000 masks on `.git` and declared secret paths.

There is never a silent downgrade to unconfined host I/O when a backend is requested or
unavailable.
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import posixpath
import shutil
import stat
import subprocess
import sys
import tempfile
from uuid import uuid4

from .managed_process import run_process
from .native_journal import io_path
from .workspace import isolated_child_environment

FILE_CONFINEMENT_BACKENDS = ('windows-mxc', 'windows-lpac', 'linux-bwrap')
_DEFAULT_TIMEOUT = 15
_MAX_IO_BYTES = 16 * 1024 * 1024  # accommodates base64-encoded 8 MiB reads + JSON envelope
_EMPTY_SHA256 = hashlib.sha256(b'').hexdigest()

_WORKER_SOURCE = r'''import base64, hashlib, json, os, stat, sys

REPARSE = getattr(stat, 'FILE_ATTRIBUTE_REPARSE_POINT', 0)
O_BIN = getattr(os, 'O_BINARY', 0)
O_NOFOL = getattr(os, 'O_NOFOLLOW', 0)


def _check_safe(path, *, is_dir=False, check_hardlink=False):
    info = os.lstat(path)
    if stat.S_ISLNK(info.st_mode):
        raise ValueError('repository_link_forbidden')
    if REPARSE and (getattr(info, 'st_file_attributes', 0) & REPARSE):
        raise ValueError('repository_link_forbidden')
    if is_dir:
        if not stat.S_ISDIR(info.st_mode):
            raise ValueError('directory_required')
    else:
        if not stat.S_ISREG(info.st_mode):
            raise ValueError('regular_file_required')
        if check_hardlink and info.st_nlink != 1:
            raise ValueError('repository_hardlink_forbidden')
    return info


def _read_regular(path, max_bytes):
    before = _check_safe(path, is_dir=False, check_hardlink=True)
    if before.st_size > max_bytes:
        raise ValueError('file_too_large_request_another_source')
    fd = os.open(path, os.O_RDONLY | O_BIN | O_NOFOL)
    try:
        finfo = os.fstat(fd)
        if not stat.S_ISREG(finfo.st_mode):
            raise ValueError('regular_file_required')
        if finfo.st_nlink != 1:
            raise ValueError('repository_hardlink_forbidden')
        if (finfo.st_ino, finfo.st_dev) != (before.st_ino, before.st_dev):
            raise ValueError('source_changed_read_again')
        chunks = []
        total = 0
        while True:
            chunk = os.read(fd, min(65536, max_bytes - total + 1))
            if not chunk:
                break
            total += len(chunk)
            if total > max_bytes:
                raise ValueError('file_too_large_request_another_source')
            chunks.append(chunk)
    finally:
        os.close(fd)
    data = b''.join(chunks)
    return data, hashlib.sha256(data).hexdigest(), before


def _write_exact(path, expected_sha256, data, max_bytes):
    if len(data) > max_bytes:
        raise ValueError('edited_file_too_large')
    before = _check_safe(path, is_dir=False, check_hardlink=True)
    fd = os.open(path, os.O_RDWR | O_BIN | O_NOFOL)
    try:
        finfo = os.fstat(fd)
        if not stat.S_ISREG(finfo.st_mode):
            raise ValueError('regular_file_required')
        if finfo.st_nlink != 1:
            raise ValueError('repository_hardlink_forbidden')
        if (finfo.st_ino, finfo.st_dev) != (before.st_ino, before.st_dev):
            raise ValueError('source_changed_before_write')
        chunks = []
        total = 0
        while True:
            chunk = os.read(fd, 65536)
            if not chunk:
                break
            total += len(chunk)
            if total > max_bytes:
                raise ValueError('file_too_large_request_another_source')
            chunks.append(chunk)
        original = b''.join(chunks)
        current_sha = hashlib.sha256(original).hexdigest()
        if current_sha != expected_sha256:
            raise ValueError('source_changed_before_write')
        try:
            os.lseek(fd, 0, os.SEEK_SET)
            view = memoryview(data)
            written = 0
            while written < len(view):
                n = os.write(fd, view[written:])
                if n <= 0:
                    raise OSError('short_write')
                written += n
            os.ftruncate(fd, len(data))
            os.fsync(fd)
        except BaseException:
            # Roll back partial in-place overwrite so a mid-write I/O error never corrupts the original file.
            try:
                os.lseek(fd, 0, os.SEEK_SET)
                orig_view = memoryview(original)
                restored = 0
                while restored < len(orig_view):
                    n = os.write(fd, orig_view[restored:])
                    if n <= 0:
                        break
                    restored += n
                os.ftruncate(fd, len(original))
                os.fsync(fd)
            except OSError:
                pass
            raise
    finally:
        os.close(fd)
    return hashlib.sha256(data).hexdigest()


def main():
    req = json.loads(sys.stdin.buffer.read().decode('utf-8'))
    op = req['op']
    max_bytes = int(req.get('max_bytes', 8 * 1024 * 1024))
    if op == 'list':
        target = req['path']
        _check_safe(target, is_dir=True)
        names = []
        with os.scandir(target) as it:
            for entry in it:
                if entry.name == '.git':
                    continue
                is_dir = entry.is_dir(follow_symlinks=False)
                names.append(entry.name + ('/' if is_dir else ''))
        names.sort()
        out = {'ok': True, 'entries': names[:200], 'truncated': len(names) > 200}
    elif op == 'read':
        target = req['path']
        try:
            data, sha, _ = _read_regular(target, max_bytes)
        except FileNotFoundError:
            out = {'ok': True, 'exists': False}
        else:
            out = {'ok': True, 'exists': True, 'sha256': sha,
                   'b64': base64.b64encode(data).decode('ascii')}
    elif op == 'stat_sha256':
        target = req['path']
        try:
            _, sha, _ = _read_regular(target, max_bytes)
        except FileNotFoundError:
            out = {'ok': True, 'exists': False}
        else:
            out = {'ok': True, 'exists': True, 'sha256': sha}
    elif op == 'write':
        target = req['path']
        data = base64.b64decode(req['b64'].encode('ascii'))
        sha = _write_exact(target, req['expected_sha256'], data, max_bytes)
        out = {'ok': True, 'sha256': sha}
    elif op == 'delete':
        target = req['path']
        _, sha, before = _read_regular(target, max_bytes)
        if sha != req['expected_sha256']:
            raise ValueError('source_changed_before_unlink')
        after = _check_safe(target, is_dir=False, check_hardlink=True)
        if (after.st_ino, after.st_dev) != (before.st_ino, before.st_dev):
            raise ValueError('source_changed_before_unlink')
        os.unlink(target)
        out = {'ok': True}
    elif op == 'rename':
        src = req['src']
        dst = req['dst']
        mode = req['mode']
        data, sha, before = _read_regular(src, max_bytes)
        if sha != req['expected_sha256']:
            raise ValueError('source_changed_read_again')
        if mode == 'copy_unlink':
            _write_exact(dst, req['dst_expected_sha256'], data, max_bytes)
            after = _check_safe(src, is_dir=False, check_hardlink=True)
            if (after.st_ino, after.st_dev) != (before.st_ino, before.st_dev):
                raise ValueError('source_changed_read_again')
            os.unlink(src)
        elif mode == 'replace':
            if os.path.lexists(dst):
                raise ValueError('rename_target_exists')
            os.rename(src, dst)
        else:
            raise ValueError('invalid_rename_mode')
        out = {'ok': True, 'sha256': sha}
    else:
        raise ValueError('unknown_confined_file_op')
    sys.stdout.buffer.write(json.dumps(out, separators=(',', ':'), ensure_ascii=True).encode('ascii'))
    sys.stdout.buffer.flush()


if __name__ == '__main__':
    try:
        main()
    except ValueError as exc:
        sys.stdout.buffer.write(json.dumps({'ok': False, 'error_type': 'ValueError', 'error': str(exc)}).encode('utf-8'))
        sys.stdout.buffer.flush()
    except OSError as exc:
        sys.stdout.buffer.write(json.dumps({
            'ok': False, 'error_type': type(exc).__name__,
            'error': str(exc), 'errno': exc.errno,
        }).encode('utf-8'))
        sys.stdout.buffer.flush()
'''

WORKER_SHA256 = hashlib.sha256(_WORKER_SOURCE.encode('utf-8')).hexdigest()


def _canonical_digest(value) -> str:
    raw = json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=True, allow_nan=False).encode('ascii')
    return hashlib.sha256(raw).hexdigest()


def check_link_free(path: Path, *, allow_missing: bool = True, check_hardlink: bool = False):
    """Refuse symlinks, Windows junctions, Windows reparse points, and (optionally) regular-file hardlinks."""
    checked = io_path(path)
    try:
        info = checked.lstat()
    except FileNotFoundError:
        if allow_missing:
            return None
        raise
    if stat.S_ISLNK(info.st_mode) or getattr(checked, 'is_junction', lambda: False)():
        raise ValueError('repository_link_forbidden')
    reparse = getattr(stat, 'FILE_ATTRIBUTE_REPARSE_POINT', 0)
    if reparse and (getattr(info, 'st_file_attributes', 0) & reparse):
        raise ValueError('repository_link_forbidden')
    if check_hardlink and stat.S_ISREG(info.st_mode) and info.st_nlink != 1:
        raise ValueError('repository_hardlink_forbidden')
    return info


def _probe_windows_mxc() -> None:
    from .windows_mxc import MxcEnvironment, MxcPolicy, WindowsMxcProfile
    root = os.environ['SystemRoot']
    MxcEnvironment(MxcPolicy((root,), (), (os.path.join(root, 'tare-file-confinement-probe'),))).close()
    exe = str(Path(sys.executable).resolve(strict=True))
    ro = tuple(dict.fromkeys([
        str(Path(root).resolve(strict=True)),
        str(Path(sys.base_prefix).resolve(strict=True)),
        str(Path(sys.prefix).resolve(strict=True)),
    ]))
    with tempfile.TemporaryDirectory(prefix='tare-fc-mxc-') as directory:
        base = Path(directory).resolve(strict=True)
        tmp = base / 'tmp'
        dest = base / 'out'
        tmp.mkdir()
        dest.mkdir()
        policy = MxcPolicy((*ro, str(tmp)), (), (os.path.join(root, 'tare-file-confinement-probe'),))
        env = isolated_child_environment({'PATH': os.pathsep.join([os.path.join(root, 'System32'), root])})
        profile = WindowsMxcProfile(policy, cwd=str(tmp), environment=env)
        result = run_process([exe, '-I', '-S', '-B', '-c', 'import json; print(json.dumps({"ok": True}))'],
                             cwd=str(tmp), dest=str(dest), timeout=10, env=env, max_output=65536,
                             process_factory=profile)
        if result.get('exit_code') != 0 or not result.get('cleanup_verified'):
            raise OSError(f'windows_mxc_probe_failed: exit={result.get("exit_code")}')


def _probe_windows_lpac() -> None:
    from .windows_appcontainer import AppContainerProfile
    with AppContainerProfile('tare.tcp04.' + uuid4().hex, system_registry_read=True):
        pass


def require_file_confinement_support(backend: str = 'auto') -> str:
    """Probe and return the active OS file-confinement backend, or raise OSError (fail-closed)."""
    if backend not in ('auto', *FILE_CONFINEMENT_BACKENDS):
        raise ValueError(f'unsupported_file_confinement_backend:{backend}')
    if sys.platform == 'win32':
        if backend == 'linux-bwrap':
            raise OSError('bwrap_linux_only')
        if backend in ('auto', 'windows-mxc'):
            try:
                _probe_windows_mxc()
                return 'windows-mxc'
            except Exception:
                if backend == 'windows-mxc':
                    raise
        _probe_windows_lpac()
        return 'windows-lpac'
    if sys.platform == 'linux':
        if backend in ('windows-mxc', 'windows-lpac'):
            raise OSError('windows_file_confinement_only')
        from . import linux_bwrap
        linux_bwrap.require_support()
        return 'linux-bwrap'
    raise OSError(f'file_confinement_platform_unavailable:{sys.platform}')


def _stage_lpac_python_runtime(runtime_dir: Path) -> Path:
    """Copy the minimal stdlib Python runtime needed for `_WORKER_SOURCE` inside Windows LPAC."""
    base = Path(sys.base_prefix).resolve(strict=True)
    runtime_dir.mkdir(parents=True, exist_ok=True)
    for name in ('python.exe', 'python3.dll',
                 f'python{sys.version_info.major}{sys.version_info.minor}.dll',
                 'vcruntime140.dll', 'vcruntime140_1.dll'):
        src = base / name
        if src.is_file():
            shutil.copy2(src, runtime_dir / name)
    lib_dst = runtime_dir / 'Lib'
    lib_dst.mkdir()
    for src in (base / 'Lib').glob('*.py'):
        shutil.copy2(src, lib_dst / src.name)
    for folder in ('encodings', 'collections', 'json', 're', 'importlib'):
        src_folder = base / 'Lib' / folder
        if src_folder.is_dir():
            shutil.copytree(src_folder, lib_dst / folder)
    dll_dst = runtime_dir / 'DLLs'
    dll_dst.mkdir()
    for pattern in ('_json.pyd', '_hashlib.pyd', '_sha2.pyd', 'libcrypto*.dll', 'unicodedata.pyd'):
        for src in (base / 'DLLs').glob(pattern):
            if src.is_file():
                shutil.copy2(src, dll_dst / src.name)
    exe = runtime_dir / 'python.exe'
    if not exe.is_file():
        raise OSError('lpac_python_runtime_incomplete')
    return exe


def _bwrap_runtime_roots(worker_dir: Path) -> tuple[str, ...]:
    from .linux_bwrap import SYSTEM_ROOTS
    candidates = [p for p in SYSTEM_ROOTS if os.path.exists(p)]
    exe = os.path.abspath(sys.executable)
    exe_real = os.path.realpath(exe)
    for extra in (
        os.path.abspath(sys.base_prefix),
        os.path.abspath(sys.prefix),
        os.path.dirname(exe),
        os.path.dirname(os.path.dirname(exe)),
        os.path.dirname(exe_real),
        os.path.dirname(os.path.dirname(exe_real)),
        str(worker_dir),
    ):
        norm = '/' + posixpath.normpath(extra).lstrip('/')
        if norm == '/' or not os.path.exists(norm):
            continue
        if any(norm == root or norm.startswith(root + '/') for root in candidates):
            continue
        candidates.append(norm)
    return tuple(dict.fromkeys(candidates))


def _mxc_runtime_roots(worker_dir: Path) -> tuple[str, ...]:
    sysroot = str(Path(os.environ['SystemRoot']).resolve(strict=True))
    return tuple(dict.fromkeys([
        sysroot,
        str(Path(sys.base_prefix).resolve(strict=True)),
        str(Path(sys.prefix).resolve(strict=True)),
        str(worker_dir),
    ]))


class FileConfinement:
    """Host-owned OS filesystem confinement for one implementer session's file tools."""

    def __init__(self, *, repositories: dict[str, str | os.PathLike], writable: dict[str, list[str]],
                 scratch_root: str | os.PathLike, backend: str = 'auto',
                 denied_paths: tuple[str, ...] = (), timeout: float = _DEFAULT_TIMEOUT):
        if not isinstance(repositories, dict) or not repositories:
            raise ValueError('file_confinement_repositories_required')
        if not isinstance(writable, dict):
            raise ValueError('file_confinement_writable_required')
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or timeout <= 0:
            raise ValueError('file_confinement_timeout_invalid')
        self.backend = require_file_confinement_support(backend)
        self.timeout = float(timeout)
        self._closed = False
        self._operations = 0
        self._last_confinement = None

        self.roots: dict[str, Path] = {}
        for name, raw_root in repositories.items():
            root = Path(raw_root)
            if not root.is_absolute() or not root.is_dir():
                raise ValueError('file_confinement_root_invalid')
            for ancestor in (root, *root.parents):
                check_link_free(ancestor, allow_missing=False)
            self.roots[name] = root.resolve(strict=True)

        self.writable: dict[str, tuple[str, ...]] = {
            name: tuple(writable.get(name) or ()) for name in self.roots
        }

        scratch = Path(scratch_root)
        if not scratch.is_absolute() or not scratch.is_dir():
            raise ValueError('file_confinement_scratch_invalid')
        for ancestor in (scratch, *scratch.parents):
            check_link_free(ancestor, allow_missing=False)
        self._scratch_base = scratch.resolve(strict=True)

        denied = []
        for root in self.roots.values():
            denied.append(str(root / '.git'))
        for raw_denied in denied_paths:
            if isinstance(raw_denied, str) and raw_denied:
                denied.append(str(Path(raw_denied)))
        self.denied_paths = tuple(dict.fromkeys(denied))

        self._work_dir = Path(tempfile.mkdtemp(prefix='tare-fc-', dir=str(self._scratch_base))).resolve(strict=True)
        self._worker_dir = self._work_dir / 'worker'
        self._worker_dir.mkdir()
        self._worker_script = self._worker_dir / 'worker.py'
        self._worker_script.write_text(_WORKER_SOURCE, encoding='utf-8', newline='\n')

        self._lpac_profile = None
        self._lpac_runtime = None
        self._lpac_scratch = None
        self._lpac_python = None
        self._lpac_icacls = None
        self._lpac_env = None
        self._lpac_session_grants: list[Path] = []
        self._lpac_pending_revokes: list[Path] = []

        try:
            if self.backend == 'windows-lpac':
                self._init_lpac()
        except BaseException:
            self.close()
            raise

        self.policy_sha256 = _canonical_digest({
            'schema': 'tare.tools/file-confinement/1',
            'backend': self.backend,
            'worker_sha256': WORKER_SHA256,
            'repositories': {k: str(v) for k, v in sorted(self.roots.items())},
            'writable': {k: list(v) for k, v in sorted(self.writable.items())},
            'denied_paths': list(self.denied_paths),
            **({'appcontainer_sid': self._lpac_profile.sid_text} if self._lpac_profile is not None else {}),
        })

    def _init_lpac(self):
        from .windows_appcontainer import AppContainerProfile
        sysroot = Path(os.environ['SystemRoot']).resolve(strict=True)
        self._lpac_icacls = str(sysroot / 'System32' / 'icacls.exe')
        self._lpac_runtime = self._work_dir / 'runtime'
        self._lpac_scratch = self._work_dir / 'scratch'
        self._lpac_scratch.mkdir()
        self._lpac_python = _stage_lpac_python_runtime(self._lpac_runtime)
        # Copy worker script inside the LPAC runtime root so LPAC reads it cleanly.
        self._worker_script = self._lpac_runtime / 'worker.py'
        self._worker_script.write_text(_WORKER_SOURCE, encoding='utf-8', newline='\n')
        self._lpac_profile = AppContainerProfile('tare.tcp04.' + uuid4().hex, system_registry_read=True)
        (self._lpac_scratch / 'Packages' / self._lpac_profile.name / 'AC' / 'Temp').mkdir(parents=True)
        sid = '*' + self._lpac_profile.sid_text
        for folder, rights in ((self._lpac_runtime, '(OI)(CI)(RX)'), (self._lpac_scratch, '(OI)(CI)(M)')):
            self._lpac_session_grants.append(folder)
            self._icacls(folder, '/grant', f'{sid}:{rights}')
        self._icacls(self._lpac_scratch, '/setintegritylevel', '(OI)(CI)L')
        self._lpac_env = {
            'SystemRoot': str(sysroot),
            'WINDIR': str(sysroot),
            'PATH': f'{self._lpac_runtime};{sysroot / "System32"}',
            'USERPROFILE': str(self._lpac_scratch),
            'APPDATA': str(self._lpac_scratch),
            'LOCALAPPDATA': str(self._lpac_scratch),
            'TEMP': str(self._lpac_scratch),
            'TMP': str(self._lpac_scratch),
        }

    def _icacls(self, target: Path, *args: str):
        subprocess.run([self._lpac_icacls, str(target), *args], timeout=10, capture_output=True, check=True)

    def _ensure_open(self):
        if self._closed:
            raise ValueError('file_confinement_closed')

    def is_denied(self, target: Path) -> bool:
        target_norm = os.path.normcase(str(Path(target).resolve(strict=False)))
        for denied in self.denied_paths:
            denied_norm = os.path.normcase(os.path.abspath(denied))
            if target_norm == denied_norm or target_norm.startswith(denied_norm + os.sep):
                return True
        return False

    _is_denied = is_denied

    def _resolve_target(self, repository: str, rel_path: str, *, write: bool = False,
                        directory: bool = False, allow_missing: bool = True) -> Path:
        self._ensure_open()
        if repository not in self.roots:
            raise ValueError('unknown_repository')
        root = self.roots[repository]
        if (not isinstance(rel_path, str) or not rel_path or '\\' in rel_path or ':' in rel_path
                or PurePosixPath(rel_path).is_absolute() or '..' in PurePosixPath(rel_path).parts
                or '.git' in PurePosixPath(rel_path).parts):
            raise ValueError('invalid_repository_path')
        target = root / rel_path
        resolved = target.resolve(strict=False)
        if not resolved.is_relative_to(root):
            raise ValueError('repository_path_escape')
        for item in (target, *target.parents):
            if item == root.parent:
                break
            check_link_free(item, allow_missing=(item != root), check_hardlink=(item == target and not directory))
        if self._is_denied(resolved):
            raise ValueError('repository_path_denied')
        if write:
            scopes = self.writable.get(repository, ())
            relative = resolved.relative_to(root).as_posix()
            if not any(scope == '.' or relative == scope or relative.startswith(scope.rstrip('/') + '/')
                       for scope in scopes):
                raise ValueError('outside_writable_scope')
        if not allow_missing and not io_path(target).exists():
            raise FileNotFoundError(str(target))
        return resolved

    def _run_worker(self, payload: dict, *, read_paths: tuple[Path, ...] = (),
                    write_paths: tuple[Path, ...] = (), dir_read_paths: tuple[Path, ...] = ()) -> dict:
        self._ensure_open()
        # Verify worker script integrity before every launch.
        if hashlib.sha256(self._worker_script.read_bytes()).hexdigest() != WORKER_SHA256:
            raise ValueError('file_confinement_worker_changed')
        stdin_bytes = json.dumps(payload, separators=(',', ':'), ensure_ascii=True).encode('utf-8')
        stdio_dir = Path(tempfile.mkdtemp(prefix='stdio-', dir=str(self._work_dir)))
        try:
            if self.backend == 'windows-lpac':
                result = self._run_lpac(stdin_bytes, stdio_dir, read_paths, write_paths, dir_read_paths)
            elif self.backend == 'windows-mxc':
                result = self._run_mxc(stdin_bytes, stdio_dir, read_paths, write_paths, dir_read_paths)
            else:
                result = self._run_bwrap(stdin_bytes, stdio_dir, read_paths, write_paths, dir_read_paths)
            if (result.get('cleanup_verified') is not True
                    or any(result.get(flag) for flag in ('cancelled', 'timeout', 'output_limit', 'isolation_violation'))):
                raise OSError(f'file_confinement_process_unclean:{result.get("exit_code")}')
            if result.get('exit_code') != 0:
                stderr = (stdio_dir / 'stderr.txt').read_text(encoding='utf-8', errors='replace').strip()
                raise OSError(f'file_confinement_worker_failed:{result.get("exit_code")}:{stderr[:300]}')
            raw_out = (stdio_dir / 'stdout.txt').read_bytes()
            reply = json.loads(raw_out.decode('utf-8'))
            self._operations += 1
            self._last_confinement = result.get('confinement')
            if not reply.get('ok'):
                err = reply.get('error', 'file_confinement_error')
                if reply.get('error_type') == 'ValueError':
                    raise ValueError(err)
                if reply.get('error_type') == 'PermissionError':
                    raise PermissionError(err)
                if reply.get('error_type') == 'FileNotFoundError':
                    raise FileNotFoundError(err)
                raise OSError(err)
            return reply
        finally:
            shutil.rmtree(stdio_dir, ignore_errors=True)

    def _run_lpac(self, stdin_bytes: bytes, stdio_dir: Path,
                  read_paths: tuple[Path, ...], write_paths: tuple[Path, ...],
                  dir_read_paths: tuple[Path, ...]) -> dict:
        sid = '*' + self._lpac_profile.sid_text
        granted: list[Path] = []
        try:
            for p in read_paths:
                granted.append(p)
                self._icacls(p, '/grant', f'{sid}:(RX)')
            for p in dir_read_paths:
                # Non-inheritable RX: lists only immediate entries of this folder, never descends into .git or files.
                granted.append(p)
                self._icacls(p, '/grant', f'{sid}:(RX)')
            for p in write_paths:
                granted.append(p)
                self._icacls(p, '/grant', f'{sid}:(M)')

            def factory(argv, *, cwd, env, stdin, stdout, stderr, creationflags):
                return self._lpac_profile.spawn(
                    argv, cwd=cwd, env=env, stdin=stdin, stdout=stdout, stderr=stderr,
                    creationflags=creationflags,
                )
            factory.job_limits = self._lpac_profile.job_limits
            return run_process(
                [str(self._lpac_python), '-I', '-S', '-B', str(self._worker_script)],
                cwd=str(self._lpac_scratch), env=self._lpac_env, dest=str(stdio_dir),
                timeout=self.timeout, stdin=stdin_bytes, max_output=_MAX_IO_BYTES,
                process_factory=factory,
            )
        finally:
            revoke_error = None
            for p in reversed(granted):
                if io_path(p).exists():
                    try:
                        self._icacls(p, '/remove:g', sid)
                    except Exception as exc:
                        if p not in self._lpac_pending_revokes:
                            self._lpac_pending_revokes.append(p)
                        if revoke_error is None:
                            revoke_error = exc
            if revoke_error is not None:
                raise OSError('file_confinement_acl_revoke_failed') from revoke_error

    def _run_mxc(self, stdin_bytes: bytes, stdio_dir: Path,
                 read_paths: tuple[Path, ...], write_paths: tuple[Path, ...],
                 dir_read_paths: tuple[Path, ...]) -> dict:
        from .windows_mxc import MxcPolicy, WindowsMxcProfile
        sysroot = Path(os.environ['SystemRoot']).resolve(strict=True)
        rw = tuple(dict.fromkeys(str(p) for p in write_paths))
        rw_set = {os.path.normcase(x) for x in rw}
        ro_items = [*_mxc_runtime_roots(self._worker_dir), *(str(p) for p in (*read_paths, *dir_read_paths))]
        ro = tuple(dict.fromkeys(x for x in ro_items if os.path.normcase(x) not in rw_set))
        policy = MxcPolicy(ro, rw, self.denied_paths)
        env = isolated_child_environment({'PATH': os.pathsep.join([str(sysroot / 'System32'), str(sysroot)])})
        profile = WindowsMxcProfile(policy, cwd=str(self._worker_dir), environment=env)
        exe = str(Path(sys.executable).resolve(strict=True))
        return run_process(
            [exe, '-I', '-S', '-B', str(self._worker_script)],
            cwd=str(self._worker_dir), env=env, dest=str(stdio_dir),
            timeout=self.timeout, stdin=stdin_bytes, max_output=_MAX_IO_BYTES,
            process_factory=profile,
        )

    def _run_bwrap(self, stdin_bytes: bytes, stdio_dir: Path,
                   read_paths: tuple[Path, ...], write_paths: tuple[Path, ...],
                   dir_read_paths: tuple[Path, ...]) -> dict:
        from .linux_bwrap import BwrapPolicy, LinuxBwrapProfile
        rw = tuple(dict.fromkeys(str(p) for p in write_paths))
        rw_set = set(rw)
        ro_candidates = [*_bwrap_runtime_roots(self._worker_dir), *(str(p) for p in (*read_paths, *dir_read_paths))]
        ro = tuple(dict.fromkeys(x for x in ro_candidates if x not in rw_set))
        policy = BwrapPolicy(ro, rw, self.denied_paths)
        env = isolated_child_environment({'PATH': '/usr/bin:/bin'})
        profile = LinuxBwrapProfile(policy, cwd=str(self._worker_dir), environment=env)
        # Refuse any symlink swap between host validation and LinuxBwrapProfile._resolve()
        # (profile re-checks _resolve() == _scopes immediately before launching bwrap).
        for bound in (*read_paths, *write_paths, *dir_read_paths):
            bound_str = str(bound)
            if profile._scopes.get(bound_str) != bound_str:
                raise ValueError('repository_link_forbidden')
            check_link_free(bound, allow_missing=False, check_hardlink=bound not in dir_read_paths)
        exe = posixpath.normpath(os.path.abspath(sys.executable))
        return run_process(
            [exe, '-I', '-S', '-B', str(self._worker_script)],
            cwd=str(self._worker_dir), env=env, dest=str(stdio_dir),
            timeout=self.timeout, stdin=stdin_bytes, max_output=_MAX_IO_BYTES,
            process_factory=profile,
        )

    def list_dir(self, repository: str, rel_path: str = '.') -> dict:
        target = self._resolve_target(repository, rel_path, write=False, directory=True, allow_missing=False)
        reply = self._run_worker({'op': 'list', 'path': str(target)}, dir_read_paths=(target,))
        return {'entries': reply['entries'], 'truncated': reply['truncated']}

    def read_file(self, repository: str, rel_path: str, *, max_bytes: int = 8 * 1024 * 1024) -> bytes | None:
        target = self._resolve_target(repository, rel_path, write=False, directory=False, allow_missing=True)
        if not io_path(target).exists():
            return None
        reply = self._run_worker({'op': 'read', 'path': str(target), 'max_bytes': max_bytes}, read_paths=(target,))
        if not reply.get('exists'):
            return None
        return base64.b64decode(reply['b64'].encode('ascii'))

    def stat_sha256(self, repository: str, rel_path: str, *, max_bytes: int = 2 * 1024 * 1024) -> str | None:
        target = self._resolve_target(repository, rel_path, write=False, directory=False, allow_missing=True)
        if not io_path(target).exists():
            return None
        reply = self._run_worker({'op': 'stat_sha256', 'path': str(target), 'max_bytes': max_bytes}, read_paths=(target,))
        return reply['sha256'] if reply.get('exists') else None

    def _create_placeholder(self, root: Path, target: Path) -> tuple[list[Path], tuple[int, int]]:
        """Create missing link-free parent dirs and an atomic 0-byte O_EXCL placeholder for a new file."""
        created_dirs: list[Path] = []
        missing: list[Path] = []
        cur = target.parent
        while cur != root and not io_path(cur).exists():
            missing.append(cur)
            cur = cur.parent
        check_link_free(cur, allow_missing=False)
        for folder in reversed(missing):
            folder.mkdir()
            created_dirs.append(folder)
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, 'O_NOFOLLOW', 0)
        fd = os.open(str(io_path(target)), flags, 0o600)
        try:
            finfo = os.fstat(fd)
            placeholder_id = (finfo.st_ino, finfo.st_dev)
        finally:
            os.close(fd)
        return created_dirs, placeholder_id

    def _cleanup_placeholder(self, target: Path, created_dirs: list[Path], placeholder_id: tuple[int, int]):
        try:
            info = io_path(target).lstat()
            if ((info.st_ino, info.st_dev) == placeholder_id
                    and stat.S_ISREG(info.st_mode) and info.st_size == 0 and info.st_nlink == 1):
                io_path(target).unlink(missing_ok=True)
        except OSError:
            pass
        for folder in reversed(created_dirs):
            try:
                folder.rmdir()
            except OSError:
                break

    def write_file(self, repository: str, rel_path: str, *, expected_sha256: str | None,
                   content: bytes, max_bytes: int = 2 * 1024 * 1024) -> str:
        if type(content) is not bytes:
            raise ValueError('confined_content_bytes_required')
        target = self._resolve_target(repository, rel_path, write=True, directory=False, allow_missing=True)
        root = self.roots[repository]
        creating = expected_sha256 is None
        created_dirs: list[Path] = []
        placeholder_id: tuple[int, int] | None = None
        if creating:
            if io_path(target).exists():
                raise ValueError('source_changed_before_write')
            created_dirs, placeholder_id = self._create_placeholder(root, target)
            worker_expected = _EMPTY_SHA256
        else:
            if not io_path(target).exists():
                raise ValueError('source_changed_before_write')
            worker_expected = expected_sha256
        try:
            reply = self._run_worker(
                {
                    'op': 'write',
                    'path': str(target),
                    'expected_sha256': worker_expected,
                    'b64': base64.b64encode(content).decode('ascii'),
                    'max_bytes': max_bytes,
                },
                write_paths=(target,),
            )
            return reply['sha256']
        except BaseException:
            if creating and placeholder_id is not None:
                self._cleanup_placeholder(target, created_dirs, placeholder_id)
            raise

    def delete_file(self, repository: str, rel_path: str, *, expected_sha256: str,
                    max_bytes: int = 2 * 1024 * 1024) -> None:
        target = self._resolve_target(repository, rel_path, write=True, directory=False, allow_missing=False)
        # Linux refuses unlink() on a single-file bind mount (EBUSY); bind its parent directory for the delete op.
        write_paths = (target.parent,) if self.backend == 'linux-bwrap' else (target,)
        self._run_worker(
            {'op': 'delete', 'path': str(target), 'expected_sha256': expected_sha256, 'max_bytes': max_bytes},
            write_paths=write_paths,
        )

    def rename_file(self, repository: str, src_rel: str, *, expected_sha256: str,
                    dst_rel: str, max_bytes: int = 2 * 1024 * 1024) -> str:
        src = self._resolve_target(repository, src_rel, write=True, directory=False, allow_missing=False)
        dst = self._resolve_target(repository, dst_rel, write=True, directory=False, allow_missing=True)
        if io_path(dst).exists():
            raise ValueError('rename_target_exists')
        root = self.roots[repository]
        if self.backend == 'linux-bwrap' and src.parent == dst.parent:
            reply = self._run_worker(
                {'op': 'rename', 'src': str(src), 'dst': str(dst), 'mode': 'replace',
                 'expected_sha256': expected_sha256, 'max_bytes': max_bytes},
                write_paths=(src.parent,),
            )
            return reply['sha256']
        # Windows MXC/LPAC (exact two-file grant) and Linux cross-directory rename (avoids EXDEV across separate
        # bind mounts while granting write access only to src/src.parent and the exact dst placeholder):
        created_dirs, placeholder_id = self._create_placeholder(root, dst)
        try:
            write_paths = (src.parent, dst) if self.backend == 'linux-bwrap' else (src, dst)
            reply = self._run_worker(
                {'op': 'rename', 'src': str(src), 'dst': str(dst), 'mode': 'copy_unlink',
                 'expected_sha256': expected_sha256, 'dst_expected_sha256': _EMPTY_SHA256,
                 'max_bytes': max_bytes},
                write_paths=write_paths,
            )
            return reply['sha256']
        except BaseException:
            self._cleanup_placeholder(dst, created_dirs, placeholder_id)
            raise

    def receipt(self) -> dict:
        return {
            'schema': 'tare.tools/file-confinement-receipt/1',
            'backend': self.backend,
            'policy_sha256': self.policy_sha256,
            'worker_sha256': WORKER_SHA256,
            'operations': self._operations,
            'last_confinement': dict(self._last_confinement) if isinstance(self._last_confinement, dict) else None,
            'closed': self._closed,
        }

    def close(self) -> None:
        if self._closed:
            return
        failures = []
        if self._lpac_profile is not None:
            sid = '*' + self._lpac_profile.sid_text
            for pending in reversed(list(self._lpac_pending_revokes)):
                if io_path(pending).exists():
                    try:
                        self._icacls(pending, '/remove:g', sid)
                        self._lpac_pending_revokes.remove(pending)
                    except Exception as exc:
                        failures.append(exc)
                else:
                    self._lpac_pending_revokes.remove(pending)
            for folder in reversed(list(self._lpac_session_grants)):
                if io_path(folder).exists():
                    try:
                        self._icacls(folder, '/remove:g', sid)
                    except Exception as exc:
                        failures.append(exc)
            self._lpac_session_grants.clear()
            try:
                self._lpac_profile.close()
            except Exception as exc:
                failures.append(exc)
            self._lpac_profile = None
        try:
            if self._work_dir.exists():
                shutil.rmtree(self._work_dir)
        except Exception as exc:
            failures.append(exc)
        self._closed = True
        if failures:
            raise OSError('file_confinement_cleanup_unconfirmed') from failures[0]

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
