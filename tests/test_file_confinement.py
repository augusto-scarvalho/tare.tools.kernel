"""Tests for TCP-04 / relay-confinement: hardlink/reparse defense and OS-level implementer file confinement."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sys
import pytest

from tare_tools_agent_runtime import BindingRef, CancellationToken, EffectRequest, ExecutionControl, ToolCall
from compute_plane.file_confinement import (
    FileConfinement,
    WORKER_SHA256,
    require_file_confinement_support,
)
from compute_plane.mediated_tools import MediatedTools
from compute_plane.native_capabilities import NativeCapabilities


def _control():
    return ExecutionControl(
        binding=BindingRef(work_id='work-fc', binding_id='bind-fc', owner_id='owner-fc', fence=1, token='tok-fc'),
        cancellation=CancellationToken(),
        deadline_monotonic=1e12,
    )


def _caps(repo: Path, scratch: Path, writable: list[str], *, capabilities=None):
    ctrl = _control()
    return NativeCapabilities(
        session_id='sess-fc',
        binding=ctrl.binding,
        repositories={'repo': str(repo)},
        writable={'repo': writable},
        verifiers={},
        scratch_root=scratch,
        role='implementer',
        capabilities=capabilities or ['read', 'edit', 'list'],
        specgraph_edit_context=False,
    ), ctrl


def test_mediated_tools_refuses_hardlinked_files_on_read_edit_rename_and_observed(tmp_path):
    outside = tmp_path / 'outside-secret.txt'
    outside.write_text('host-secret-bytes\n', encoding='utf-8')
    repo = tmp_path / 'repo'
    repo.mkdir()
    linked = repo / 'linked.txt'
    os.link(outside, linked)
    regular = repo / 'regular.txt'
    regular.write_text('ok\n', encoding='utf-8')

    tools = MediatedTools({
        'repositories': {'repo': str(repo)},
        'writable': {'repo': ['.']},
        'role': 'implementer',
        'specgraph_edit_context': False,
    })

    # Normal file works.
    read_ok = tools.perform('read', {'repository': 'repo', 'path': 'regular.txt'})
    assert '1|ok' in read_ok['text']

    # Hardlinked file is refused across observed, read, edit, and rename.
    with pytest.raises(ValueError, match='repository_hardlink_forbidden'):
        tools.observed('repo', 'linked.txt')
    with pytest.raises(ValueError, match='repository_hardlink_forbidden'):
        tools.perform('read', {'repository': 'repo', 'path': 'linked.txt'})
    with pytest.raises(ValueError, match='repository_hardlink_forbidden'):
        tools.perform('edit', {
            'repository': 'repo', 'path': 'linked.txt',
            'sha256': hashlib.sha256(b'host-secret-bytes\n').hexdigest(),
            'changes': [{'search': 'host', 'replace': 'pwn'}],
        })
    with pytest.raises(ValueError, match='repository_hardlink_forbidden'):
        tools.perform('rename', {
            'repository': 'repo', 'path': 'linked.txt',
            'sha256': hashlib.sha256(b'host-secret-bytes\n').hexdigest(),
            'target': 'moved.txt',
        })
    assert outside.read_text(encoding='utf-8') == 'host-secret-bytes\n'


def test_mediated_tools_refuses_windows_reparse_point_attribute(tmp_path, monkeypatch):
    repo = tmp_path / 'repo'
    repo.mkdir()
    target = repo / 'file.txt'
    target.write_text('hello\n', encoding='utf-8')

    tools = MediatedTools({
        'repositories': {'repo': str(repo)},
        'writable': {'repo': ['.']},
        'role': 'implementer',
        'specgraph_edit_context': False,
    })

    import stat as stat_mod
    monkeypatch.setattr(stat_mod, 'FILE_ATTRIBUTE_REPARSE_POINT', 0x400, raising=False)
    real_lstat = Path.lstat

    class FakeStat:
        def __init__(self, inner):
            self.st_mode = inner.st_mode
            self.st_nlink = inner.st_nlink
            self.st_file_attributes = 0x400

    monkeypatch.setattr(Path, 'lstat', lambda self: FakeStat(real_lstat(self)) if self.name == 'file.txt' else real_lstat(self))
    with pytest.raises(ValueError, match='repository_link_forbidden'):
        tools.path('repo', 'file.txt')


def _available_backends():
    backends = []
    if sys.platform == 'win32':
        backends.append('windows-lpac')
        try:
            require_file_confinement_support('windows-mxc')
            backends.append('windows-mxc')
        except OSError:
            pass
    elif sys.platform == 'linux':
        try:
            require_file_confinement_support('linux-bwrap')
            backends.append('linux-bwrap')
        except OSError:
            if os.environ.get('TARE_REQUIRE_SANDBOX') == '1':
                raise
    return backends


@pytest.mark.parametrize('backend', _available_backends() or [pytest.param('none', marks=pytest.mark.skip(reason='OS file confinement backend unavailable on this host'))])
def test_live_os_file_confinement_crud_receipt_and_boundaries(tmp_path, backend):
    repo = tmp_path / 'repo'
    scratch = tmp_path / 'scratch'
    outside = tmp_path / 'outside.txt'
    outside_plain = tmp_path / 'outside_plain.txt'
    repo.mkdir()
    scratch.mkdir()
    outside.write_text('host-only-secret\n', encoding='utf-8')
    outside_plain.write_text('host-only-plain-secret\n', encoding='utf-8')
    (repo / '.git').mkdir()
    (repo / '.git' / 'config').write_text('[core]\n\trepositoryformatversion = 0\n', encoding='utf-8')
    (repo / 'app.py').write_bytes(b'x = 1\n')
    (repo / 'sibling.py').write_bytes(b'keep = True\n')
    (repo / 'secret.env').write_bytes(b'API_KEY=topsecret\n')
    hardlink = repo / 'escaped_hardlink.txt'
    os.link(outside, hardlink)

    with FileConfinement(
        repositories={'repo': str(repo)},
        writable={'repo': ['app.py', 'sub/new.py', 'moved.py']},
        scratch_root=scratch,
        backend=backend,
        denied_paths=(str(repo / 'secret.env'),),
    ) as fc:
        assert fc.backend == backend
        # List hides .git
        listed = fc.list_dir('repo', '.')
        assert '.git/' not in listed['entries'] and 'app.py' in listed['entries']

        # Read allowed file
        raw = fc.read_file('repo', 'app.py')
        assert raw == b'x = 1\n'
        sha1 = fc.stat_sha256('repo', 'app.py')
        assert sha1 == hashlib.sha256(b'x = 1\n').hexdigest()

        # Refusals: outside writable scope, .git, denied secret, traversal, hardlink
        with pytest.raises(ValueError, match='outside_writable_scope'):
            fc.write_file('repo', 'sibling.py', expected_sha256=fc.stat_sha256('repo', 'sibling.py'), content=b'bad\n')
        with pytest.raises(ValueError, match='invalid_repository_path'):
            fc.read_file('repo', '.git/config')
        with pytest.raises(ValueError, match='invalid_repository_path'):
            fc.read_file('repo', '../outside.txt')
        with pytest.raises(ValueError, match='repository_path_denied'):
            fc.read_file('repo', 'secret.env')
        with pytest.raises(ValueError, match='repository_hardlink_forbidden'):
            fc.read_file('repo', 'escaped_hardlink.txt')

        # Write existing file with stale sha fails inside OS worker
        with pytest.raises(ValueError, match='source_changed_before_write'):
            fc.write_file('repo', 'app.py', expected_sha256='0' * 64, content=b'x = 9\n')
        assert (repo / 'app.py').read_text(encoding='utf-8') == 'x = 1\n'

        # Write existing file with exact sha succeeds
        sha2 = fc.write_file('repo', 'app.py', expected_sha256=sha1, content=b'x = 2\n')
        assert sha2 == hashlib.sha256(b'x = 2\n').hexdigest()
        assert (repo / 'app.py').read_text(encoding='utf-8') == 'x = 2\n'

        # Create new nested file
        sha_new = fc.write_file('repo', 'sub/new.py', expected_sha256=None, content=b'new = 1\n')
        assert sha_new == hashlib.sha256(b'new = 1\n').hexdigest()
        assert (repo / 'sub' / 'new.py').read_text(encoding='utf-8') == 'new = 1\n'

        # Rename file inside writable scope
        sha_moved = fc.rename_file('repo', 'sub/new.py', expected_sha256=sha_new, dst_rel='moved.py')
        assert sha_moved == sha_new
        assert not (repo / 'sub' / 'new.py').exists()
        assert (repo / 'moved.py').read_text(encoding='utf-8') == 'new = 1\n'

        # Delete file inside writable scope
        fc.delete_file('repo', 'moved.py', expected_sha256=sha_moved)
        assert not (repo / 'moved.py').exists()

        # Direct kernel-boundary proof: ask the sandboxed worker to read non-hardlinked outside/sibling/.git/secret
        # while granting ONLY app.py -> OS kernel must reject all four (PermissionError on Windows, or unmounted
        # ENOENT -> {'ok': True, 'exists': False} inside Linux bwrap's mount namespace; never a single byte leaked!).
        for forbidden_path in (outside_plain, repo / 'sibling.py', repo / '.git' / 'config', repo / 'secret.env'):
            try:
                reply = fc._run_worker({'op': 'read', 'path': str(forbidden_path), 'max_bytes': 1024},
                                       read_paths=(repo / 'app.py',))
            except (PermissionError, FileNotFoundError):
                pass
            else:
                assert reply == {'ok': True, 'exists': False}

        rec = fc.receipt()
        assert rec['schema'] == 'tare.tools/file-confinement-receipt/1'
        assert rec['backend'] == backend
        assert rec['worker_sha256'] == WORKER_SHA256
        assert rec['operations'] >= 7
        assert rec['closed'] is False

    assert fc.receipt()['closed'] is True
    assert outside.read_text(encoding='utf-8') == 'host-only-secret\n'
    assert (repo / 'sibling.py').read_text(encoding='utf-8') == 'keep = True\n'


@pytest.mark.parametrize('backend', _available_backends() or [pytest.param('none', marks=pytest.mark.skip(reason='OS file confinement backend unavailable on this host'))])
def test_native_capabilities_bind_file_confinement_end_to_end(tmp_path, backend):
    repo = tmp_path / 'repo'
    scratch = tmp_path / 'scratch'
    repo.mkdir()
    scratch.mkdir()
    (repo / 'a.py').write_bytes(b'value = 1\n')

    caps, ctrl = _caps(repo, scratch, ['a.py', 'created.py'])

    # Binding mismatch is refused.
    with FileConfinement(repositories={'repo': str(repo)}, writable={'repo': ['a.py']},
                         scratch_root=scratch, backend=backend) as wrong_fc:
        with pytest.raises(ValueError, match='file_confinement_writable_mismatch'):
            caps.bind_file_confinement(wrong_fc)

    with FileConfinement(repositories={'repo': str(repo)}, writable={'repo': ['a.py', 'created.py']},
                         scratch_root=scratch, backend=backend) as fc:
        caps.bind_file_confinement(fc)
        # Rebinding is refused.
        with pytest.raises(ValueError, match='file_confinement_binding_invalid'):
            caps.bind_file_confinement(fc)

        def call(eid, name, args):
            req = EffectRequest('sess-fc', eid, ToolCall(eid, name, json.dumps(args)))
            res = caps.execute(req, ctrl)
            assert res.status == 'succeeded', res.output_json
            return json.loads(res.output_json)

        r1 = call('e1', 'read', {'repository': 'repo', 'path': 'a.py'})
        assert '1|value = 1' in r1['text']
        e1 = call('e2', 'edit', {
            'repository': 'repo', 'path': 'a.py', 'sha256': r1['sha256'],
            'changes': [{'search': 'value = 1', 'replace': 'value = 2'}],
        })
        assert (repo / 'a.py').read_text(encoding='utf-8') == 'value = 2\n'
        assert e1['sha256'] == hashlib.sha256(b'value = 2\n').hexdigest()

        # Create + delete through NativeCapabilities
        c1 = call('e3', 'edit', {
            'repository': 'repo', 'path': 'created.py', 'sha256': None,
            'changes': [{'search': '', 'replace': 'hello = True\n'}],
        })
        assert (repo / 'created.py').read_text(encoding='utf-8') == 'hello = True\n'
        d1 = call('e4', 'edit', {
            'repository': 'repo', 'path': 'created.py', 'sha256': c1['sha256'],
            'delete': True, 'changes': [],
        })
        assert d1['sha256'] is None and not (repo / 'created.py').exists()

        rec = caps.file_confinement_receipt()
        assert rec is not None and rec['backend'] == backend and rec['operations'] >= 4


def test_worker_write_exact_rolls_back_partial_overwrite_on_io_error():
    from types import SimpleNamespace
    from compute_plane.file_confinement import _WORKER_SOURCE

    ns = {'__name__': 'audit_worker'}
    exec(_WORKER_SOURCE, ns)
    original = b'original contents\n'
    data = bytearray(original)
    state = {'pos': 0, 'writes': 0}
    info = SimpleNamespace(st_mode=0o100600, st_nlink=1, st_ino=1, st_dev=1, st_size=len(original))

    def fake_read(fd, n):
        pos = state['pos']
        out = bytes(data[pos:pos + n])
        state['pos'] += len(out)
        return out

    def fake_lseek(fd, offset, whence):
        state['pos'] = offset
        return offset

    def fake_write(fd, view):
        state['writes'] += 1
        if state['writes'] == 2:
            raise OSError('disk full')
        chunk = bytes(view[:3]) if state['writes'] == 1 else bytes(view)
        pos = state['pos']
        data[pos:pos + len(chunk)] = chunk
        state['pos'] += len(chunk)
        return len(chunk)

    def fake_ftruncate(fd, length):
        del data[length:]

    ns['_check_safe'] = lambda *a, **k: info
    ns['os'] = SimpleNamespace(
        O_RDWR=2, SEEK_SET=0, open=lambda *a: 1, fstat=lambda fd: info,
        read=fake_read, lseek=fake_lseek, write=fake_write,
        ftruncate=fake_ftruncate, fsync=lambda fd: None, close=lambda fd: None,
    )
    with pytest.raises(OSError, match='disk full'):
        ns['_write_exact']('target', hashlib.sha256(original).hexdigest(), b'changed contents\n', 1024)
    assert bytes(data) == original


def test_cleanup_placeholder_preserves_replaced_or_nonempty_file(tmp_path):
    target = tmp_path / 'new.py'
    target.write_bytes(b'editor saved content\n')
    fc = FileConfinement.__new__(FileConfinement)
    fc._cleanup_placeholder(target, [], (999999999, 999999999))
    assert target.read_bytes() == b'editor saved content\n'


def test_mediated_tools_path_blocks_file_confinement_denied_paths_for_search(tmp_path):
    repo = tmp_path / 'repo'
    repo.mkdir()
    secret = repo / 'secret.env'
    secret.write_bytes(b'TOKEN=abc\n')
    tools = MediatedTools({
        'repositories': {'repo': str(repo)},
        'writable': {'repo': ['.']},
        'role': 'implementer',
        'specgraph_edit_context': False,
    })

    class StubFC:
        def is_denied(self, p):
            return Path(p).resolve(strict=False) == secret.resolve(strict=False)

    tools.file_confinement = StubFC()
    with pytest.raises(ValueError, match='repository_path_denied'):
        tools.path('repo', 'secret.env')


@pytest.mark.skipif(sys.platform != 'win32', reason='Windows LPAC revocation check')
def test_lpac_revoke_failure_is_never_swallowed_and_retried_on_close(tmp_path, monkeypatch):
    repo = tmp_path / 'repo'
    scratch = tmp_path / 'scratch'
    repo.mkdir()
    scratch.mkdir()
    target = repo / 'a.py'
    target.write_bytes(b'x = 1\n')

    fc = FileConfinement(repositories={'repo': str(repo)}, writable={'repo': ['a.py']},
                         scratch_root=scratch, backend='windows-lpac')
    real_icacls = fc._icacls
    fail_once = {'armed': True}

    def flaky_icacls(path, *args):
        if fail_once['armed'] and '/remove:g' in args and Path(path) == target.resolve():
            fail_once['armed'] = False
            raise OSError('simulated_revoke_error')
        return real_icacls(path, *args)

    monkeypatch.setattr(fc, '_icacls', flaky_icacls)
    with pytest.raises(OSError, match='file_confinement_acl_revoke_failed'):
        fc.read_file('repo', 'a.py')
    assert target.resolve() in fc._lpac_pending_revokes
    # close() retries the failed revocation and succeeds cleanly.
    fc.close()
    assert fc._lpac_pending_revokes == []

