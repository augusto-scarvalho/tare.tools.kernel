"""Per-command changed_paths attribution across TerminalSessions, NativeTerminal, and protected commands."""
import json
import os
from pathlib import Path
import sys
import time

import pytest
from tare_tools_agent_runtime import BindingRef, CancellationToken, EffectRequest, ExecutionControl, ToolCall

from compute_plane.mediated_tools import MediatedTools
from compute_plane.native_capabilities import NativeCapabilities
from compute_plane.native_terminal import NativeTerminal
from compute_plane.terminal_host import TerminalClient, TerminalHost
from compute_plane.terminal_sessions import TerminalSessions
from compute_plane.tree_effects import compare_tree_snapshot, diff_trees, snapshot_tree


def _until(host, handle, predicate, owner='conv'):
    deadline = time.monotonic() + 10
    result = None
    while time.monotonic() < deadline:
        result = host.read(owner=owner, handle=handle)
        if predicate(result):
            return result
        time.sleep(0.02)
    pytest.fail(f'command did not settle: {result!r}')


def test_terminal_sessions_attributes_created_modified_same_size_and_deleted_paths_per_command(tmp_path):
    (tmp_path / 'existing.py').write_text('value = 1\n', encoding='utf-8')
    (tmp_path / 'obsolete.txt').write_text('remove me\n', encoding='utf-8')
    (tmp_path / '.git').mkdir()
    (tmp_path / '.git' / 'HEAD').write_text('ref: refs/heads/main\n', encoding='utf-8')

    with TerminalSessions() as host:
        # Command 1: create a.py, mutate existing.py with the exact same byte length, touch .git/HEAD (ignored).
        cmd1 = host.start(
            owner='conv',
            request_id='c1',
            argv=[
                sys.executable, '-I', '-c',
                "from pathlib import Path; "
                "Path('a.py').write_text('x = 1\\n'); "
                "Path('existing.py').write_text('value = 2\\n'); "
                "Path('.git/HEAD').write_text('ref: refs/heads/other\\n')",
            ],
            cwd=tmp_path,
            env=dict(os.environ),
        )
        done1 = _until(host, cmd1['handle'], lambda r: r['cleanup_verified'])
        assert done1['status'] == 'exited' and done1['exit_code'] == 0
        assert done1['changed_paths'] == ['a.py', 'existing.py']
        assert 'deleted_paths' not in done1

        # Command 2: create sub/b.py and delete obsolete.txt; does not re-attribute Command 1's files.
        cmd2 = host.start(
            owner='conv',
            request_id='c2',
            argv=[
                sys.executable, '-I', '-c',
                "from pathlib import Path; "
                "Path('sub').mkdir(); Path('sub/b.py').write_text('y = 2\\n'); "
                "Path('obsolete.txt').unlink()",
            ],
            cwd=tmp_path,
            env=dict(os.environ),
        )
        done2 = _until(host, cmd2['handle'], lambda r: r['cleanup_verified'])
        assert done2['changed_paths'] == ['obsolete.txt', 'sub/b.py']
        assert done2['deleted_paths'] == ['obsolete.txt']

        # Command 3: read-only / identical content rewrite reports no changed paths.
        cmd3 = host.start(
            owner='conv',
            request_id='c3',
            argv=[
                sys.executable, '-I', '-c',
                "from pathlib import Path; Path('a.py').write_text('x = 1\\n')",
            ],
            cwd=tmp_path,
            env=dict(os.environ),
        )
        done3 = _until(host, cmd3['handle'], lambda r: r['cleanup_verified'])
        assert done3['changed_paths'] == []
        assert 'deleted_paths' not in done3


def test_running_command_omits_changed_paths_until_stopped_then_reports_its_writes(tmp_path):
    with TerminalSessions() as host:
        started = host.start(
            owner='conv',
            request_id='stop-1',
            argv=[
                sys.executable, '-I', '-u', '-c',
                "import time; from pathlib import Path; "
                "Path('before_stop.txt').write_text('written'); "
                "print('READY', flush=True); time.sleep(60)",
            ],
            cwd=tmp_path,
            env=dict(os.environ),
        )
        live = _until(host, started['handle'], lambda r: 'READY' in r['output']['stdout']['text'])
        assert live['status'] == 'running'
        assert 'changed_paths' not in live

        stopped = host.stop(owner='conv', handle=started['handle'])
        assert stopped['status'] == 'stopped' and stopped['cleanup_verified']
        assert stopped['changed_paths'] == ['before_stop.txt']


def test_native_terminal_effect_returned_carries_changed_paths(tmp_path):
    binding = BindingRef(work_id='w1', binding_id='b1', owner_id='o1', token='t1', fence=1)
    control = ExecutionControl(binding=binding, cancellation=CancellationToken(), deadline_monotonic=time.monotonic() + 30)
    with TerminalHost() as host:
        desc = host.bind(owner='sess-1', repositories={'repo': str(tmp_path)}, env=dict(os.environ))
        port = NativeTerminal(session_id='sess-1', binding=binding, client=TerminalClient(desc))
        req_start = EffectRequest(
            session_id='sess-1',
            effect_id='e-start',
            tool_call=ToolCall(
                call_id='c-start',
                name='terminal_start',
                arguments_json=json.dumps({
                    'repository': 'repo',
                    'argv': [sys.executable, '-I', '-c', "from pathlib import Path; Path('gen.py').write_text('ok\\n')"],
                }),
            ),
        )
        res_start = port.execute(req_start, control)
        start_body = json.loads(res_start.output_json)
        handle = start_body['handle']

        req_read = EffectRequest(
            session_id='sess-1',
            effect_id='e-read',
            tool_call=ToolCall(
                call_id='c-read',
                name='terminal_read',
                arguments_json=json.dumps({'handle': handle, 'wait_for_exit': True, 'wait_ms': 10000}),
            ),
        )
        res_read = port.execute(req_read, control)
        assert res_read.status == 'succeeded'
        read_body = json.loads(res_read.output_json)
        assert read_body['status'] == 'exited'
        assert read_body['changed_paths'] == ['gen.py']
        assert read_body['command']


def test_mediated_protected_command_reports_changed_and_deleted_paths_even_on_nonzero_exit(tmp_path):
    (tmp_path / 'drop.txt').write_text('bye\n', encoding='utf-8')
    tools = MediatedTools(
        {'repositories': {'repo': str(tmp_path)}, 'writable': {'repo': ['*']}, 'verifiers': {}},
    )
    # Protected command creates a file, deletes another, then exits non-zero.
    out = tools.command(
        [
            sys.executable, '-I', '-c',
            "import sys; from pathlib import Path; "
            "Path('created.py').write_text('1\\n'); Path('drop.txt').unlink(); sys.exit(3)",
        ],
        tmp_path,
        gate=False,
        protected=True,
    )
    assert out['returncode'] == 3
    assert out['changed_paths'] == ['created.py', 'drop.txt']
    assert out['deleted_paths'] == ['drop.txt']

    # Non-protected / read-only calls do not attach changed_paths.
    ro = tools.command([sys.executable, '-I', '-c', 'print("hi")'], tmp_path, gate=False, read_only=True)
    assert 'changed_paths' not in ro


def test_tree_effects_bounds_truncation_and_symlink_safety(tmp_path):
    outside = tmp_path / 'outside'
    outside.mkdir()
    (outside / 'secret.txt').write_text('outside\n', encoding='utf-8')
    repo = tmp_path / 'repo'
    repo.mkdir()
    (repo / 'keep.txt').write_text('ok\n', encoding='utf-8')
    try:
        (repo / 'link_out').symlink_to(outside, target_is_directory=True)
    except OSError:
        pass  # Windows without developer-mode symlink privilege

    snap, gap = snapshot_tree(repo)
    assert gap is None and snap is not None
    assert 'keep.txt' in snap
    assert not any('secret.txt' in k for k in snap)

    # Entry limit reports changed_paths_unavailable rather than an empty list.
    for i in range(5):
        (repo / f'f{i}.txt').write_text(str(i), encoding='utf-8')
    limited_snap, limited_gap = snapshot_tree(repo, max_entries=2)
    assert limited_snap is None and limited_gap == 'entry_limit'
    unavailable = compare_tree_snapshot(repo, limited_snap, limited_gap)
    assert unavailable == {'changed_paths_unavailable': 'entry_limit'}

    # Truncation preserves set(deleted_paths) <= set(changed_paths).
    before = {f'a{i:03d}.txt': ('file', 1, 1, 'h1') for i in range(5)}
    before['z_deleted.txt'] = ('file', 1, 1, 'hz')
    after = {f'a{i:03d}.txt': ('file', 1, 2, 'h2') for i in range(5)}
    diff = diff_trees(before, after, limit=3)
    assert diff['changed_paths'] == ['a000.txt', 'a001.txt', 'a002.txt']
    assert diff['changed_paths_truncated'] is True
    assert set(diff.get('deleted_paths', ())) <= set(diff['changed_paths'])


def test_tree_effects_unreadable_subtree_dir_bounds_and_dir_replacement(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import stat as stat_mod
    from compute_plane import tree_effects

    # 1. Many empty directories still count against max_entries.
    for name in ('d1', 'd2', 'd3'):
        (tmp_path / name).mkdir()
    snap, gap = snapshot_tree(tmp_path, max_entries=2)
    assert snap is None and gap == 'entry_limit'

    # 2. Nested unreadable directory fails closed with subtree_unreadable (no false deletions).
    real_scandir = os.scandir
    restricted = os.path.normpath(str((tmp_path / 'd1').resolve()))

    def deny_nested(path):
        if os.path.normpath(os.fspath(path)) == restricted:
            raise PermissionError('denied')
        return real_scandir(path)

    monkeypatch.setattr(tree_effects.os, 'scandir', deny_nested)
    snap2, gap2 = snapshot_tree(tmp_path, max_entries=100)
    assert snap2 is None and gap2 == 'subtree_unreadable'
    monkeypatch.undo()

    # 3. Directory swapped to a symlink/reparse before traversal is refused as directory_changed.
    real_lstat = os.lstat

    def fake_lstat(path):
        if os.path.normpath(os.fspath(path)) == restricted:
            return SimpleNamespace(st_mode=stat_mod.S_IFLNK | 0o777, st_dev=0, st_ino=0, st_file_attributes=0)
        return real_lstat(path)

    monkeypatch.setattr(tree_effects.os, 'lstat', fake_lstat)
    snap3, gap3 = snapshot_tree(tmp_path, max_entries=100)
    assert snap3 is None and gap3 == 'directory_changed'


def test_interrupted_protected_command_preserves_changed_paths_after_verified_cleanup(tmp_path):
    from compute_plane.mediated_tools import CommandInterrupted

    tools = MediatedTools(
        {'repositories': {'repo': str(tmp_path)}, 'writable': {'repo': ['*']}, 'verifiers': {}},
    )
    with pytest.raises(CommandInterrupted) as exc_info:
        tools.command(
            [
                sys.executable, '-I', '-u', '-c',
                "import time; from pathlib import Path; "
                "Path('partial.py').write_text('x = 1\\n'); time.sleep(60)",
            ],
            tmp_path,
            timeout=0.5,
            gate=False,
            protected=True,
        )
    assert exc_info.value.receipt['cleanup_verified'] is True
    assert exc_info.value.file_effects.get('changed_paths') == ['partial.py']
