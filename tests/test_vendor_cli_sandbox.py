"""Tests for OS-level vendor CLI transport sandboxing and strict environment scrubbing (ISO-W6)."""
from __future__ import annotations

import json
import os
from pathlib import Path
import socket
import sys

import pytest

from tare_tools_agent_runtime import ModelFailure
from compute_plane import linux_bwrap, managed_process, native_cli, native_cli_codex, vendor_cli_sandbox, windows_mxc
from tests.test_native_cli import structured_claude_rows
from tests.test_native_models import AnyQualified, execution


def test_strict_cli_env_strips_ambient_secrets_and_cross_vendor_vars(tmp_path):
    base = {
        'PATH': '/usr/bin',
        'HOME': str(tmp_path),
        'USERPROFILE': str(tmp_path),
        'LANG': 'en_US.UTF-8',
        'LC_ALL': 'en_US.UTF-8',
        'HTTPS_PROXY': 'http://proxy.example:8080',
        'https_proxy': 'http://proxy.example:8080',
        'SSL_CERT_FILE': '/etc/ssl/certs/ca-certificates.crt',
        'CODEX_HOME': str(tmp_path / 'codex'),
        'CLAUDE_CONFIG_DIR': str(tmp_path / 'claude'),
        'GEMINI_CLI_HOME': str(tmp_path / 'gemini'),
        'AGY_HOME': str(tmp_path / 'agy'),
        # Ambient secrets and provider overrides that MUST be stripped:
        'AWS_ACCESS_KEY_ID': 'AKIA_SECRET',
        'AWS_SECRET_ACCESS_KEY': 'aws-secret',
        'GITHUB_TOKEN': 'ghp_secret',
        'GH_TOKEN': 'gho_secret',
        'NPM_TOKEN': 'npm_secret',
        'PYPI_TOKEN': 'pypi_secret',
        'HF_TOKEN': 'hf_secret',
        'OPENROUTER_API_KEY': 'or_secret',
        'OPENAI_API_KEY': 'sk-openai',
        'ANTHROPIC_API_KEY': 'sk-ant',
        'GEMINI_API_KEY': 'gem-key',
        'GOOGLE_API_KEY': 'goog-key',
        'DATABASE_URL': 'postgres://user:pass@host/db',
        'TARE_API_KEY': 'tare-secret',
        'TARE_VENDOR_CLI_SANDBOX': 'required',
    }
    td = tmp_path / 'cli-tmp'
    claude_env = vendor_cli_sandbox.strict_cli_env('cli://claude', base, temp_dir=td)
    codex_env = vendor_cli_sandbox.strict_cli_env('cli://codex', base, temp_dir=td)
    agy_env = vendor_cli_sandbox.strict_cli_env('cli://agy', base, temp_dir=td)

    for env in (claude_env, codex_env, agy_env):
        assert env['PATH'] == '/usr/bin'
        assert env['LANG'] == 'en_US.UTF-8'
        assert env['LC_ALL'] == 'en_US.UTF-8'
        assert env['SSL_CERT_FILE'] == '/etc/ssl/certs/ca-certificates.crt'
        assert env['TEMP'] == str(td) and env['TMP'] == str(td)
        # Case-folded duplicate proxy vars are deduplicated cleanly for validate_command_confinement().
        assert sum(k.lower() == 'https_proxy' for k in env) == 1
        for secret in (
            'AWS_ACCESS_KEY_ID', 'AWS_SECRET_ACCESS_KEY', 'GITHUB_TOKEN', 'GH_TOKEN',
            'NPM_TOKEN', 'PYPI_TOKEN', 'HF_TOKEN', 'OPENROUTER_API_KEY', 'OPENAI_API_KEY',
            'ANTHROPIC_API_KEY', 'GEMINI_API_KEY', 'GOOGLE_API_KEY', 'DATABASE_URL',
            'TARE_API_KEY', 'TARE_VENDOR_CLI_SANDBOX',
        ):
            assert secret not in env

    assert claude_env['CLAUDE_CONFIG_DIR'] == str(tmp_path / 'claude')
    assert 'CODEX_HOME' not in claude_env and 'GEMINI_CLI_HOME' not in claude_env and 'AGY_HOME' not in claude_env

    assert codex_env['CODEX_HOME'] == str(tmp_path / 'codex')
    assert 'CLAUDE_CONFIG_DIR' not in codex_env and 'GEMINI_CLI_HOME' not in codex_env

    assert agy_env['GEMINI_CLI_HOME'] == str(tmp_path / 'gemini') and agy_env['AGY_HOME'] == str(tmp_path / 'agy')
    assert 'CODEX_HOME' not in agy_env and 'CLAUDE_CONFIG_DIR' not in agy_env


def test_resolve_sandbox_mode_reads_env_and_rejects_invalid(monkeypatch):
    monkeypatch.delenv('TARE_VENDOR_CLI_SANDBOX', raising=False)
    assert vendor_cli_sandbox.resolve_sandbox_mode() == 'auto'
    monkeypatch.setenv('TARE_VENDOR_CLI_SANDBOX', 'REQUIRED')
    assert vendor_cli_sandbox.resolve_sandbox_mode() == 'required'
    assert vendor_cli_sandbox.resolve_sandbox_mode('off') == 'off'
    with pytest.raises(ValueError, match='sandbox_mode'):
        vendor_cli_sandbox.resolve_sandbox_mode('permissive')


def test_mxc_and_bwrap_network_modes_change_policy_digest_and_arguments():
    deny_mxc = windows_mxc.MxcPolicy((r'C:\Windows',), (r'C:\work',), (r'C:\work\secret',), registry_read=True)
    egress_mxc = windows_mxc.MxcPolicy(
        (r'C:\Windows',), (r'C:\work',), (r'C:\work\secret',),
        registry_read=True, network_mode='public-egress',
    )
    assert windows_mxc.policy_sha256(deny_mxc) != windows_mxc.policy_sha256(egress_mxc)
    assert b'registryRead,internetClient' in windows_mxc.build_psec_spec(egress_mxc)
    assert b'100.64.0.0' in windows_mxc.build_psec_spec(egress_mxc)
    assert b'internetClient' not in windows_mxc.build_psec_spec(deny_mxc)
    with pytest.raises(ValueError, match='network_mode'):
        windows_mxc.MxcPolicy((r'C:\Windows',), (r'C:\work',), network_mode='any')

    offline_bwrap = linux_bwrap.BwrapPolicy(('/usr',), ('/tmp/work',), ('/tmp/work/secret',))
    egress_bwrap = linux_bwrap.BwrapPolicy(
        ('/usr',), ('/tmp/work',), ('/tmp/work/secret',), network_mode='host-egress',
    )
    assert linux_bwrap.policy_sha256(offline_bwrap) != linux_bwrap.policy_sha256(egress_bwrap)
    with pytest.raises(ValueError, match='network_mode'):
        linux_bwrap.BwrapPolicy(('/usr',), ('/tmp/work',), network_mode='open')

    args_offline = linux_bwrap.bwrap_arguments(
        [('/usr', '/usr', False)], [], cwd='/tmp/work', env={'PATH': '/usr/bin'},
        seccomp_fd=9, empty_fd=lambda: 10, prlimit='/usr/bin/prlimit', argv=['/usr/bin/true'],
        task_limit=1024, unshare_net=True,
    )
    args_egress = linux_bwrap.bwrap_arguments(
        [('/usr', '/usr', False)], [], cwd='/tmp/work', env={'PATH': '/usr/bin'},
        seccomp_fd=9, empty_fd=lambda: 10, prlimit='/usr/bin/prlimit', argv=['/usr/bin/true'],
        task_limit=1024, unshare_net=False,
    )
    assert '--unshare-net' in args_offline
    assert '--unshare-net' not in args_egress
    for required_flag in ('--unshare-user', '--disable-userns', '--unshare-pid', '--unshare-ipc',
                          '--cap-drop', '--remount-ro', '--seccomp'):
        assert required_flag in args_egress


@pytest.mark.skipif(sys.platform not in ('win32', 'linux'), reason='Supported OS sandbox platforms only')
def test_build_vendor_cli_policy_isolates_credentials_and_other_vendors(tmp_path, monkeypatch):
    home = tmp_path / 'home'
    home.mkdir()
    for folder in ('.claude', '.codex', '.gemini', '.ssh', '.aws'):
        (home / folder).mkdir()
    (home / '.claude.json').write_text('{}', encoding='utf-8')
    custom_codex = tmp_path / 'custom-codex'
    custom_codex.mkdir()
    monkeypatch.setenv('CODEX_HOME', str(custom_codex))

    # Place fake binary under home/.local/bin to verify exe_ro never climbs to $HOME or ~/.local.
    local_dir = home / '.local'
    bin_dir = local_dir / 'bin'
    bin_dir.mkdir(parents=True)
    unrelated_share = local_dir / 'share' / 'unrelated-app'
    unrelated_share.mkdir(parents=True)
    fake_exe = bin_dir / ('cli.exe' if os.name == 'nt' else 'cli')
    fake_exe.write_bytes(b'fake')

    root = tmp_path / 'tare-inference-run'
    root.mkdir()
    env_key = 'USERPROFILE' if os.name == 'nt' else 'HOME'

    claude_env = vendor_cli_sandbox.strict_cli_env('cli://claude', {'PATH': os.environ.get('PATH', ''), env_key: str(home)})
    claude_policy = vendor_cli_sandbox.build_vendor_cli_policy(
        'cli://claude', executable=fake_exe, root=root, env=claude_env,
    )
    norm = (lambda p: p.casefold()) if os.name == 'nt' else (lambda p: p)
    rw_norm = {norm(p) for p in claude_policy.read_write}
    ro_norm = {norm(p) for p in claude_policy.read_only}
    denied_norm = {norm(p) for p in claude_policy.denied}

    assert norm(str(home.resolve())) not in ro_norm
    assert norm(str(local_dir.resolve())) not in ro_norm
    assert norm(str(bin_dir.resolve())) in ro_norm
    assert norm(str((home / '.claude').resolve())) in rw_norm
    assert norm(str((home / '.codex').resolve())) not in rw_norm
    assert norm(str((home / '.gemini').resolve())) not in rw_norm
    assert norm(str((home / '.ssh'))) in denied_norm
    assert norm(str((home / '.aws'))) in denied_norm
    assert norm(str((home / '.codex'))) in denied_norm
    assert norm(str((home / '.gemini'))) in denied_norm
    assert norm(str(custom_codex)) in denied_norm

    codex_env = vendor_cli_sandbox.strict_cli_env(
        'cli://codex', {'PATH': os.environ.get('PATH', ''), env_key: str(home), 'CODEX_HOME': str(custom_codex)},
    )
    codex_policy = vendor_cli_sandbox.build_vendor_cli_policy(
        'cli://codex', executable=fake_exe, root=root, env=codex_env,
    )
    codex_rw = {norm(p) for p in codex_policy.read_write}
    codex_denied = {norm(p) for p in codex_policy.denied}
    assert norm(str(custom_codex.resolve())) in codex_rw
    assert norm(str((home / '.claude').resolve())) not in codex_rw
    assert norm(str((home / '.claude'))) in codex_denied
    assert norm(str((home / '.claude.json'))) in codex_denied
    assert norm(str((home / '.gemini'))) in codex_denied


@pytest.mark.skipif(sys.platform != 'win32', reason='Windows MXC live kernel test')
def test_windows_mxc_public_egress_run_pipe_process_blocks_files_and_private_subnets(tmp_path):
    sys_root = Path(os.environ.get('SystemRoot') or r'C:\Windows').resolve(strict=True)
    try:
        windows_mxc.MxcEnvironment(
            windows_mxc.MxcPolicy((str(sys_root),), (), (str(sys_root / 'tare-mxc-probe'),),
                                  registry_read=True, network_mode='public-egress')
        ).close()
    except OSError as exc:
        pytest.skip(f'Windows MXC PSEC public-egress unavailable: {exc}')

    work = (tmp_path / 'work').resolve()
    work.mkdir()
    denied_dir = work / '.aws'
    denied_dir.mkdir()
    denied_file = denied_dir / 'credentials'
    denied_file.write_text('aws_secret_access_key=TOPSECRET\n', encoding='utf-8')
    outside = (tmp_path / 'outside').resolve()
    outside.mkdir()
    outside_file = outside / 'secret.txt'
    outside_file.write_text('OUTSIDE_SECRET\n', encoding='utf-8')

    # Local loopback listener that MUST remain unreachable even in public-egress mode.
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.bind(('127.0.0.1', 0))
    listener.listen(1)
    loopback_port = listener.getsockname()[1]

    exe = str(Path(sys.executable).resolve(strict=True))
    ro = tuple(dict.fromkeys([
        str(sys_root),
        str(Path(sys.base_prefix).resolve(strict=True)),
        str(Path(sys.prefix).resolve(strict=True)),
    ]))
    policy = windows_mxc.MxcPolicy(
        ro, (str(work),), (str(denied_dir),),
        registry_read=True, network_mode='public-egress',
    )
    env = vendor_cli_sandbox.strict_cli_env('cli://codex', temp_dir=work)
    profile = windows_mxc.WindowsMxcProfile(
        policy, cwd=str(work), environment=env,
        job_limits=vendor_cli_sandbox.VENDOR_CLI_WINDOWS_JOB_LIMITS,
    )
    script = (
        'import json, socket, sys\n'
        'stdin_text = sys.stdin.read()\n'
        'out = {"stdin": stdin_text}\n'
        f'for label, path in [("outside", {str(outside_file)!r}), ("denied", {str(denied_file)!r})]:\n'
        '    try:\n'
        '        open(path).read()\n'
        '        out[label] = "LEAKED"\n'
        '    except PermissionError:\n'
        '        out[label] = "DENIED"\n'
        f'for label, addr in [("loopback", ("127.0.0.1", {loopback_port})), ("tailscale", ("100.64.0.1", 80)), ("lan", ("10.0.0.1", 80))]:\n'
        '    s = socket.socket()\n'
        '    s.settimeout(1.5)\n'
        '    try:\n'
        '        s.connect(addr)\n'
        '        out[label] = "ALLOWED"\n'
        '    except OSError as exc:\n'
        '        out[label] = f"ERR:{type(exc).__name__}:{getattr(exc, \"winerror\", exc.errno)}"\n'
        '    finally:\n'
        '        s.close()\n'
        'print(json.dumps(out))\n'
    )
    try:
        physical, stdout, stderr = managed_process.run_pipe_process(
            [exe, '-S', '-c', script],
            cwd=work, env=env, stdin=b'hello-mxc\n', timeout=15,
            process_factory=profile,
        )
    finally:
        listener.close()

    assert physical['cleanup_verified'] is True
    assert physical['exit_code'] == 0, stderr.decode('utf-8', errors='replace')
    assert physical['confinement']['backend'] == 'windows-mxc'
    assert physical['confinement']['network'] == 'public-egress'
    assert physical['resource_limits']['active_processes'] == 32
    payload = json.loads(stdout.decode('utf-8'))
    assert payload['stdin'] == 'hello-mxc\n'
    assert payload['outside'] == 'DENIED'
    assert payload['denied'] == 'DENIED'
    assert payload['loopback'] == 'ERR:PermissionError:10013'
    assert payload['tailscale'] == 'ERR:PermissionError:10013'
    assert payload['lan'] == 'ERR:PermissionError:10013'


@pytest.mark.skipif(sys.platform != 'linux', reason='Linux bubblewrap live kernel test')
def test_linux_bwrap_host_egress_run_pipe_process_masks_secrets_and_blocks_vsock(tmp_path):
    try:
        linux_bwrap.require_support()
    except OSError as exc:
        if os.environ.get('TARE_REQUIRE_SANDBOX') == '1':
            pytest.fail(f'TARE_REQUIRE_SANDBOX=1: {exc}')
        pytest.skip(str(exc))

    work = (tmp_path / 'work').resolve()
    work.mkdir()
    secret_dir = work / '.ssh'
    secret_dir.mkdir()
    secret_key = secret_dir / 'id_ed25519'
    secret_key.write_text('PRIVATE_KEY_DATA\n', encoding='utf-8')
    other_vendor = work / '.claude'
    other_vendor.mkdir()
    other_file = other_vendor / 'credentials.json'
    other_file.write_text('{"token":"secret"}\n', encoding='utf-8')
    outside = (tmp_path / 'outside').resolve()
    outside.mkdir()
    outside_file = outside / 'secret.txt'
    outside_file.write_text('OUTSIDE_SECRET\n', encoding='utf-8')

    env = {'PATH': os.environ.get('PATH', '/usr/bin:/bin'), 'HOME': str(work), 'TMPDIR': str(work)}
    policy = vendor_cli_sandbox.build_vendor_cli_policy(
        'cli://codex', executable=sys.executable, root=work, env=env,
    )
    profile = linux_bwrap.LinuxBwrapProfile(policy, cwd=str(work), environment=env)

    script = (
        'import errno, json, os, socket, sys\n'
        'out = {"stdin": sys.stdin.read()}\n'
        f'out["outside_exists"] = os.path.exists({str(outside_file)!r})\n'
        'try:\n'
        '    out["resolv_readable"] = len(open("/etc/resolv.conf").read()) > 0\n'
        'except OSError as exc:\n'
        '    out["resolv_readable"] = f"ERR:{exc}"\n'
        f'for label, path in [("ssh", {str(secret_key)!r}), ("claude", {str(other_file)!r})]:\n'
        '    try:\n'
        '        open(path).read()\n'
        '        out[label] = "LEAKED"\n'
        '    except PermissionError:\n'
        '        out[label] = "EACCES"\n'
        '    except FileNotFoundError:\n'
        '        out[label] = "ENOENT"\n'
        'try:\n'
        '    socket.socket(40, socket.SOCK_STREAM).close()\n'
        '    out["vsock"] = "ALLOWED"\n'
        'except OSError as exc:\n'
        '    out["vsock"] = errno.errorcode.get(exc.errno, str(exc.errno))\n'
        'print(json.dumps(out))\n'
    )
    physical, stdout, stderr = managed_process.run_pipe_process(
        [sys.executable, '-c', script],
        cwd=work, env=env, stdin=b'hello-bwrap\n', timeout=15,
        process_factory=profile,
    )
    assert physical['cleanup_verified'] is True
    assert physical['exit_code'] == 0, stderr.decode('utf-8', errors='replace')
    assert physical['confinement']['backend'] == 'linux-bwrap'
    assert physical['confinement']['network'] == 'host-egress'
    payload = json.loads(stdout.decode('utf-8'))
    assert payload['stdin'] == 'hello-bwrap\n'
    assert payload['outside_exists'] is False
    if Path('/etc/resolv.conf').exists():
        assert payload['resolv_readable'] is True
    assert payload['ssh'] == 'EACCES'
    assert payload['claude'] == 'EACCES'
    assert payload['vsock'] == 'EPERM'


def test_vendor_cli_client_required_mode_fails_closed_when_sandbox_unavailable(tmp_path, monkeypatch):
    monkeypatch.setattr(
        native_cli, 'probe_vendor_cli_sandbox',
        lambda: {'available': False, 'backend': None, 'network': None, 'reason': 'mxc_dll_init_failed: test'},
    )
    dispatched = []
    monkeypatch.setattr(native_cli, 'run_pipe_process', lambda *a, **k: dispatched.append((a, k)))

    client = native_cli.VendorCliClient(
        'cli://claude', executable=str(tmp_path / 'claude.exe'), version='2.1.280',
        sandbox_mode='required', qualification=AnyQualified(),
    )
    body = native_cli.cli_request(
        {'model': 'fixture', 'messages': [], 'tools': [{'function': {'name': 'read', 'parameters': {}}}]},
        structured=True, formatter=True,
    )
    with pytest.raises(ModelFailure, match='CLI_SANDBOX_UNAVAILABLE') as caught:
        client.post_observed('', body, execution())
    assert caught.value.not_started is True
    assert dispatched == []
    confinement = caught.value.transport_observation['cli_confinement']
    assert confinement['mode'] == 'required'
    assert confinement['sandboxed'] is False
    assert confinement['env_scrubbed'] is True
    assert confinement['reason'] == 'mxc_dll_init_failed: test'


def test_vendor_cli_client_auto_and_off_modes_record_honest_receipts_and_scrub_env(tmp_path, monkeypatch):
    monkeypatch.setenv('AWS_SECRET_ACCESS_KEY', 'aws-super-secret')
    monkeypatch.setenv('GITHUB_TOKEN', 'ghp-super-secret')
    monkeypatch.setenv('CODEX_HOME', str(tmp_path / 'codex-home'))

    fake_exe = tmp_path / ('claude.exe' if os.name == 'nt' else 'claude')
    fake_exe.write_bytes(b'binary')
    physical = dict(started=True, cleanup_verified=True, exit_code=0, cancelled=False, timeout=False, output_limit=False)
    body = native_cli.cli_request(
        {'model': 'fixture', 'messages': [], 'tools': [{'function': {'name': 'read', 'parameters': {}}}]},
        structured=True, formatter=True,
    )
    final_rows = '\n'.join(json.dumps(r) for r in structured_claude_rows()).encode()

    # 1. 'auto' with available probe attaches process_factory and records sandboxed=True.
    sentinel_factory = object()
    monkeypatch.setattr(
        native_cli, 'probe_vendor_cli_sandbox',
        lambda: {'available': True, 'backend': 'test-sandbox', 'network': 'public-egress', 'reason': None},
    )
    monkeypatch.setattr(
        native_cli, 'build_vendor_cli_factory',
        lambda endpoint, *, executable, root, env: (
            sentinel_factory,
            {'backend': 'test-sandbox', 'network': 'public-egress', 'policy_sha256': 'a' * 64,
             'resolved_executable': str(fake_exe)},
        ),
    )
    seen = []

    def fake_run(argv, **kwargs):
        seen.append((argv, kwargs))
        if '--version' in argv:
            return physical, b'2.1.280 (Claude Code)', b''
        return physical, final_rows, b''

    monkeypatch.setattr(native_cli, 'run_pipe_process', fake_run)
    client = native_cli.VendorCliClient(
        'cli://claude', executable=str(fake_exe), version='2.1.280',
        sandbox_mode='auto', qualification=AnyQualified(),
    )
    _, receipt = client.post_observed('', body, execution())
    assert receipt['cli_confinement'] == {
        'mode': 'auto', 'sandboxed': True, 'backend': 'test-sandbox',
        'network': 'public-egress', 'policy_sha256': 'a' * 64,
        'env_scrubbed': True, 'reason': None,
    }
    assert all(kw.get('process_factory') is sentinel_factory for _, kw in seen)
    for _, kw in seen:
        assert 'AWS_SECRET_ACCESS_KEY' not in kw['env']
        assert 'GITHUB_TOKEN' not in kw['env']
        assert 'CODEX_HOME' not in kw['env']

    # 2. 'off' skips process_factory while STILL scrubbing ambient secrets.
    seen.clear()
    client_off = native_cli.VendorCliClient(
        'cli://claude', executable=str(fake_exe), version='2.1.280',
        sandbox_mode='off', qualification=AnyQualified(),
    )
    _, receipt_off = client_off.post_observed('', body, execution())
    assert receipt_off['cli_confinement'] == {
        'mode': 'off', 'sandboxed': False, 'backend': None, 'network': None,
        'policy_sha256': None, 'env_scrubbed': True, 'reason': 'disabled_by_config',
    }
    assert all('process_factory' not in kw for _, kw in seen)
    for _, kw in seen:
        assert 'AWS_SECRET_ACCESS_KEY' not in kw['env']
        assert 'GITHUB_TOKEN' not in kw['env']

    # 3. 'auto' with unavailable host probe falls back honestly with reason and scrubbed env.
    seen.clear()
    monkeypatch.setattr(
        native_cli, 'probe_vendor_cli_sandbox',
        lambda: {'available': False, 'backend': None, 'network': None, 'reason': 'bwrap_userns_refused'},
    )
    client_fallback = native_cli.VendorCliClient(
        'cli://claude', executable=str(fake_exe), version='2.1.280',
        sandbox_mode='auto', qualification=AnyQualified(),
    )
    _, receipt_fb = client_fallback.post_observed('', body, execution())
    assert receipt_fb['cli_confinement'] == {
        'mode': 'auto', 'sandboxed': False, 'backend': None, 'network': None,
        'policy_sha256': None, 'env_scrubbed': True, 'reason': 'bwrap_userns_refused',
    }
    assert all('process_factory' not in kw for _, kw in seen)


def test_codex_discover_scrubs_ambient_secrets(tmp_path, monkeypatch):
    monkeypatch.setenv('AWS_SECRET_ACCESS_KEY', 'aws-leak')
    monkeypatch.setenv('GITHUB_TOKEN', 'gh-leak')
    monkeypatch.setenv('OPENAI_API_KEY', 'openai-leak')
    captured_envs = []
    physical = dict(started=True, cleanup_verified=True, exit_code=0, cancelled=False, timeout=False, output_limit=False)
    table = '\n'.join(
        f'{name} stable {"true" if name in native_cli_codex.ENABLED_FEATURES else "false"}'
        for name in sorted(native_cli_codex.REQUIRED_FEATURES)
    ).encode()

    def fake_run(argv, *, cwd, env, timeout, cancelled, max_output):
        captured_envs.append(dict(env))
        return physical, table, b''

    features = native_cli_codex.discover(str(tmp_path / 'codex'), tmp_path, execution(), fake_run, {})
    assert set(features) == set(native_cli_codex.REQUIRED_FEATURES)
    assert len(captured_envs) == 2
    for env in captured_envs:
        assert 'AWS_SECRET_ACCESS_KEY' not in env
        assert 'GITHUB_TOKEN' not in env
        assert 'OPENAI_API_KEY' not in env
        assert env['CODEX_HOME'] == str(tmp_path / 'feature-probe')


def test_vendor_guidance_version_probe_scrubs_ambient_secrets(monkeypatch):
    from compute_plane import vendor_guidance

    monkeypatch.setenv('AWS_SECRET_ACCESS_KEY', 'aws-guidance-secret')
    monkeypatch.setenv('GITHUB_TOKEN', 'gh-guidance-secret')
    monkeypatch.setenv('OPENAI_API_KEY', 'openai-guidance-secret')
    captured = []

    def fake_run(argv, **kwargs):
        captured.append(kwargs)
        return {'exit_code': 0}, b'2.1.325 (Claude Code)', b''

    monkeypatch.setattr(vendor_guidance, 'run_pipe_process', fake_run)
    assert vendor_guidance._version('/fake/claude') == '2.1.325'
    assert len(captured) == 1 and isinstance(captured[0].get('env'), dict)
    for key in ('AWS_SECRET_ACCESS_KEY', 'GITHUB_TOKEN', 'OPENAI_API_KEY'):
        assert key not in captured[0]['env']


def test_vendor_cli_client_sandbox_launch_error_fails_closed_under_required_and_honestly_under_auto(
    tmp_path, monkeypatch,
):
    fake_exe = tmp_path / ('claude.exe' if os.name == 'nt' else 'claude')
    fake_exe.write_bytes(b'binary')
    physical = dict(started=True, cleanup_verified=True, exit_code=0, cancelled=False, timeout=False, output_limit=False)
    body = native_cli.cli_request(
        {'model': 'fixture', 'messages': [], 'tools': [{'function': {'name': 'read', 'parameters': {}}}]},
        structured=True, formatter=True,
    )
    final_rows = '\n'.join(json.dumps(r) for r in structured_claude_rows()).encode()

    def failing_factory(*args, **kwargs):
        raise OSError('CreateProcessSecurityEnvironment failed: HRESULT 0x80070005')

    monkeypatch.setattr(
        native_cli, 'probe_vendor_cli_sandbox',
        lambda: {'available': True, 'backend': 'windows-mxc', 'network': 'public-egress', 'reason': None},
    )
    monkeypatch.setattr(
        native_cli, 'build_vendor_cli_factory',
        lambda endpoint, *, executable, root, env, **kw: (
            failing_factory,
            {'backend': 'windows-mxc', 'network': 'public-egress', 'policy_sha256': 'b' * 64,
             'resolved_executable': str(fake_exe)},
        ),
    )

    def fake_run(argv, **kwargs):
        if kwargs.get('process_factory') is not None:
            kwargs['process_factory'](argv)
        if '--version' in argv:
            return physical, b'2.1.280 (Claude Code)', b''
        return physical, final_rows, b''

    monkeypatch.setattr(native_cli, 'run_pipe_process', fake_run)

    # Under 'required', pre-launch factory error MUST raise CLI_SANDBOX_UNAVAILABLE with sandboxed=False.
    req_client = native_cli.VendorCliClient(
        'cli://claude', executable=str(fake_exe), version='2.1.280',
        sandbox_mode='required', qualification=AnyQualified(),
    )
    with pytest.raises(ModelFailure, match='CLI_SANDBOX_UNAVAILABLE') as caught:
        req_client.post_observed('', body, execution())
    assert caught.value.not_started is True
    assert caught.value.transport_observation['cli_confinement']['sandboxed'] is False
    assert 'sandbox_launch_error' in caught.value.transport_observation['cli_confinement']['reason']

    # Under 'auto', pre-launch factory error retries unsandboxed with honest sandboxed=False receipt.
    auto_client = native_cli.VendorCliClient(
        'cli://claude', executable=str(fake_exe), version='2.1.280',
        sandbox_mode='auto', qualification=AnyQualified(),
    )
    _, receipt = auto_client.post_observed('', body, execution())
    assert receipt['cli_confinement']['sandboxed'] is False
    assert 'sandbox_launch_error' in receipt['cli_confinement']['reason']


@pytest.mark.skipif(sys.platform != 'win32', reason='Windows Codex parent isolation check')
def test_windows_codex_policy_never_grants_parent_directory_with_sibling_requests(tmp_path):
    parent = tmp_path / 'tare-cli-work'
    mine = parent / 'tare-inference-a'
    sibling = parent / 'tare-inference-b'
    mine.mkdir(parents=True)
    sibling.mkdir(parents=True)
    (sibling / 'instructions.md').write_text('SIBLING_SECRET', encoding='utf-8')
    fake_exe = tmp_path / 'codex.exe'
    fake_exe.write_bytes(b'binary')
    env = vendor_cli_sandbox.strict_cli_env('cli://codex', {'PATH': os.environ.get('PATH', ''), 'USERPROFILE': str(tmp_path)})
    policy = vendor_cli_sandbox.build_vendor_cli_policy(
        'cli://codex', executable=fake_exe, root=mine, env=env,
    )
    ro_folded = {p.casefold() for p in policy.read_only}
    rw_folded = {p.casefold() for p in policy.read_write}
    assert str(parent.resolve()).casefold() not in ro_folded
    assert str(parent.resolve()).casefold() not in rw_folded
    assert str(sibling.resolve()).casefold() not in ro_folded
    assert str(mine.resolve()).casefold() in rw_folded
