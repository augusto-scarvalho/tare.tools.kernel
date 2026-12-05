"""OS-level transport sandbox and strict environment scrubbing for vendor CLIs (ISO-W6).

Confines official vendor inference CLIs (`cli://claude`, `cli://codex`, `cli://agy`) beyond
their own `--tools` / `--sandbox` flags and hooks:
- Strict environment allowlist (`strict_cli_env()`): strips cloud, VCS, package-registry,
  database, and cross-provider secrets from the child environment on every platform.
- Windows (`windows-mxc`, `network_mode='public-egress'`): confines filesystem to OS roots,
  the CLI runtime, the ephemeral `tare-inference-*` working directory, and only that single
  vendor's own state/auth directory; explicitly denies user credential folders (`.ssh`, `.aws`,
  `.gnupg`, `.kube`, `.docker`, `.npmrc`, `.pypirc`, `.netrc`, `.git-credentials`) and the
  other vendors' state folders; permits outbound HTTPS to public vendor endpoints while
  blocking loopback, RFC 1918 LAN, link-local/IMDS, and Tailscale/CGNAT CIDRs at the kernel.
- Linux (`linux-bwrap`, `network_mode='host-egress'`): retains user/PID/IPC namespaces,
  `--cap-drop ALL`, `--disable-userns`, `--remount-ro /`, seccomp BPF (blocking `AF_VSOCK`,
  `io_uring`, foreign architectures), `prlimit`, strict filesystem allowlist, and mode-000
  masks on user credential paths and cross-vendor state folders while permitting host egress
  for vendor API inference.

Sandbox modes (`TARE_VENDOR_CLI_SANDBOX` or explicit `sandbox_mode`):
- `'auto'` (default): runs inside the OS sandbox whenever the real host probe succeeds;
  records an honest `sandboxed=False` receipt with the exact probe reason when unavailable
  (while still enforcing `strict_cli_env()` and ephemeral `cwd`).
- `'required'`: fails closed (`CLI_SANDBOX_UNAVAILABLE`) if the OS sandbox cannot be launched.
- `'off'`: disables the OS process sandbox wrapper (still enforcing `strict_cli_env()`).
"""
from __future__ import annotations

import ntpath
import os
from pathlib import Path
import shutil
import sys
import tempfile
from typing import Any

SANDBOX_MODES = ('auto', 'required', 'off')
VENDOR_CLI_WINDOWS_JOB_LIMITS = (32, 2 * 1024**3, 4 * 1024**3)
DLL_INIT_FAILED = 0xC0000142

# Explicit safe baseline environment keys passed to vendor inference CLIs (never ambient secrets).
_ALLOWED_ENV_KEYS_COMMON = frozenset({
    'PATH', 'LANG', 'LANGUAGE', 'TERM', 'NO_COLOR', 'COLORTERM', 'TZ',
    'HOME', 'USER', 'LOGNAME', 'SHELL', 'TMPDIR', 'TEMP', 'TMP',
    'SSL_CERT_FILE', 'SSL_CERT_DIR', 'REQUESTS_CA_BUNDLE', 'NODE_EXTRA_CA_CERTS',
    'HTTP_PROXY', 'HTTPS_PROXY', 'NO_PROXY', 'ALL_PROXY',
    'http_proxy', 'https_proxy', 'no_proxy', 'all_proxy',
    'XDG_CONFIG_HOME', 'XDG_CACHE_HOME', 'XDG_DATA_HOME', 'XDG_STATE_HOME', 'XDG_RUNTIME_DIR',
})
_ALLOWED_ENV_KEYS_WIN = frozenset({
    'PATHEXT', 'SYSTEMROOT', 'WINDIR', 'COMSPEC', 'USERPROFILE', 'HOMEDRIVE', 'HOMEPATH',
    'APPDATA', 'LOCALAPPDATA', 'PROGRAMDATA', 'PROGRAMFILES', 'PROGRAMFILES(X86)',
    'COMMONPROGRAMFILES', 'COMMONPROGRAMFILES(X86)', 'OS', 'NUMBER_OF_PROCESSORS',
    'PROCESSOR_ARCHITECTURE', 'PROCESSOR_IDENTIFIER', 'USERNAME', 'USERDOMAIN',
    'COMPUTERNAME', 'PUBLIC', 'SYSTEMDRIVE',
})
_ALLOWED_ENV_KEYS_LINUX = frozenset({
    'DBUS_SESSION_BUS_ADDRESS', 'DISPLAY',
})
_VENDOR_ALLOWED_ENV = {
    'cli://claude': frozenset({'CLAUDE_CONFIG_DIR', 'CLAUDE_CODE_GIT_BASH_PATH'}),
    'cli://codex': frozenset({'CODEX_HOME'}),
    'cli://agy': frozenset({'GEMINI_CLI_HOME', 'AGY_HOME'}),
}
# Never passed even if a caller passes a custom base_env containing them.
_NEVER_ALLOWED_ENV = frozenset({
    'ANTHROPIC_API_KEY', 'ANTHROPIC_AUTH_TOKEN', 'CLAUDE_CODE_OAUTH_TOKEN',
    'ANTHROPIC_BASE_URL', 'CLAUDE_CODE_USE_BEDROCK', 'CLAUDE_CODE_USE_VERTEX',
    'CLAUDE_CODE_USE_FOUNDRY', 'GOOGLE_API_KEY', 'GEMINI_API_KEY',
    'GOOGLE_GEMINI_BASE_URL', 'OPENAI_API_KEY', 'OPENAI_BASE_URL', 'CODEX_API_KEY',
    'CLAUDE_CODE_EFFORT_LEVEL', 'CLAUDE_CODE_DISABLE_ADAPTIVE_THINKING',
    'CLAUDE_CODE_TOTAL_TOKENS_REMINDER', 'MAX_THINKING_TOKENS',
})

# User credential files/folders explicitly denied to every vendor CLI.
_CREDENTIAL_RELPATHS = (
    '.ssh', '.aws', '.gnupg', '.kube', '.docker',
    '.npmrc', '.pypirc', '.netrc', '_netrc', '.git-credentials',
)

_PROBE_CACHE: dict[str, Any] | None = None


def resolve_sandbox_mode(explicit: str | None = None) -> str:
    raw = os.environ.get('TARE_VENDOR_CLI_SANDBOX', 'auto') if explicit is None else explicit
    mode = str(raw).strip().lower()
    if mode not in SANDBOX_MODES:
        raise ValueError(f'vendor CLI sandbox_mode must be one of {SANDBOX_MODES}, got {raw!r}')
    return mode


def strict_cli_env(
    endpoint: str | None = None,
    base_env: dict[str, str] | None = None,
    *,
    temp_dir: str | Path | None = None,
) -> dict[str, str]:
    """Build a scrubbed allowlist environment for one vendor inference CLI (zero ambient cloud/VCS secrets)."""
    source = os.environ if base_env is None else base_env
    win = (os.name == 'nt')
    allowed_upper = {k.upper() for k in _ALLOWED_ENV_KEYS_COMMON}
    if win:
        allowed_upper |= _ALLOWED_ENV_KEYS_WIN
    else:
        allowed_upper |= {k.upper() for k in _ALLOWED_ENV_KEYS_LINUX}
    if endpoint in _VENDOR_ALLOWED_ENV:
        allowed_upper |= {k.upper() for k in _VENDOR_ALLOWED_ENV[endpoint]}
    elif endpoint is None:
        # Backward-compatible cli_env() with no endpoint keeps vendor path vars but still strips all secrets.
        for keys in _VENDOR_ALLOWED_ENV.values():
            allowed_upper |= {k.upper() for k in keys}
    never_upper = {k.upper() for k in _NEVER_ALLOWED_ENV}

    env: dict[str, str] = {}
    seen_upper: set[str] = set()
    for key, value in source.items():
        up = key.upper()
        if up in never_upper or up in seen_upper:
            continue
        if up in allowed_upper or up.startswith('LC_'):
            env[key] = value
            seen_upper.add(up)
    if temp_dir is not None:
        td = str(temp_dir)
        for target_key in (('TEMP', 'TMP') if win else ('TEMP', 'TMP', 'TMPDIR')):
            # Replace any case variant so validate_command_confinement never sees case-folded duplicates.
            for existing in [k for k in env if k.upper() == target_key]:
                del env[existing]
            env[target_key] = td
    return env


def _vendor_state_paths(endpoint: str, env: dict[str, str]) -> list[Path]:
    home = Path(env.get('USERPROFILE' if os.name == 'nt' else 'HOME') or str(Path.home()))
    paths: list[Path] = []
    if endpoint == 'cli://codex':
        codex_home = Path(env['CODEX_HOME']) if env.get('CODEX_HOME') else (home / '.codex')
        paths.append(codex_home)
    elif endpoint == 'cli://claude':
        claude_dir = Path(env['CLAUDE_CONFIG_DIR']) if env.get('CLAUDE_CONFIG_DIR') else (home / '.claude')
        paths.append(claude_dir)
        paths.append(home / '.claude.json')
    elif endpoint == 'cli://agy':
        gemini_dir = Path(env['GEMINI_CLI_HOME']) if env.get('GEMINI_CLI_HOME') else (home / '.gemini')
        paths.append(gemini_dir)
        if env.get('AGY_HOME'):
            paths.append(Path(env['AGY_HOME']))
        elif os.name == 'nt' and env.get('LOCALAPPDATA'):
            paths.append(Path(env['LOCALAPPDATA']) / 'agy')
    return paths


def _cross_vendor_denied_paths(endpoint: str, env: dict[str, str]) -> list[Path]:
    denied: list[Path] = []
    # Also check ambient os.environ for other vendors' custom home dirs (stripped from `env`) so they stay denied.
    merged = {**os.environ, **env}
    for other in ('cli://claude', 'cli://codex', 'cli://agy'):
        if other == endpoint:
            continue
        for candidate in (*_vendor_state_paths(other, env), *_vendor_state_paths(other, merged)):
            if candidate not in denied:
                denied.append(candidate)
    return denied


def _safe_existing_real(path: Path) -> str | None:
    try:
        if not path.exists():
            return None
        resolved = path.resolve(strict=True)
        # Never bind volume/filesystem root.
        if resolved.parent == resolved:
            return None
        return str(resolved)
    except OSError:
        return None


def _windows_path_has_alias(path: Path) -> bool:
    for part in (path, *path.parents):
        try:
            info = part.lstat()
        except OSError:
            continue
        if part.is_symlink() or bool(getattr(info, 'st_file_attributes', 0) & 0x400):
            return True
    return False


def _probe_windows_vendor_mxc() -> dict[str, Any]:
    from .managed_process import run_process
    from .windows_mxc import MxcEnvironment, MxcPolicy, WindowsMxcProfile
    from .workspace import isolated_child_environment

    root = os.environ.get('SystemRoot') or r'C:\Windows'
    try:
        MxcEnvironment(
            MxcPolicy((root,), (), (ntpath.join(root, 'tare-cli-sandbox-probe'),),
                      registry_read=True, network_mode='public-egress')
        ).close()
    except Exception as exc:
        return {'available': False, 'backend': None, 'network': None,
                'reason': f'mxc_unavailable: {str(exc)[:180]}'}

    exe = str(Path(sys.executable).resolve(strict=True))
    ro = tuple(dict.fromkeys([
        str(Path(root).resolve(strict=True)),
        str(Path(sys.base_prefix).resolve(strict=True)),
        str(Path(sys.prefix).resolve(strict=True)),
    ]))
    try:
        with tempfile.TemporaryDirectory(prefix='tare-cli-mxc-probe-') as directory:
            base = Path(directory).resolve(strict=True)
            tmp = base / 'tmp'
            dest = base / 'out'
            tmp.mkdir()
            dest.mkdir()
            policy = MxcPolicy(
                ro, (str(tmp),), (ntpath.join(root, 'tare-cli-sandbox-probe'),),
                registry_read=True, network_mode='public-egress',
            )
            env = isolated_child_environment({'PATH': os.pathsep.join([os.path.join(root, 'System32'), root])})
            profile = WindowsMxcProfile(policy, cwd=str(tmp), environment=env)
            result = run_process(
                [exe, '-S', '-c', 'import ctypes; ctypes.WinDLL("user32")'],
                cwd=str(tmp), dest=str(dest), timeout=10, env=env, max_output=65536,
                process_factory=profile,
            )
            code = result.get('exit_code')
            if code == 0 and not any(result.get(k) for k in ('cancelled', 'timeout', 'output_limit')):
                return {'available': True, 'backend': 'windows-mxc', 'network': 'public-egress', 'reason': None}
            stderr = (dest / 'stderr.txt').read_text(encoding='utf-8', errors='replace').strip()
            if (code == DLL_INIT_FAILED
                    or 'DLL) initialization routine failed' in stderr
                    or 'DLL initialization routine failed' in stderr):
                reason = f'mxc_dll_init_failed: exit {code} (0xC0000142 / STATUS_DLL_INIT_FAILED)'
            else:
                tail = stderr.splitlines()[-1][:180] if stderr else ''
                reason = f'mxc_launch_failed: exit {code}' + (f': {tail}' if tail else '')
            return {'available': False, 'backend': None, 'network': None, 'reason': reason}
    except Exception as exc:
        return {'available': False, 'backend': None, 'network': None,
                'reason': f'mxc_launch_failed: {str(exc)[:180]}'}


def probe_vendor_cli_sandbox(*, force: bool = False) -> dict[str, Any]:
    """Probe whether the OS transport sandbox for vendor CLIs works on this host (cached once per process)."""
    global _PROBE_CACHE
    if _PROBE_CACHE is not None and not force:
        return dict(_PROBE_CACHE)
    if sys.platform == 'win32':
        res = _probe_windows_vendor_mxc()
    elif sys.platform == 'linux':
        try:
            from . import linux_bwrap
            linux_bwrap.require_support()
            res = {'available': True, 'backend': 'linux-bwrap', 'network': 'host-egress', 'reason': None}
        except Exception as exc:
            res = {'available': False, 'backend': None, 'network': None, 'reason': str(exc)[:200]}
    else:
        res = {'available': False, 'backend': None, 'network': None,
               'reason': f'unsupported_platform:{sys.platform}'}
    _PROBE_CACHE = dict(res)
    return dict(res)


def _reset_probe_cache() -> None:
    global _PROBE_CACHE
    _PROBE_CACHE = None


def build_vendor_cli_policy(
    endpoint: str,
    *,
    executable: str | Path,
    root: str | Path,
    env: dict[str, str],
    extra_read_only: tuple[str | Path, ...] = (),
):
    """Construct the immutable OS sandbox policy (MxcPolicy on Windows, BwrapPolicy on Linux) for one vendor CLI."""
    exe_raw = Path(executable)
    exe_path = exe_raw.resolve(strict=True)
    root_path = Path(root).resolve(strict=True)
    home = Path(env.get('USERPROFILE' if os.name == 'nt' else 'HOME') or str(Path.home()))
    compute_dir = Path(__file__).resolve().parent

    # Executable install root: if binary lives in `<pkg>/bin/<name>`, admit `<pkg>` RO for sibling DLLs/assets,
    # unless `<pkg>` would climb to volume root, user home, ~/.local, or shared temp/system directories.
    home_real = home.resolve(strict=False)
    never_climb = {
        home_real,
        home_real / '.local',
        home_real / '.cargo',
        Path('/usr/local'),
        Path(tempfile.gettempdir()).resolve(strict=False),
    }

    def _exe_scope(path: Path) -> Path:
        parent = path.parent
        if (parent.name.lower() == 'bin' and parent.parent.parent != parent.parent
                and parent.parent not in never_climb):
            return parent.parent
        return parent

    exe_ro = _exe_scope(exe_path)

    if os.name == 'nt':
        from .windows_mxc import MxcPolicy
        sys_root = Path(os.environ.get('SystemRoot') or r'C:\Windows').resolve(strict=True)
        ro_cands = [
            sys_root,
            exe_ro,
            Path(sys.base_prefix).resolve(strict=True),
            Path(sys.prefix).resolve(strict=True),
            compute_dir,
            *(Path(p) for p in extra_read_only),
        ]
        if endpoint == 'cli://claude':
            git_bash = env.get('CLAUDE_CODE_GIT_BASH_PATH') or shutil.which('git')
            if git_bash:
                gb = Path(git_bash).resolve()
                # Admit Git installation root (e.g., C:\Program Files\Git) RO for bash.exe hook runner.
                git_root = gb.parent.parent if gb.parent.name.lower() in ('bin', 'cmd') else gb.parent
                if git_root.parent != git_root and git_root not in never_climb:
                    ro_cands.append(git_root)

        rw_cands: list[Path] = [root_path]
        for state_p in _vendor_state_paths(endpoint, env):
            if not state_p.exists() or _windows_path_has_alias(state_p):
                continue
            try:
                resolved_state = state_p.resolve(strict=True)
                if resolved_state.parent == resolved_state:
                    continue
                if resolved_state.is_file() and resolved_state.lstat().st_nlink != 1:
                    continue
                rw_cands.append(resolved_state)
            except OSError:
                continue

        ro_list: list[str] = []
        seen_rw = {str(p).casefold() for p in rw_cands}
        seen_ro: set[str] = set()
        for cand in ro_cands:
            real = _safe_existing_real(cand)
            if (real and real.casefold() not in seen_rw and real.casefold() not in seen_ro
                    and not _windows_path_has_alias(Path(real))):
                ro_list.append(real)
                seen_ro.add(real.casefold())
        rw_list = list(dict.fromkeys(str(p) for p in rw_cands))

        denied_list: list[str] = []
        seen_denied: set[str] = set()
        for rel in _CREDENTIAL_RELPATHS:
            p = home / rel
            if not _windows_path_has_alias(p):
                norm = ntpath.normpath(str(p))
                if norm.casefold() not in seen_denied and norm.casefold() not in seen_rw:
                    denied_list.append(norm)
                    seen_denied.add(norm.casefold())
        for xp in _cross_vendor_denied_paths(endpoint, env):
            if not xp.is_absolute() or _windows_path_has_alias(xp):
                continue
            norm = ntpath.normpath(str(xp))
            drive, tail = ntpath.splitdrive(norm)
            if not drive.endswith(':') or tail in ('', '\\'):
                continue
            if norm.casefold() not in seen_denied and norm.casefold() not in seen_rw:
                denied_list.append(norm)
                seen_denied.add(norm.casefold())
        # MxcPolicy enforces <= 32 entries per path group.
        return MxcPolicy(
            tuple(ro_list[:32]),
            tuple(rw_list[:32]),
            tuple(denied_list[:32]),
            registry_read=True,
            network_mode='public-egress',
        )

    if sys.platform == 'linux':
        from .linux_bwrap import BwrapPolicy, SYSTEM_ROOTS
        ro_list = list(SYSTEM_ROOTS)
        # On systemd-resolved / NetworkManager hosts, /etc/resolv.conf symlinks into /run/...;
        # bind only that resolved file RO so DNS works in bwrap without exposing /run sockets.
        resolv_real = _safe_existing_real(Path('/etc/resolv.conf'))
        if resolv_real and not any(resolv_real == r or resolv_real.startswith(r + '/') for r in SYSTEM_ROOTS):
            ro_list.append(resolv_real)
        exe_raw_dir = exe_raw.parent if exe_raw.is_absolute() and exe_raw.parent.exists() else None
        for cand in (exe_raw_dir, exe_ro, Path(sys.base_prefix), Path(sys.prefix), compute_dir):
            if cand is None:
                continue
            real = _safe_existing_real(cand)
            if real and real not in ro_list:
                ro_list.append(real)
        if exe_path.suffix == '':
            node_bin = shutil.which('node', path=env.get('PATH'))
            if node_bin:
                node_ro = _safe_existing_real(_exe_scope(Path(node_bin).resolve()))
                if node_ro and node_ro not in ro_list:
                    ro_list.append(node_ro)
        rw_list = [str(root_path)]
        for state_p in _vendor_state_paths(endpoint, env):
            real = _safe_existing_real(state_p)
            if real and real not in rw_list:
                rw_list.append(real)
        # BwrapPolicy forbids a path appearing in both read_only and read_write.
        rw_set = set(rw_list)
        ro_list = [p for p in dict.fromkeys(ro_list) if p not in rw_set]

        denied_list = [str(home / rel) for rel in _CREDENTIAL_RELPATHS]
        for xp in _cross_vendor_denied_paths(endpoint, env):
            if not xp.is_absolute():
                continue
            s = str(xp)
            if s != '/' and s not in denied_list and s not in rw_set:
                denied_list.append(s)
        return BwrapPolicy(
            tuple(ro_list),
            tuple(rw_list),
            tuple(dict.fromkeys(denied_list)),
            network_mode='host-egress',
        )

    raise OSError(f'unsupported_platform:{sys.platform}')


def build_vendor_cli_factory(
    endpoint: str,
    *,
    executable: str | Path,
    root: str | Path,
    env: dict[str, str],
    extra_read_only: tuple[str | Path, ...] = (),
):
    """Build a ready process_factory (`WindowsMxcProfile` or `LinuxBwrapProfile`) and its metadata dict."""
    policy = build_vendor_cli_policy(
        endpoint, executable=executable, root=root, env=env, extra_read_only=extra_read_only,
    )
    cwd_str = str(Path(root).resolve(strict=True))
    resolved_exe = str(Path(executable).resolve(strict=True))
    if os.name == 'nt':
        from .windows_mxc import WindowsMxcProfile, policy_sha256
        factory = WindowsMxcProfile(
            policy, cwd=cwd_str, environment=env, job_limits=VENDOR_CLI_WINDOWS_JOB_LIMITS,
        )
        return factory, {
            'backend': 'windows-mxc',
            'network': policy.network_mode,
            'policy_sha256': policy_sha256(policy),
            'resolved_executable': resolved_exe,
        }
    if sys.platform == 'linux':
        from .linux_bwrap import LinuxBwrapProfile, policy_sha256
        factory = LinuxBwrapProfile(policy, cwd=cwd_str, environment=env)
        return factory, {
            'backend': 'linux-bwrap',
            'network': policy.network_mode,
            'policy_sha256': policy_sha256(policy),
            'resolved_executable': resolved_exe,
        }
    raise OSError(f'unsupported_platform:{sys.platform}')
