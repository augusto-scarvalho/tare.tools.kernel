"""Bounded host execution; descendants are contained even after an exit-zero timeout.

Windows children inherit a kill-on-close Job Object. The initial process is
assigned while suspended, before it can create an uncontained child. POSIX uses
a new process group (deliberate daemonisation is outside this containment).
Output goes to files so a descendant holding a pipe cannot stall communicate().
"""
from __future__ import annotations

from contextvars import ContextVar
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
from threading import Thread, Event
import time

ACTIVITY_SAMPLE_SECONDS = 1.0
_OUTPUT_TAIL: ContextVar = ContextVar('managed_process_output_tail', default=None)


def _read_file_tail(path, max_bytes):
    """Read at most the last `max_bytes` bytes of a file that may still be open for writing."""
    try:
        with Path(path).open('rb') as stream:
            stream.seek(0, os.SEEK_END)
            size = stream.tell()
            if size <= 0:
                return b''
            stream.seek(max(0, size - max_bytes))
            return stream.read(max_bytes)
    except OSError:
        return b''


def _trim_utf8_tail(text, max_bytes):
    """Keep the longest suffix of `text` whose UTF-8 encoding is at most `max_bytes` bytes."""
    if len(text.encode('utf-8')) <= max_bytes:
        return text
    out, used = [], 0
    for ch in reversed(text):
        size = len(ch.encode('utf-8'))
        if used + size > max_bytes:
            break
        out.append(ch)
        used += size
    out.reverse()
    return ''.join(out)


def _combine_tail(out, err, max_bytes):
    """Combine bounded tails of stdout and stderr without letting a stale or binary stream starve the other."""
    limit = max(1, min(int(max_bytes), 65536))
    if out and err:
        if limit == 1:
            return _trim_utf8_tail(err.decode('utf-8', errors='replace'), 1)
        out_text = out.decode('utf-8', errors='replace')
        err_text = err.decode('utf-8', errors='replace')
        out_len = len(out_text.encode('utf-8'))
        err_len = len(err_text.encode('utf-8'))
        sep = '' if out_text.endswith(('\n', '\r')) else '\n'
        sep_len = len(sep)
        if out_len + sep_len + err_len > limit:
            avail = max(1, limit - sep_len)
            half = max(1, avail // 2)
            if err_len <= half:
                out_text = _trim_utf8_tail(out_text, max(0, avail - err_len))
            elif out_len <= half:
                err_text = _trim_utf8_tail(err_text, max(0, avail - out_len))
            else:
                out_text = _trim_utf8_tail(out_text, max(1, avail - half))
                err_text = _trim_utf8_tail(err_text, half)
        return _trim_utf8_tail(out_text + (sep if out_text and err_text else '') + err_text, limit)
    return _trim_utf8_tail((out or err).decode('utf-8', errors='replace'), limit)


def read_output_tail(directory, max_bytes=4096):
    """Bounded UTF-8 tail of stdout.txt + stderr.txt inside a managed process output directory."""
    limit = max(1, min(int(max_bytes), 65536))
    folder = Path(directory)
    out = _read_file_tail(folder / 'stdout.txt', limit)
    err = _read_file_tail(folder / 'stderr.txt', limit)
    return _combine_tail(out, err, limit)


def current_output_tail(max_bytes=4096):
    """Read a bounded tail of the currently observed process's output from inside an on_progress callback."""
    reader = _OUTPUT_TAIL.get()
    if reader is None:
        return ''
    limit = max(1, min(int(max_bytes), 65536))
    try:
        return reader(limit)
    except Exception:
        return ''


def host_executable(name, *, required=False):
    """Resolve a native host tool from absolute PATH entries, never implicit cwd.

    Absolute PATH entries remain operator host configuration. Keep launcher links
    intact so vendor updates can replace their target without pinning an old release.
    Windows passive tools use .exe, never implicit batch shims.
    """
    if Path(name).name != name:
        raise ValueError('host_executable_requires_basename')
    if os.name == 'nt' and not Path(name).suffix:
        name += '.exe'
    current = Path.cwd().resolve()
    for entry in os.get_exec_path():
        folder = Path(entry)
        try:
            if not folder.is_absolute() or folder.resolve() == current:
                continue
            candidate = folder/name
            if candidate.is_file() and os.access(candidate, os.X_OK):
                return str(candidate.absolute())
        except (OSError, RuntimeError):
            continue  # An inaccessible or looping PATH entry cannot hide a later host tool.
    if required:
        raise FileNotFoundError('Native host executable not available on absolute PATH: '+name)
    return None


def _proc_stat(pid):
    """Fields of Linux /proc/<pid>/stat after the command name: [0] is field 3 (state), [19] field 22 (start time)."""
    return Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()


def owner_stamp():
    """TARE_OWNER value naming this process: '<pid>:<start time>', the start time empty where it cannot be read back."""
    try:
        start = _proc_stat(os.getpid())[19]
    except (OSError, IndexError):
        start = ''
    return f'{os.getpid()}:{start}'


def owner_alive(stamp):
    """True if the stamp's process runs, False if it provably does not, None if that cannot be told.

    False only for a pid that is gone, a zombie, or reused by a process that started at another time.
    """
    match = re.fullmatch(r'([1-9][0-9]*):(0|[1-9][0-9]*)', stamp) if isinstance(stamp, str) else None
    if match is None:
        return None
    try:
        _proc_stat(os.getpid())
    except (OSError, IndexError):
        return None  # No readable /proc here: nothing can be proved.
    try:
        fields = _proc_stat(int(match[1]))
        return fields[0] not in ('Z', 'X') and fields[19] == match[2]
    except (FileNotFoundError, ProcessLookupError):
        return False
    except (OSError, IndexError):
        return None


def owned_popen(argv, *, env=None, **options):
    """Popen for an unsandboxed child: on POSIX stamped with TARE_OWNER, on Linux also killed when tare dies.

    PR_SET_PDEATHSIG fires when the spawning thread ends, so a caller waits for the child in that thread.
    The exec shim keeps preexec_fn out of the threaded host; a command that cannot start still raises
    OSError here, as Popen would.
    """
    if os.name == 'nt':
        return subprocess.Popen(argv, env=env, **options)
    env = dict(os.environ if env is None else env, TARE_OWNER=owner_stamp())
    if not sys.platform.startswith('linux'):
        return subprocess.Popen(argv, env=env, **options)
    read, write = os.pipe()
    try:
        try:
            proc = subprocess.Popen([sys.executable, '-I', str(Path(__file__).with_name('owned_exec.py')),
                                     str(write), str(os.getpid()), *argv], env=env, pass_fds=(write,), **options)
        finally:
            os.close(write)
        error = os.read(read, 16)  # End of file once the shim's exec succeeded.
    finally:
        os.close(read)
    if error:
        proc.wait()
        raise OSError(int(error), os.strerror(int(error)), argv[0])
    return proc


def terminate_process_tree(process: subprocess.Popen[str]) -> None:
    if os.name == "nt":
        if process.poll() is not None:
            return
        subprocess.run(
            ["taskkill", "/PID", str(process.pid), "/T", "/F"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if process.poll() is None:
            process.kill()
        return

    try:
        os.killpg(process.pid, signal.SIGTERM)
        process.wait(timeout=1)
    except (ProcessLookupError, subprocess.TimeoutExpired):
        pass
    finally:
        # The leader can exit on TERM while a descendant ignores it.
        # Always finish cleaning the dedicated group, even after leader exit.
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


class WindowsJob:
    def __init__(self, *, resource_limits=None):
        import ctypes as c
        from ctypes import wintypes as w
        self.c = c
        self.k = c.WinDLL('kernel32', use_last_error=True)
        signatures = {
            'CreateJobObjectW': ([c.c_void_p, w.LPCWSTR], w.HANDLE),
            'SetInformationJobObject': ([w.HANDLE, c.c_int, c.c_void_p, w.DWORD], w.BOOL),
            'AssignProcessToJobObject': ([w.HANDLE, w.HANDLE], w.BOOL),
            'TerminateJobObject': ([w.HANDLE, w.UINT], w.BOOL),
            'QueryInformationJobObject': ([w.HANDLE, c.c_int, c.c_void_p, w.DWORD, c.c_void_p], w.BOOL),
            'OpenProcess': ([w.DWORD, w.BOOL, w.DWORD], w.HANDLE),
            'IsProcessInJob': ([w.HANDLE, w.HANDLE, c.POINTER(w.BOOL)], w.BOOL),
            'WaitForSingleObject': ([w.HANDLE, w.DWORD], w.DWORD),
            'CloseHandle': ([w.HANDLE], w.BOOL),
        }
        for name, (args, result) in signatures.items():
            fn = getattr(self.k, name); fn.argtypes = args; fn.restype = result

        class Basic(c.Structure):
            _fields_ = [('process_time', c.c_int64), ('job_time', c.c_int64), ('flags', w.DWORD),
                        ('min_ws', c.c_size_t), ('max_ws', c.c_size_t), ('active_limit', w.DWORD),
                        ('affinity', c.c_size_t), ('priority', w.DWORD), ('scheduling', w.DWORD)]

        class IO(c.Structure):
            _fields_ = [(name, c.c_uint64) for name in ('read_ops', 'write_ops', 'other_ops', 'read', 'write', 'other')]

        class Extended(c.Structure):
            _fields_ = [('basic', Basic), ('io', IO), ('process_memory', c.c_size_t),
                        ('job_memory', c.c_size_t), ('peak_process', c.c_size_t), ('peak_job', c.c_size_t)]

        class Accounting(c.Structure):
            _fields_ = [(name, c.c_int64) for name in ('user', 'kernel', 'period_user', 'period_kernel')]
            _fields_ += [(name, w.DWORD) for name in ('faults', 'total', 'active', 'terminated')]

        self.Accounting = Accounting
        self.handle = self.k.CreateJobObjectW(None, None)
        if not self.handle:
            raise c.WinError(c.get_last_error())
        limits = Extended(); limits.basic.flags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if resource_limits is not None:
            if (not isinstance(resource_limits, tuple) or len(resource_limits) != 3
                    or any(type(v) is not int or v <= 0 for v in resource_limits)
                    or resource_limits[0] > 32 or resource_limits[1] > 2 * 1024**3
                    or not resource_limits[1] <= resource_limits[2] <= 4 * 1024**3):
                self.close(); raise ValueError('invalid_windows_job_resource_limits')
            limits.basic.flags |= 0x8 | 0x100 | 0x200
            limits.basic.active_limit, limits.process_memory, limits.job_memory = resource_limits
        if not self.k.SetInformationJobObject(self.handle, 9, c.byref(limits), c.sizeof(limits)):
            self.close(); raise c.WinError(c.get_last_error())

    def assign_and_resume(self, proc):
        if not self.k.AssignProcessToJobObject(self.handle, int(proc._handle)):
            raise self.c.WinError(self.c.get_last_error())
        resume = self.c.WinDLL('ntdll').NtResumeProcess
        resume.argtypes = [self.c.c_void_p]; resume.restype = self.c.c_long
        status = resume(int(proc._handle))
        if status != 0:
            raise OSError(f'NtResumeProcess failed: {status}')

    def _accounting(self):
        info = self.Accounting()
        if not self.k.QueryInformationJobObject(self.handle, 1, self.c.byref(info), self.c.sizeof(info), None):
            raise self.c.WinError(self.c.get_last_error())
        return info

    def active(self):
        return self._accounting().active

    def cpu_ms(self):
        """User and kernel time of every process the job held, exited descendants included."""
        info = self._accounting()
        return (info.user + info.kernel) / 10000  # 100 ns units

    def _member_handles(self):
        """Pin current job members before termination, never reopen a historical PID."""
        from ctypes import wintypes as w
        c, handles = self.c, []
        class Members(c.Structure):
            _fields_ = [('assigned', w.DWORD), ('listed', w.DWORD), ('pids', c.c_size_t * 4096)]
        members = Members()
        if not self.k.QueryInformationJobObject(self.handle, 3, c.byref(members), c.sizeof(members), None):
            raise c.WinError(c.get_last_error())
        if members.listed != members.assigned or members.listed > 4096:
            raise OSError('windows_job_member_inventory_incomplete')
        try:
            for pid in members.pids[:members.listed]:
                handle = self.k.OpenProcess(0x101000, False, pid)  # SYNCHRONIZE | QUERY_LIMITED_INFORMATION
                if not handle:
                    error = c.get_last_error()
                    if error == 87:  # The observed process already exited and its PID no longer exists.
                        continue
                    raise c.WinError(error)
                member = w.BOOL()
                if not self.k.IsProcessInJob(handle, self.handle, c.byref(member)):
                    error = c.get_last_error()
                    self.k.CloseHandle(handle)
                    raise c.WinError(error)
                if member.value:
                    handles.append(handle)
                else:
                    self.k.CloseHandle(handle)  # PID reuse cannot turn a foreign process into our member.
            return handles
        except BaseException:
            for handle in handles:
                self.k.CloseHandle(handle)
            raise

    def terminate(self):
        handles = self._member_handles()
        try:
            if not self.k.TerminateJobObject(self.handle, 1):
                raise self.c.WinError(self.c.get_last_error())
            # ActiveProcesses can reach zero before an exiting member's handle is signaled.
            # Share one finite wait budget across the pinned members; callers still check accounting.
            until = time.monotonic() + 5
            for handle in handles:
                state = self.k.WaitForSingleObject(handle, max(0, int((until-time.monotonic())*1000)))
                if state == 258:
                    raise TimeoutError('windows_job_member_termination_unconfirmed')
                if state != 0:
                    raise self.c.WinError(self.c.get_last_error())
        finally:
            for handle in handles:
                self.k.CloseHandle(handle)

    def close(self):
        if self.handle:
            self.k.CloseHandle(self.handle); self.handle = None


def _group_live(pgid):
    # Linux /proc distinguishes harmless unreaped zombies from running children.
    if Path('/proc').is_dir():
        for folder in Path('/proc').iterdir():
            if folder.name.isdecimal():
                try:
                    fields = (folder / 'stat').read_text().rsplit(')', 1)[1].split()
                    if int(fields[2]) == pgid and fields[0] not in ('Z', 'X'):
                        return True
                except (FileNotFoundError, ProcessLookupError):
                    pass
        return False
    try:
        os.killpg(pgid, 0)
        return True
    except ProcessLookupError:
        return False


def _tree_cpu_ms(job, pgid):
    """CPU time of the contained tree, or None where it is not measured (neither a Windows job nor Linux)."""
    try:
        if job:
            return job.cpu_ms()
        if not sys.platform.startswith('linux'):
            return None
        ticks = 0
        for folder in Path('/proc').iterdir():
            if folder.name.isdecimal():
                try:
                    fields = (folder / 'stat').read_text().rsplit(')', 1)[1].split()
                    if int(fields[2]) == pgid:
                        # utime, stime, and cutime, cstime: a reaped member's time moves to the member that reaped it.
                        ticks += sum(map(int, fields[11:15]))
                except (FileNotFoundError, ProcessLookupError):
                    pass
        return ticks * 1000 / os.sysconf('SC_CLK_TCK')
    except Exception:
        return None


class _Activity:
    """Output and tree CPU, sampled about once a second; each 20 ms poll in between only reads a clock."""

    def __init__(self, idle_timeout, on_progress):
        if (idle_timeout is not None and (type(idle_timeout) not in (int, float) or not idle_timeout > 0)
                or on_progress is not None and not callable(on_progress)):
            raise ValueError('positive idle_timeout and callable on_progress required')
        self.idle_timeout, self.on_progress = idle_timeout, on_progress

    def start(self, result, read_cpu, read_tail=None):
        self.result, self.read_cpu, self.read_tail = result, read_cpu, read_tail
        self.started = self.sampled = self.active_at = time.monotonic()
        self.cpu = read_cpu()
        self.measured = self.cpu is not None
        result.update(stalled=False, idle_ms=0, cpu_ms=self.cpu, output_bytes=0,
                      activity='cpu+output' if self.measured else 'output')
        if self.on_progress is not None:
            result['progress_failures'] = 0

    def sample(self, output, now):
        cpu = self.read_cpu() if self.measured else None
        # A lost reading counts as work: a tree is never stopped for lack of a measurement.
        # Any measured CPU growth is work: a tree bound by I/O uses little of it (5 ms a second over five minutes
        # read as silence under a 1% threshold), and a slow process must never be taken for a stopped one.
        working = self.measured and (cpu is None or cpu > self.cpu)
        if working or output > self.result['output_bytes']:
            self.active_at = now
        if cpu is not None:
            self.result['cpu_ms'] += max(0, cpu - self.cpu)  # Linux: a member reaped outside the group drops out.
            self.cpu = cpu
        self.sampled = now
        self.result.update(idle_ms=(now - self.active_at) * 1000, output_bytes=output)

    def stalled(self, output):
        """True once a measured tree showed no activity for idle_timeout; progress runs on this thread."""
        now = time.monotonic()
        if now - self.sampled < ACTIVITY_SAMPLE_SECONDS:
            return False
        self.sample(output, now)
        if self.on_progress is not None:
            token = _OUTPUT_TAIL.set(self.read_tail)
            try:
                # A host that asks someone before stopping a silent tree gives no idle_timeout and answers here:
                # exactly True stops the tree now, as a stall (the tree keeps running while the host decides).
                if self.on_progress({'elapsed_ms': (now - self.started) * 1000, 'idle_ms': self.result['idle_ms'],
                                     'cpu_ms': self.result['cpu_ms'], 'output_bytes': output}) is True:
                    self.result['stopped_by_observer'] = True
                    return True
            except Exception:
                self.result['progress_failures'] += 1
            finally:
                _OUTPUT_TAIL.reset(token)
        return self.measured and self.idle_timeout is not None and now - self.active_at >= self.idle_timeout


def run_process(argv, *, cwd, dest, timeout, env=None, stdin=b'', cancelled=lambda: False, max_output=2097152, process_factory=None,
                idle_timeout=None, on_progress=None):
    """Return only after cleanup; unknown cleanup is a hard stop for the runner.

    `idle_timeout` (seconds) stops the tree like `timeout` once it showed no output and no CPU work for that long
    (`stalled`); it stops nothing where CPU is not measured. `on_progress` receives a sample about once a second.
    Either one adds `stalled`, `idle_ms`, `cpu_ms`, `output_bytes` and `activity` to the result.
    """
    if timeout <= 0:
        raise ValueError('positive wall budget required')
    activity = _Activity(idle_timeout, on_progress) if idle_timeout is not None or on_progress is not None else None
    dest = Path(dest); dest.mkdir(parents=True, exist_ok=True)
    (dest / 'stdin.txt').write_bytes(stdin)
    started = time.perf_counter(); job = None; proc = None
    result = {'exit_code': None, 'timeout': False, 'cancelled': False, 'output_limit': False, 'cleanup_verified': False,
              'containment': 'windows-job' if os.name == 'nt' else 'posix-process-group'}
    if cancelled():
        result.update(cancelled=True, cleanup_verified=True, wall_ms=0)
        return result
    try:
        if os.name == 'nt':
            resource_limits = getattr(process_factory, 'job_limits', None)
            job = WindowsJob(resource_limits=resource_limits) if resource_limits is not None else WindowsJob()
            if resource_limits is not None:
                result['resource_limits'] = list(resource_limits)
        with (dest / 'stdin.txt').open('rb') as inp, (dest / 'stdout.txt').open('wb') as out, (dest / 'stderr.txt').open('wb') as err:
            factory = process_factory if process_factory is not None else owned_popen
            proc = factory(argv, cwd=cwd, env=env, stdin=inp, stdout=out, stderr=err,
                **({'creationflags': 0x4} if job else {'start_new_session': True}))
            result['pid'] = proc.pid
            if activity:
                activity.start(result, lambda: _tree_cpu_ms(job, proc.pid),
                               read_tail=lambda limit: read_output_tail(dest, limit))
            confinement = getattr(proc, 'confinement_receipt', None)
            if confinement is not None:
                result['confinement'] = dict(confinement)
            if job:
                job.assign_and_resume(proc)
            try:
                until = time.monotonic() + timeout
                while proc.poll() is None:
                    resource_check = getattr(process_factory, 'resource_check', None)
                    if resource_check is not None:
                        try:
                            valid = resource_check() is True
                        except Exception:
                            valid = False
                        if not valid:
                            result['isolation_violation'] = True
                            break
                    if cancelled():
                        result['cancelled'] = True
                        break
                    if time.monotonic() >= until:
                        result['timeout'] = True
                        break
                    if out.tell() + err.tell() > max_output:
                        result['output_limit'] = True
                        break
                    if activity and activity.stalled(out.tell() + err.tell()):
                        result['stalled'] = True
                        break
                    time.sleep(.02)
                result['output_limit'] = out.tell() + err.tell() > max_output
                result['exit_code'] = proc.poll()
            except subprocess.TimeoutExpired:
                result['timeout'] = True
            finally:
                if activity:
                    activity.sample(out.tell() + err.tell(), time.monotonic())  # Before the kill ends the tree.
                # Always clean up, including a host's partial result with exit 0.
                result['descendants_at_exit'] = job.active() if job else int(_group_live(proc.pid))
                if job:
                    job.terminate()
                else:
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                proc.wait(timeout=5)
                until = time.monotonic() + 5
                while time.monotonic() < until:
                    if (job.active() == 0) if job else not _group_live(proc.pid):
                        result['cleanup_verified'] = True
                        break
                    time.sleep(.02)
    finally:
        try:
            # Also handles assignment/resume failures before proc.wait().
            if proc and proc.poll() is None:
                proc.kill(); proc.wait(timeout=5)
        finally:
            try:
                if job:
                    job.close()
            finally:
                close_process = getattr(proc, 'close_process', None) if proc else None
                if callable(close_process):
                    close_process()
    result['wall_ms'] = (time.perf_counter() - started) * 1000
    return result


def run_pipe_process(argv, *, cwd, timeout, stdin=b'', cancelled=lambda: False,
                     max_output=2097152, env=None, on_stdout=None, completed=None, idle_timeout=None, on_progress=None,
                     process_factory=None):
    """Finite trusted worker exchange, without persisting input or credentials.

    An owned finite writer keeps unread stdin off the supervising thread, including
    Windows where communicate(input, timeout) writes synchronously. The worker
    must bound its own output; the observed ceiling additionally stops violations.
    Reuses host containment, never signals a PID recovered from a prior session.
    With on_stdout, a trusted completed callback may prove a terminal protocol
    before process exit. Its output is still drained and cleanup verified.
    `idle_timeout` and `on_progress` supervise activity as in run_process (pipe bytes, stderr included).
    When `process_factory` is supplied (e.g., WindowsMxcProfile or LinuxBwrapProfile), the child
    is spawned through that sandbox factory over real OS pipes and its confinement receipt is recorded.
    """
    if timeout <= 0 or type(max_output) is not int or max_output < 1:
        raise ValueError('positive execution bounds required')
    activity = _Activity(idle_timeout, on_progress) if idle_timeout is not None or on_progress is not None else None
    streamed = process_factory is not None or on_stdout is not None or activity is not None
    started = time.monotonic()
    result = dict(exit_code=None, timeout=False, cancelled=False, output_limit=False,
                  cleanup_verified=False, containment='windows-job' if os.name == 'nt' else 'posix-process-group',
                  started=False)
    if cancelled():
        result.update(cancelled=True, cleanup_verified=True, wall_ms=0)
        return result, b'', b''
    job = proc = writer = None
    readers, buffers, overflow = [], [bytearray(), bytearray()], Event()
    out = err = b''
    parent_streams = []
    try:
        if os.name == 'nt':
            resource_limits = getattr(process_factory, 'job_limits', None) if process_factory is not None else None
            job = WindowsJob(resource_limits=resource_limits) if resource_limits is not None else WindowsJob()
            if resource_limits is not None:
                result['resource_limits'] = dict(active_processes=resource_limits[0],
                                                 process_memory_bytes=resource_limits[1],
                                                 job_memory_bytes=resource_limits[2])
        if process_factory is not None:
            raw_fds = []
            child_in = child_out = child_err = None
            parent_in = parent_out = parent_err = None
            try:
                in_r, in_w = os.pipe(); raw_fds.extend((in_r, in_w))
                out_r, out_w = os.pipe(); raw_fds.extend((out_r, out_w))
                err_r, err_w = os.pipe(); raw_fds.extend((err_r, err_w))
                child_in = os.fdopen(in_r, 'rb'); raw_fds.remove(in_r)
                parent_in = os.fdopen(in_w, 'wb'); raw_fds.remove(in_w)
                parent_out = os.fdopen(out_r, 'rb'); raw_fds.remove(out_r)
                child_out = os.fdopen(out_w, 'wb'); raw_fds.remove(out_w)
                parent_err = os.fdopen(err_r, 'rb'); raw_fds.remove(err_r)
                child_err = os.fdopen(err_w, 'wb'); raw_fds.remove(err_w)
                parent_streams = [parent_in, parent_out, parent_err]
                proc = process_factory(
                    argv, cwd=str(cwd), env=env, stdin=child_in, stdout=child_out, stderr=child_err,
                    **({'creationflags': 0x4} if job else {'start_new_session': True}),
                )
            except BaseException:
                for stream in (parent_in, parent_out, parent_err):
                    if stream is not None:
                        try:
                            stream.close()
                        except OSError:
                            pass
                parent_streams = []
                raise
            finally:
                for fd in raw_fds:
                    try:
                        os.close(fd)
                    except OSError:
                        pass
                for stream in (child_in, child_out, child_err):
                    if stream is not None:
                        try:
                            stream.close()
                        except OSError:
                            pass
            source = parent_in
            stdout_stream, stderr_stream = parent_out, parent_err
            receipt = getattr(proc, 'confinement_receipt', None)
            if isinstance(receipt, dict):
                result['confinement'] = receipt
        else:
            proc = subprocess.Popen(argv, cwd=cwd, env=env, stdin=subprocess.PIPE,
                stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                **({'creationflags': 0x4} if job else {'start_new_session': True}))
            source = proc.stdin
            proc.stdin = None  # communicate owns output; the finite writer owns input.
            stdout_stream, stderr_stream = proc.stdout, proc.stderr
        result.update(started=True, pid=proc.pid)
        if activity:
            def pipe_tail(limit):
                return _combine_tail(bytes(buffers[0][-limit:]), bytes(buffers[1][-limit:]), limit)
            activity.start(result, lambda: _tree_cpu_ms(job, proc.pid), read_tail=pipe_tail)
        if job:
            job.assign_and_resume(proc)
        def write_source():
            try:
                source.write(stdin)
                source.flush()
            except (BrokenPipeError, OSError):
                pass
            finally:
                try:
                    source.close()
                except OSError:
                    pass
        writer = Thread(target=write_source, daemon=True, name='tare-http-input')
        writer.start()
        if on_stdout is not None:
            result['observer_failures'] = 0
        if streamed:
            def read_output(stream, index):
                observer = on_stdout if index == 0 else None
                try:
                    while chunk := stream.read1(4096):
                        room = max(0, max_output + 1 - len(buffers[index]))
                        buffers[index].extend(chunk[:room])
                        if len(buffers[0]) + len(buffers[1]) > max_output:
                            overflow.set()
                        if observer is not None and not overflow.is_set():
                            try:
                                observer(chunk)  # Trusted bounded observer; never owns effects.
                            except Exception:
                                result['observer_failures'] += 1
                                observer = None
                finally:
                    stream.close()
            for index, stream in enumerate((stdout_stream, stderr_stream)):
                reader = Thread(target=read_output, args=(stream, index), daemon=True, name='tare-http-output')
                readers.append(reader); reader.start()
        while True:
            if cancelled():
                result['cancelled'] = True
                break
            remaining = timeout - (time.monotonic() - started)
            if remaining <= 0:
                result['timeout'] = True
                break
            if streamed:
                if overflow.is_set():
                    result['output_limit'] = True
                    break
                if proc.poll() is not None:
                    result['exit_code'] = proc.returncode
                    break
                if completed is not None and completed() is True:
                    # The trusted adapter proved its terminal protocol boundary.
                    # Cleanup still drains the pipes and verifies the owned tree.
                    result['protocol_complete'] = True
                    break
                if activity and activity.stalled(len(buffers[0]) + len(buffers[1])):
                    result['stalled'] = True
                    break
                time.sleep(min(.02, remaining))
                continue
            try:
                out, err = proc.communicate(timeout=min(.02, remaining))
                result['exit_code'] = proc.returncode
                break
            except subprocess.TimeoutExpired as exc:
                out, err = exc.output or b'', exc.stderr or b''
                if len(out) + len(err) > max_output:
                    result['output_limit'] = True
                    break
    finally:
        try:
            if proc:
                if activity:
                    activity.sample(len(buffers[0]) + len(buffers[1]), time.monotonic())  # Before the kill.
                if job:
                    job.terminate()
                else:
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                # Termination releases unread stdin and descendant-held pipes.
                # A failure here propagates: cleanup is never declared by timeout.
                if not streamed:
                    out, err = proc.communicate(timeout=5)
                else:
                    for reader in readers:
                        reader.join(timeout=5)
                    out, err = (bytes(b) for b in buffers)
                proc.wait(timeout=5)
                if writer:
                    writer.join(timeout=5)
                until = time.monotonic() + 5
                while time.monotonic() < until:
                    if (job.active() == 0) if job else not _group_live(proc.pid):
                        result['cleanup_verified'] = (writer is None or not writer.is_alive()) and all(not r.is_alive() for r in readers)
                        break
                    time.sleep(.02)
        finally:
            try:
                if proc and proc.poll() is None:
                    proc.kill()
                    proc.wait(timeout=5)
            finally:
                try:
                    if job:
                        job.close()
                finally:
                    close_process = getattr(proc, 'close_process', None) if proc else None
                    if callable(close_process):
                        close_process()
                    for stream in parent_streams:
                        try:
                            if not stream.closed:
                                stream.close()
                        except OSError:
                            pass
    result['output_limit'] |= len(out) + len(err) > max_output
    result['wall_ms'] = (time.monotonic() - started) * 1000
    return result, out[:max_output + 1], err[:max_output + 1]
