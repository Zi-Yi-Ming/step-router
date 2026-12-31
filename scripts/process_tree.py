"""Windows-only, attempt-bound subprocess tree execution for acceptance tests."""

from __future__ import annotations

import ctypes
import os
import subprocess
import threading
import time
from ctypes import wintypes
from dataclasses import dataclass
from typing import BinaryIO, Sequence

CREATE_SUSPENDED = 0x00000004
JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000
JobObjectExtendedLimitInformation = 9


class ProcessTreeError(RuntimeError):
    pass


@dataclass
class ManagedProcessResult:
    returncode: int | None
    stdout: str
    stderr: str
    timed_out: bool = False
    output_truncated: bool = False
    cleanup_error: str = ""


class _BasicLimitInformation(ctypes.Structure):
    _fields_ = [
        ("PerProcessUserTimeLimit", ctypes.c_longlong),
        ("PerJobUserTimeLimit", ctypes.c_longlong),
        ("LimitFlags", wintypes.DWORD),
        ("MinimumWorkingSetSize", ctypes.c_size_t),
        ("MaximumWorkingSetSize", ctypes.c_size_t),
        ("ActiveProcessLimit", wintypes.DWORD),
        ("Affinity", ctypes.c_size_t),
        ("PriorityClass", wintypes.DWORD),
        ("SchedulingClass", wintypes.DWORD),
    ]


class _IoCounters(ctypes.Structure):
    _fields_ = [
        ("ReadOperationCount", ctypes.c_ulonglong),
        ("WriteOperationCount", ctypes.c_ulonglong),
        ("OtherOperationCount", ctypes.c_ulonglong),
        ("ReadTransferCount", ctypes.c_ulonglong),
        ("WriteTransferCount", ctypes.c_ulonglong),
        ("OtherTransferCount", ctypes.c_ulonglong),
    ]


class _ExtendedLimitInformation(ctypes.Structure):
    _fields_ = [
        ("BasicLimitInformation", _BasicLimitInformation),
        ("IoInfo", _IoCounters),
        ("ProcessMemoryLimit", ctypes.c_size_t),
        ("JobMemoryLimit", ctypes.c_size_t),
        ("PeakProcessMemoryUsed", ctypes.c_size_t),
        ("PeakJobMemoryUsed", ctypes.c_size_t),
    ]


if os.name == "nt":
    _kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _ntdll = ctypes.WinDLL("ntdll", use_last_error=True)
    _kernel32.CreateJobObjectW.argtypes = [wintypes.LPVOID, wintypes.LPCWSTR]
    _kernel32.CreateJobObjectW.restype = wintypes.HANDLE
    _kernel32.SetInformationJobObject.argtypes = [
        wintypes.HANDLE, ctypes.c_int, wintypes.LPVOID, wintypes.DWORD,
    ]
    _kernel32.SetInformationJobObject.restype = wintypes.BOOL
    _kernel32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    _kernel32.AssignProcessToJobObject.restype = wintypes.BOOL
    _kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    _kernel32.CloseHandle.restype = wintypes.BOOL
    _ntdll.NtResumeProcess.argtypes = [wintypes.HANDLE]
    _ntdll.NtResumeProcess.restype = wintypes.LONG
    _ntdll.RtlNtStatusToDosError.argtypes = [wintypes.LONG]
    _ntdll.RtlNtStatusToDosError.restype = wintypes.ULONG


def _last_error(action: str) -> OSError:
    return OSError(ctypes.get_last_error(), f"{action}: {ctypes.FormatError(ctypes.get_last_error())}")


def _create_job() -> int:
    handle = _kernel32.CreateJobObjectW(None, None)
    if not handle:
        raise _last_error("CreateJobObjectW")
    return int(handle)


def _set_job_kill_on_close(job_handle: int) -> None:
    info = _ExtendedLimitInformation()
    info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    if not _kernel32.SetInformationJobObject(
        job_handle, JobObjectExtendedLimitInformation, ctypes.byref(info), ctypes.sizeof(info),
    ):
        raise _last_error("SetInformationJobObject")


def _assign_process_to_job(job_handle: int, process: subprocess.Popen) -> None:
    if not _kernel32.AssignProcessToJobObject(job_handle, int(process._handle)):
        raise _last_error("AssignProcessToJobObject")


def _resume_process(process: subprocess.Popen) -> None:
    status = _ntdll.NtResumeProcess(int(process._handle))
    if status < 0:
        code = _ntdll.RtlNtStatusToDosError(status)
        raise OSError(code, f"NtResumeProcess: {ctypes.FormatError(code)}")


def _close_job_handle(job_handle: int) -> None:
    if not _kernel32.CloseHandle(job_handle):
        raise _last_error("CloseHandle(job)")


class _BoundedOutput:
    def __init__(self, limit: int) -> None:
        self.limit = limit
        self.data = bytearray()
        self.truncated = False
        self.lock = threading.Lock()

    def add(self, chunk: bytes) -> None:
        with self.lock:
            remaining = self.limit - len(self.data)
            if remaining > 0:
                self.data.extend(chunk[:remaining])
            if len(chunk) > remaining:
                self.truncated = True

    def text(self, encoding: str, errors: str) -> str:
        with self.lock:
            return bytes(self.data).decode(encoding, errors)


class ManagedProcess:
    def __init__(self, process: subprocess.Popen, job_handle: int, *, capture_output: bool,
                 cleanup_timeout: float, max_output_bytes: int, encoding: str, errors: str) -> None:
        self.process = process
        self.job_handle: int | None = job_handle
        self.cleanup_timeout = cleanup_timeout
        self.encoding = encoding
        self.errors = errors
        self.stdout_output = _BoundedOutput(max_output_bytes)
        self.stderr_output = _BoundedOutput(max_output_bytes)
        self._reader_errors: list[str] = []
        self._threads: list[threading.Thread] = []
        self._result: ManagedProcessResult | None = None
        if capture_output:
            self._start_reader(process.stdout, self.stdout_output, "stdout")
            self._start_reader(process.stderr, self.stderr_output, "stderr")

    def _start_reader(self, stream: BinaryIO | None, output: _BoundedOutput, name: str) -> None:
        if stream is None:
            return

        def drain() -> None:
            try:
                while True:
                    chunk = stream.read(65536)
                    if not chunk:
                        return
                    output.add(chunk)
            except (OSError, ValueError) as exc:
                self._reader_errors.append(f"{name} reader: {type(exc).__name__}: {exc}")

        thread = threading.Thread(target=drain, name=f"acceptance-{name}-reader", daemon=True)
        thread.start()
        self._threads.append(thread)

    def poll(self) -> int | None:
        return self.process.poll()

    def wait(self, timeout: float) -> ManagedProcessResult:
        if self._result is not None:
            return self._result
        timed_out = False
        try:
            self.process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
        except BaseException:
            self._finish(timed_out=False)
            raise
        return self._finish(timed_out=timed_out)

    def close(self) -> ManagedProcessResult:
        return self._finish(timed_out=False)

    def _close_job(self, cleanup_errors: list[str]) -> None:
        handle, self.job_handle = self.job_handle, None
        if handle is None:
            return
        try:
            _close_job_handle(handle)
        except OSError as exc:
            cleanup_errors.append(f"job close: {type(exc).__name__}: {exc}")

    def _kill_owned_root(self, cleanup_errors: list[str], deadline: float) -> None:
        if self.process.poll() is None:
            try:
                self.process.kill()
            except ProcessLookupError:
                pass
            except OSError as exc:
                cleanup_errors.append(f"root kill: {type(exc).__name__}: {exc}")
        try:
            self.process.wait(timeout=max(0.0, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            cleanup_errors.append("root process did not exit within cleanup timeout")
        except OSError as exc:
            cleanup_errors.append(f"root wait: {type(exc).__name__}: {exc}")

    def _close_pipes(self, cleanup_errors: list[str]) -> None:
        for name, stream in (("stdout", self.process.stdout), ("stderr", self.process.stderr)):
            if stream is None:
                continue
            try:
                stream.close()
            except (OSError, ValueError) as exc:
                cleanup_errors.append(f"{name} close: {type(exc).__name__}: {exc}")

    def _finish(self, *, timed_out: bool) -> ManagedProcessResult:
        if self._result is not None:
            return self._result
        cleanup_errors: list[str] = []
        deadline = time.monotonic() + self.cleanup_timeout
        self._close_job(cleanup_errors)
        if self.process.poll() is None or cleanup_errors:
            self._kill_owned_root(cleanup_errors, deadline)
        else:
            try:
                self.process.wait(timeout=max(0.0, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                cleanup_errors.append("root process did not exit within cleanup timeout")
        for thread in self._threads:
            thread.join(max(0.0, deadline - time.monotonic()))
            if thread.is_alive():
                cleanup_errors.append(f"{thread.name} did not stop within cleanup timeout")
        if not any(thread.is_alive() for thread in self._threads):
            self._close_pipes(cleanup_errors)
        cleanup_errors.extend(self._reader_errors)
        self._result = ManagedProcessResult(
            returncode=self.process.returncode,
            stdout=self.stdout_output.text(self.encoding, self.errors),
            stderr=self.stderr_output.text(self.encoding, self.errors),
            timed_out=timed_out,
            output_truncated=self.stdout_output.truncated or self.stderr_output.truncated,
            cleanup_error="; ".join(cleanup_errors),
        )
        return self._result


def start_managed_process(
    command: Sequence[str | os.PathLike[str]], *, cwd: str | os.PathLike[str] | None = None,
    env: dict[str, str] | None = None, capture_output: bool = True, cleanup_timeout: float = 5.0,
    max_output_bytes: int = 1024 * 1024, encoding: str = "utf-8", errors: str = "replace",
) -> ManagedProcess:
    if os.name != "nt":
        raise ProcessTreeError("managed process trees require Windows Job Objects")
    if cleanup_timeout <= 0 or max_output_bytes < 0:
        raise ValueError("cleanup_timeout must be positive and max_output_bytes non-negative")
    process = subprocess.Popen(
        list(command), cwd=cwd, env=env, stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE if capture_output else subprocess.DEVNULL,
        stderr=subprocess.PIPE if capture_output else subprocess.DEVNULL,
        creationflags=CREATE_SUSPENDED, bufsize=0,
    )
    job_handle: int | None = None
    try:
        job_handle = _create_job()
        _set_job_kill_on_close(job_handle)
        _assign_process_to_job(job_handle, process)
        _resume_process(process)
        return ManagedProcess(
            process, job_handle, capture_output=capture_output, cleanup_timeout=cleanup_timeout,
            max_output_bytes=max_output_bytes, encoding=encoding, errors=errors,
        )
    except BaseException as exc:
        cleanup_errors: list[str] = []
        if job_handle is not None:
            try:
                _close_job_handle(job_handle)
            except OSError as cleanup_exc:
                cleanup_errors.append(f"job close: {cleanup_exc}")
        if process.poll() is None:
            try:
                process.kill()
            except ProcessLookupError:
                pass
            except OSError as cleanup_exc:
                cleanup_errors.append(f"root kill: {cleanup_exc}")
        try:
            process.wait(timeout=cleanup_timeout)
        except (OSError, subprocess.SubprocessError) as cleanup_exc:
            cleanup_errors.append(f"root wait: {cleanup_exc}")
        for stream in (process.stdout, process.stderr):
            if stream is not None:
                try:
                    stream.close()
                except (OSError, ValueError):
                    pass
        detail = f"managed subprocess startup failed: {type(exc).__name__}: {exc}"
        if cleanup_errors:
            detail += "; cleanup: " + "; ".join(cleanup_errors)
        raise ProcessTreeError(detail) from exc


def run_managed(
    command: Sequence[str | os.PathLike[str]], *, cwd: str | os.PathLike[str] | None = None,
    env: dict[str, str] | None = None, timeout: float, cleanup_timeout: float = 5.0,
    max_output_bytes: int = 1024 * 1024, encoding: str = "utf-8", errors: str = "replace",
) -> ManagedProcessResult:
    if timeout < 0:
        raise ValueError("timeout must be non-negative")
    process = start_managed_process(
        command, cwd=cwd, env=env, capture_output=True, cleanup_timeout=cleanup_timeout,
        max_output_bytes=max_output_bytes, encoding=encoding, errors=errors,
    )
    return process.wait(timeout)
