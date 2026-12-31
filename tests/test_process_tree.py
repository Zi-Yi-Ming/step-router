from __future__ import annotations

import ctypes
import os
import subprocess
import sys
import tempfile
import unittest
from ctypes import wintypes
from pathlib import Path
from unittest.mock import patch


def _module():
    try:
        from scripts import process_tree
    except ImportError as exc:
        raise AssertionError("scripts.process_tree is required for managed acceptance subprocesses") from exc
    return process_tree


def _python(code: str) -> list[str]:
    return [sys.executable, "-c", code]


def _pid_exited(pid: int, timeout: float = 5.0) -> bool:
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel32.OpenProcess.restype = wintypes.HANDLE
    kernel32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    kernel32.WaitForSingleObject.restype = wintypes.DWORD
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel32.CloseHandle.restype = wintypes.BOOL
    handle = kernel32.OpenProcess(0x00100000, False, pid)
    if not handle:
        return True
    try:
        return kernel32.WaitForSingleObject(handle, int(timeout * 1000)) == 0
    finally:
        kernel32.CloseHandle(handle)


def _parent_child_code(parent_pid_file: Path, child_pid_file: Path, *, child_delay: float,
                       parent_delay: float, inherit_output: bool = False) -> str:
    child = (
        "import os,pathlib,time; "
        f"pathlib.Path({str(child_pid_file)!r}).write_text(str(os.getpid())); "
        f"time.sleep({child_delay!r})"
    )
    tail = (
        "child.wait(); print('parent-ok')"
        if not inherit_output
        else (
            f"\nwhile not pathlib.Path({str(child_pid_file)!r}).exists():\n"
            "    time.sleep(0.01)\n"
            "print('parent-exit')"
        )
    )
    return (
        "import os,pathlib,subprocess,sys,time; "
        f"pathlib.Path({str(parent_pid_file)!r}).write_text(str(os.getpid())); "
        f"child=subprocess.Popen([sys.executable,'-c',{child!r}]); "
        f"time.sleep({parent_delay!r}); "
        + tail
    )


@unittest.skipUnless(os.name == "nt", "Windows Job Object integration")
class ManagedProcessTreeTests(unittest.TestCase):
    def test_normal_parent_and_child_exit(self):
        module = _module()
        with tempfile.TemporaryDirectory() as tmp:
            parent_pid_file = Path(tmp) / "parent.pid"
            child_pid_file = Path(tmp) / "child.pid"
            result = module.run_managed(
                _python(_parent_child_code(parent_pid_file, child_pid_file, child_delay=0.1, parent_delay=0.2)),
                timeout=5, cleanup_timeout=2,
            )
            self.assertEqual(result.returncode, 0)
            self.assertIn("parent-ok", result.stdout)
            self.assertFalse(result.timed_out)
            self.assertFalse(result.output_truncated)
            self.assertEqual(result.cleanup_error, "")
            self.assertTrue(_pid_exited(int(parent_pid_file.read_text())))
            self.assertTrue(_pid_exited(int(child_pid_file.read_text())))

    def test_timeout_kills_parent_and_child(self):
        module = _module()
        with tempfile.TemporaryDirectory() as tmp:
            parent_pid_file = Path(tmp) / "parent.pid"
            child_pid_file = Path(tmp) / "child.pid"
            result = module.run_managed(
                _python(_parent_child_code(parent_pid_file, child_pid_file, child_delay=60, parent_delay=60)),
                timeout=0.5, cleanup_timeout=3,
            )
            self.assertTrue(result.timed_out)
            self.assertEqual(result.cleanup_error, "")
            self.assertTrue(_pid_exited(int(parent_pid_file.read_text())))
            self.assertTrue(_pid_exited(int(child_pid_file.read_text())))

    def test_child_holding_output_pipe_does_not_hang_cleanup(self):
        module = _module()
        with tempfile.TemporaryDirectory() as tmp:
            parent_pid_file = Path(tmp) / "parent.pid"
            child_pid_file = Path(tmp) / "child.pid"
            result = module.run_managed(
                _python(_parent_child_code(
                    parent_pid_file, child_pid_file, child_delay=60, parent_delay=0,
                    inherit_output=True,
                )),
                timeout=3, cleanup_timeout=3,
            )
            self.assertEqual(result.returncode, 0)
            self.assertIn("parent-exit", result.stdout)
            self.assertFalse(result.timed_out)
            self.assertTrue(_pid_exited(int(child_pid_file.read_text())))

    def test_missing_executable_is_a_startup_failure(self):
        module = _module()
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):
                module.run_managed([str(Path(tmp) / "missing.exe")], timeout=1)

    def test_job_assignment_failure_kills_owned_suspended_process(self):
        module = _module()
        created = []
        real_popen = subprocess.Popen

        def record_popen(*args, **kwargs):
            process = real_popen(*args, **kwargs)
            created.append(process)
            return process

        with patch.object(module.subprocess, "Popen", side_effect=record_popen), \
                patch.object(module, "_assign_process_to_job", side_effect=OSError("synthetic assign failure")):
            with self.assertRaises(module.ProcessTreeError):
                module.run_managed(_python("import time; time.sleep(60)"), timeout=1, cleanup_timeout=2)
        self.assertEqual(len(created), 1)
        self.assertTrue(_pid_exited(created[0].pid))

    def test_cleanup_failure_is_recorded_without_replacing_timeout(self):
        module = _module()
        real_close = module._close_job_handle

        def close_then_fail(handle):
            real_close(handle)
            raise OSError("synthetic close failure")

        with tempfile.TemporaryDirectory() as tmp:
            parent_pid_file = Path(tmp) / "parent.pid"
            child_pid_file = Path(tmp) / "child.pid"
            with patch.object(module, "_close_job_handle", side_effect=close_then_fail):
                result = module.run_managed(
                    _python(_parent_child_code(parent_pid_file, child_pid_file, child_delay=60, parent_delay=60)),
                    timeout=0.4, cleanup_timeout=3,
                )
            self.assertTrue(result.timed_out)
            self.assertIn("synthetic close failure", result.cleanup_error)
            self.assertTrue(_pid_exited(int(parent_pid_file.read_text())))
            self.assertTrue(_pid_exited(int(child_pid_file.read_text())))

    def test_output_is_bounded_and_truncation_is_recorded(self):
        module = _module()
        result = module.run_managed(
            _python("import sys; sys.stdout.write('o'*100000); sys.stderr.write('e'*100000)"),
            timeout=5, cleanup_timeout=2, max_output_bytes=32,
        )
        self.assertEqual(result.returncode, 0)
        self.assertEqual(result.stdout, "o" * 32)
        self.assertEqual(result.stderr, "e" * 32)
        self.assertTrue(result.output_truncated)

    def test_unrelated_process_is_not_terminated(self):
        module = _module()
        unrelated = subprocess.Popen(_python("import time; time.sleep(60)"))
        try:
            result = module.run_managed(_python("import time; time.sleep(60)"), timeout=0.4, cleanup_timeout=2)
            self.assertTrue(result.timed_out)
            self.assertIsNone(unrelated.poll())
        finally:
            unrelated.terminate()
            unrelated.wait(timeout=5)


if __name__ == "__main__":
    unittest.main()
