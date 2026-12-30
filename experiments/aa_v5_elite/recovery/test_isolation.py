"""Run `python3 -B -m unittest -v test_isolation` beside isolation.py before grading."""

import json
import os
import unittest
from unittest import mock

if __package__:
    from . import isolation
else:
    import isolation

run = isolation.run_isolated_python


class TestHost(unittest.TestCase):
    def test_invalid_paths_and_limits(self):
        for name in ("", "../anything", "/work/file", "./name", "a/../b", "a//b",
                     "__sandbox_entry__.py", "__sandbox_entry__.py/other", "bad\x00name"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                run("", files={name: "data"})
        for limit in (0, -1, float("inf"), float("nan")):
            with self.assertRaises(ValueError):
                run("", timeout_s=limit)
        with self.assertRaises(ValueError):
            run("", files={"large": "a" * ((4 << 20) + 1)})

    def test_no_fallback_when_bwrap_unavailable(self):
        with mock.patch.object(isolation.subprocess, "run", side_effect=FileNotFoundError) as spawn:
            self.assertEqual(run("print(6*7)")[0], 125)
            spawn.assert_called_once()
            self.assertEqual(spawn.call_args.args[0][0], "/usr/bin/bwrap")
            self.assertEqual(spawn.call_args.kwargs["env"], {})

    def test_no_fallback_on_namespace_error(self):
        error = isolation.subprocess.CompletedProcess([], 1, b"", b"namespace denied")
        with mock.patch.object(isolation.subprocess, "run", return_value=error) as spawn:
            rc, out, err, files = run("print(7)")
            self.assertEqual((rc, out, files), (125, "", {}))
            self.assertIn("namespace denied", err)
            spawn.assert_called_once()


class TestLive(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rc, out, err, _ = run("print(6*7)")
        if (rc, out) != (0, "42"):
            raise RuntimeError(f"Sandbox unavailable. Stop grading. rc={rc} {err}")

    def test_math_packages_and_future_import(self):
        rc, out, err, _ = run("""
from __future__ import annotations
import numpy as np
from scipy.integrate import quad
import sympy as s
print(int(np.sum([2, 3])), round(quad(lambda x: x, 0, 2)[0]), s.factorial(5))
""")
        self.assertEqual((rc, out), (0, "5 2 120"), err)

    def test_clean_environment_limits_and_no_network(self):
        with mock.patch.dict(os.environ, {"SANDBOX_CANARY": "private"}):
            rc, out, err, _ = run("""
import json, os, resource, socket
from pathlib import Path
assert os.environ["HOME"] == "/work" and "SANDBOX_CANARY" not in os.environ
assert not any(Path(p).exists() for p in ("/home", "/root", "/proc", "/run", "/etc", "/dev/nvidia0"))
assert os.statvfs("/usr").f_flag & os.ST_RDONLY
assert resource.getrlimit(resource.RLIMIT_NPROC) == (0, 0)
for limit in (resource.RLIMIT_AS, resource.RLIMIT_CPU, resource.RLIMIT_NOFILE, resource.RLIMIT_FSIZE):
    assert 0 < resource.getrlimit(limit)[1] < (1 << 32)
for family in (socket.AF_INET, socket.AF_UNIX):
    try:
        socket.socket(family)
    except PermissionError:
        continue
    raise AssertionError("socket allowed")
print(json.dumps({"cwd": os.getcwd()}))
""")
        self.assertEqual(rc, 0, err)
        self.assertEqual(json.loads(out), {"cwd": "/work"})

    def test_ephemeral_regular_files_only(self):
        rc, _, err, files = run("""
from pathlib import Path
import os
Path("out.txt").write_text(Path("data/in.txt").read_text().upper())
os.symlink("out.txt", "link")
os.symlink("/usr", "linked_dir")
os.mkfifo("fifo")
""", files={"data/in.txt": "café"})
        self.assertEqual(rc, 0, err)
        self.assertEqual(files, {"out.txt": "CAFÉ", "data/in.txt": "café"})
        self.assertEqual(run("from pathlib import Path; print(Path('out.txt').exists())")[:2], (0, "False"))

    def test_large_stdin_file_and_stdout(self):
        rc, out, err, _ = run("print(open('stdin.txt').read()[:424124])", files={"stdin.txt": "a" * 926470})
        self.assertEqual((rc, len(out)), (0, 424124), err)

    def test_timeout_failed_program_and_overflow(self):
        self.assertEqual(run("while True: pass", timeout_s=0.2)[0], 124)
        self.assertEqual(run("assert False")[0], 1)
        self.assertEqual(run("print('x' * (1 << 20))")[0], 126)


if __name__ == "__main__":
    unittest.main()
