"""Run generated Python in a fresh Linux user, mount, PID and network namespace.

Return (status, stdout, stderr, files). 124 means wall timeout, 125 an
infrastructure error. A missing prerequisite never triggers host execution.
"""

import json
import math
import subprocess
from pathlib import Path


# The inner Python starts with -ISB. Set limits and syscall restrictions here
# so they apply to the candidate, without limiting other jobs on the host UID.
_WORKER = r"""
import ctypes as c
import errno
import resource
import runpy
import sys

try:
    for kind, limit in (
        (resource.RLIMIT_NPROC, 0),
        (resource.RLIMIT_CORE, 0),
        (resource.RLIMIT_NOFILE, 64),
        (resource.RLIMIT_CPU, int(sys.argv[1])),
        (resource.RLIMIT_AS, 2 << 30),
        (resource.RLIMIT_FSIZE, 4 << 20),
    ):
        resource.setrlimit(kind, (limit, limit))
    sc = c.CDLL("libseccomp.so.2")
    sc.seccomp_init.restype = c.c_void_p
    sc.seccomp_rule_add.argtypes = [c.c_void_p, c.c_uint, c.c_int, c.c_uint]
    sc.seccomp_load.argtypes = [c.c_void_p]
    sc.seccomp_release.argtypes = [c.c_void_p]
    ctx = sc.seccomp_init(0x7fff0000)  # SCMP_ACT_ALLOW
    if not ctx:
        raise RuntimeError("seccomp_init")
    for name in (
        "clone clone3 fork vfork execve execveat socket socketpair "
        "io_uring_setup io_uring_enter io_uring_register unshare setns "
        "ptrace process_vm_readv process_vm_writev pidfd_getfd kill tkill tgkill "
        "mount umount2 keyctl add_key request_key bpf perf_event_open"
    ).split():
        nr = sc.seccomp_syscall_resolve_name(name.encode())
        if nr < 0 or sc.seccomp_rule_add(ctx, 0x00050000 | errno.EPERM, nr, 0):
            raise RuntimeError("seccomp rule " + name)
    if sc.seccomp_load(ctx):
        raise RuntimeError("seccomp_load")
    sc.seccomp_release(ctx)
except Exception as exc:
    print("SANDBOX_INIT:", str(exc), file=sys.stderr)
    sys.exit(125)

sys.path.append("/packages")
sys.argv = ["__sandbox_entry__.py"]
runpy.run_path("__sandbox_entry__.py", run_name="__main__")
"""


# Only this trusted process has the outer stdout pipe. The program runs in a
# second interpreter, with no inherited fds besides /dev/null and bounded logs.
# All writable files live on the private tmpfs. Collect regular files only,
# after the only process able to modify them has exited.
_SUPERVISOR = r"""
import json
import math
import os
import stat
import subprocess
import sys
import tempfile
from pathlib import Path

request = json.load(sys.stdin)
for rel, content in request["files"].items():
    path = Path(rel)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
Path("__sandbox_entry__.py").write_text(request["code"], encoding="utf-8")
timeout = request["timeout"]
with tempfile.TemporaryFile(dir="/work") as out, tempfile.TemporaryFile(dir="/work") as err:
    try:
        proc = subprocess.run(
            [sys.executable, "-ISB", "-c", sys.argv[1], str(math.ceil(timeout) + 1)],
            stdin=subprocess.DEVNULL, stdout=out, stderr=err, timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        print(json.dumps([124, "", "SANDBOX_TIMEOUT", {}]))
        sys.exit()
    out.seek(0)
    err.seek(0)
    stdout, stderr = out.read((1 << 20) + 1), err.read((1 << 20) + 1)
    if max(len(stdout), len(stderr)) > (1 << 20):
        print(json.dumps([126, "", "SANDBOX_OUTPUT_LIMIT", {}]))
        sys.exit()
files = {}
total = 0
for root, dirs, names in os.walk(".", followlinks=False):
    if len(Path(root).parts) >= 16:
        dirs.clear()
    for name in names:
        path = Path(root, name)
        if path == Path("__sandbox_entry__.py"):
            continue
        info = path.lstat()
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size > 256000:
            continue
        total += info.st_size
        if total > (4 << 20) or len(files) >= 128:
            print(json.dumps([126, "", "SANDBOX_FILE_LIMIT", {}]))
            sys.exit()
        files[str(path)] = path.read_text(encoding="utf-8", errors="replace")
print(json.dumps([proc.returncode, stdout.decode(errors="replace").strip(),
                  stderr.decode(errors="replace").strip(), files]))
"""


def _command():
    python = Path("/home/omen/ml3090/bin/python3.11").resolve(strict=True)
    stdlib = python.parents[1] / "lib/python3.11"
    ml = Path("/home/omen/ml3090/lib/python3.11/site-packages")
    scipy = ml if (ml / "scipy").is_dir() else Path("/home/omen/.venvs/vllm/lib/python3.11/site-packages")
    cmd = [
        "/usr/bin/bwrap", "--die-with-parent", "--new-session", "--unshare-all",
        "--unshare-user", "--disable-userns", "--cap-drop", "ALL",
        "--hostname", "grader", "--clearenv",
        "--ro-bind", "/usr", "/usr", "--symlink", "usr/lib64", "/lib64",
        "--symlink", "usr/lib", "/lib", "--symlink", "usr/bin", "/bin",
        "--dev-bind", "/dev/null", "/dev/null", "--dev-bind", "/dev/urandom", "/dev/urandom",
        "--ro-bind", str(python), "/runtime/bin/python3.11",
        "--ro-bind", str(stdlib), "/runtime/lib/python3.11",
        "--dir", "/packages",
    ]
    for base, names in [(ml, ("numpy", "numpy.libs", "mpmath", "sympy")),
                        (scipy, ("scipy", "scipy.libs"))]:
        for name in names:
            pkg = base / name
            if pkg.is_dir() and not pkg.is_symlink():
                cmd.extend(["--ro-bind", str(pkg), f"/packages/{name}"])
    for name, value in {
        "HOME": "/work", "TMPDIR": "/tmp", "PATH": "/runtime/bin:/usr/bin",
        "LC_ALL": "C.UTF-8", "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1", "NUMEXPR_NUM_THREADS": "1",
    }.items():
        cmd.extend(["--setenv", name, value])
    return cmd + [
        "--size", str(32 << 20), "--tmpfs", "/work", "--symlink", "work", "/tmp",
        "--remount-ro", "/", "--chdir", "/work", "--",
        "/runtime/bin/python3.11", "-ISB", "-c", _SUPERVISOR, _WORKER,
    ]


def run_isolated_python(
    code: str, *, timeout_s: float = 5.0, files: dict[str, str] | None = None
) -> tuple[int, str, str, dict[str, str]]:
    """Execute only through bubblewrap. Never import candidate code into the caller."""
    files = files or {}
    if not math.isfinite(timeout_s) or not 0 < timeout_s <= 120:
        raise ValueError("Invalid sandbox timeout")
    if len(files) > 128 or sum(len(v.encode()) for v in files.values()) > (4 << 20):
        raise ValueError("Sandbox input file limit")
    if len(code.encode()) > (1 << 20):
        raise ValueError("Sandbox program length limit")
    for name in files:
        path = Path(name)
        if (not path.parts or path.is_absolute() or ".." in path.parts
                or str(path) != name or "\x00" in name or len(path.parts) > 16
                or path.parts[0] == "__sandbox_entry__.py"):
            raise ValueError("Invalid sandbox input file path")
    request = json.dumps({"code": code, "files": files, "timeout": timeout_s}).encode()
    try:
        result = subprocess.run(
            _command(), env={}, cwd="/", input=request, capture_output=True,
            timeout=timeout_s + 3, close_fds=True,
        )
        if result.returncode:
            return 125, "", "SANDBOX_SETUP: " + result.stderr[-2048:].decode(errors="replace").strip(), {}
        rc, out, err, outputs = json.loads(result.stdout)
        return rc, out, err, outputs
    except subprocess.TimeoutExpired:
        return 124, "", "SANDBOX_TIMEOUT", {}
    except (OSError, ValueError) as exc:
        return 125, "", f"SANDBOX_SETUP: {exc}", {}
