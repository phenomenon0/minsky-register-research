#!/usr/bin/env python3
"""container_sandbox.py — Isolated rootless Podman sandbox for Terminal-Bench 2.1 tasks.

Security & experimental hygiene guarantees (PREREG v2 / Red-Team hardened):
  - Each (task, arm) trial runs in a brand-new container booted from the pinned image.
  - Initial directory listing uses timestamp-free `ls -A1F` (NO dynamic container-boot
    timestamps from `ls -la`, guaranteeing bit-exact Turn-1 identity between Arm A & Arm B).
  - `/tests` is NOT mounted and does NOT exist inside the container while the agent runs
    (zero oracle/test leakage).
  - Every agent command runs under in-container `timeout -k 5 <to> bash -lc ...` (when
    `timeout` is installed) plus host-side timeout backstop so runaway processes NEVER leak
    across turns or into `/tests/test.sh`.
  - Monotonic disk-state summary uses `podman diff <container>` (capturing edits anywhere
    in the container including `/etc/...` and mtime-preserved files, filtering cache/VCS noise).
  - Official `/tests/test.sh` is copied into `/tests` ONLY AFTER the agent terminates,
    executed verbatim, and graded strictly from `/logs/verifier/reward.txt`.
  - Containers are always forcefully removed in `close()`.
"""

from __future__ import annotations

import re
import subprocess
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class ExecResult:
    command: str
    exit_code: int
    stdout: str
    stderr: str
    wall_s: float
    timed_out: bool


_DIFF_IGNORE_PREFIXES = (
    "/tmp/.minsky_",
    "/var/lib/apt",
    "/var/lib/dpkg",
    "/var/cache/",
    "/var/log/apt",
    "/usr/share/",
    "/etc/ld.so.cache",
    "/root/.cache",
    "/proc/",
    "/sys/",
    "/dev/",
)
_DIFF_IGNORE_SEGMENTS = (
    "/.git/",
    "/__pycache__/",
    "/.pytest_cache/",
)


class PodmanTaskSandbox:
    def __init__(
        self,
        task_name: str,
        docker_image: str,
        tests_dir: str | Path,
        arm: str,
        cmd_timeout_s: int = 45,
        verifier_timeout_s: int = 180,
    ) -> None:
        self.task_name = task_name
        self.docker_image = docker_image
        self.tests_dir = Path(tests_dir)
        self.arm = arm
        self.cmd_timeout_s = cmd_timeout_s
        self.verifier_timeout_s = verifier_timeout_s
        safe_task = re.sub(r"[^a-zA-Z0-9_.-]+", "-", task_name)[:28]
        self.container_name = f"minsky-ab-{arm}-{safe_task}-{uuid.uuid4().hex[:8]}"
        self.started = False
        self.has_timeout_bin = False
        self.initial_pwd = "/app"
        self.initial_ls = ""

    def start(self) -> tuple[str, str]:
        """Boot fresh detached container and return deterministic (pwd, timestamp-free ls)."""
        p = subprocess.run(
            [
                "podman", "run", "-d", "--rm",
                "--name", self.container_name,
                self.docker_image,
                "sleep", "3600",
            ],
            capture_output=True, text=True, timeout=60,
        )
        if p.returncode != 0:
            raise RuntimeError(f"podman run failed ({self.container_name}): {p.stderr or p.stdout}")
        self.started = True

        # Deterministic, timestamp-free startup probe (excludes `.` and `..` and mtime!)
        probe = self.exec_cmd(
            "command -v timeout >/dev/null 2>&1 && echo HAS_TIMEOUT=1 || echo HAS_TIMEOUT=0; "
            "pwd; LC_ALL=C ls -A1F 2>/dev/null | head -n 30",
            timeout_s=20,
            use_in_container_timeout=False,
        )
        lines = probe.stdout.splitlines()
        if lines and lines[0].startswith("HAS_TIMEOUT="):
            self.has_timeout_bin = (lines[0].strip() == "HAS_TIMEOUT=1")
            lines = lines[1:]
        if lines:
            self.initial_pwd = lines[0].strip() or "/app"
            self.initial_ls = "\n".join(lines[1:31])
        return self.initial_pwd, self.initial_ls

    def exec_cmd(
        self,
        command: str,
        timeout_s: int | None = None,
        use_in_container_timeout: bool = True,
    ) -> ExecResult:
        if not self.started:
            raise RuntimeError("Container not started")
        to = int(timeout_s or self.cmd_timeout_s)
        t0 = time.perf_counter()
        timed_out = False
        if use_in_container_timeout and self.has_timeout_bin:
            argv = [
                "podman", "exec", self.container_name,
                "timeout", "-k", "5", str(to),
                "bash", "-lc", command,
            ]
            host_to = to + 10
        else:
            argv = ["podman", "exec", self.container_name, "bash", "-lc", command]
            host_to = to

        try:
            p = subprocess.run(
                argv,
                capture_output=True, text=True, errors="replace", timeout=host_to,
            )
            rc = p.returncode
            out = p.stdout or ""
            err = p.stderr or ""
            if use_in_container_timeout and self.has_timeout_bin and rc in (124, 137):
                # Distinguish real timeout (wall >= to - 0.5) from command returning 124/137 quickly
                if (time.perf_counter() - t0) >= max(0.5, to - 0.5):
                    timed_out = True
                    err = (err + f"\n[TIMEOUT after {to}s]").strip()
        except subprocess.TimeoutExpired as e:
            timed_out = True
            rc = 124
            out = (e.stdout.decode("utf-8", errors="replace") if isinstance(e.stdout, bytes) else (e.stdout or ""))
            err = (e.stderr.decode("utf-8", errors="replace") if isinstance(e.stderr, bytes) else (e.stderr or ""))
            err = (err + f"\n[TIMEOUT after {to}s]").strip()
        wall_s = round(time.perf_counter() - t0, 3)
        return ExecResult(
            command=command,
            exit_code=rc,
            stdout=out,
            stderr=err,
            wall_s=wall_s,
            timed_out=timed_out,
        )

    def monotonic_disk_summary(self, max_files: int = 12) -> str:
        """Return compact monotonic container-wide diff summary via `podman diff` (~20ms)."""
        if not self.started:
            return "(sandbox not running)"
        try:
            p = subprocess.run(
                ["podman", "diff", self.container_name],
                capture_output=True, text=True, errors="replace", timeout=15,
            )
            if p.returncode != 0:
                return f"cwd={self.initial_pwd}; modified_files=unknown"
            raw_entries: list[tuple[str, str]] = []
            for ln in p.stdout.splitlines():
                ln = ln.strip()
                if len(ln) < 3 or ln[1] != " ":
                    continue
                kind, path = ln[0], ln[2:].strip()
                if kind not in ("A", "C", "D"):
                    continue
                if any(path.startswith(pfx) for pfx in _DIFF_IGNORE_PREFIXES):
                    continue
                if any(seg in path or path.endswith(seg.rstrip("/")) for seg in _DIFF_IGNORE_SEGMENTS):
                    continue
                raw_entries.append((kind, path))

            # Filter out parent directory 'C' entries when a child path is already listed
            all_paths = {path for _, path in raw_entries}
            leaf_entries: list[str] = []
            for kind, path in sorted(raw_entries, key=lambda x: x[1]):
                if kind == "C" and any(other.startswith(path.rstrip("/") + "/") for other in all_paths):
                    continue
                leaf_entries.append(f"{kind}:{path}")

            if not leaf_entries:
                return f"cwd={self.initial_pwd}; changed_paths=none"
            shown = leaf_entries[:max_files]
            extra = f" (+{len(leaf_entries) - max_files} more)" if len(leaf_entries) > max_files else ""
            return f"cwd={self.initial_pwd}; changed_paths=" + ", ".join(shown) + extra
        except Exception:
            return f"cwd={self.initial_pwd}; changed_paths=unknown"

    def verify_official(self, log_dir: Path) -> dict[str, Any]:
        """Inject official /tests ONLY post-run, run /tests/test.sh, and read reward.txt."""
        if not self.started:
            return {"passed": False, "reward": 0.0, "error": "container_not_started"}
        log_dir.mkdir(parents=True, exist_ok=True)
        t0 = time.perf_counter()

        prep = subprocess.run(
            ["podman", "exec", self.container_name, "bash", "-lc", "rm -rf /tests /logs/verifier && mkdir -p /tests /logs/verifier"],
            capture_output=True, text=True, timeout=30,
        )
        if prep.returncode != 0:
            return {"passed": False, "reward": 0.0, "error": f"prep_fail: {prep.stderr[:200]}"}

        cp = subprocess.run(
            ["podman", "cp", f"{self.tests_dir}/.", f"{self.container_name}:/tests/"],
            capture_output=True, text=True, timeout=30,
        )
        if cp.returncode != 0:
            return {"passed": False, "reward": 0.0, "error": f"cp_tests_fail: {cp.stderr[:200]}"}

        timed_out = False
        try:
            ver = subprocess.run(
                ["podman", "exec", self.container_name, "bash", "/tests/test.sh"],
                capture_output=True, text=True, errors="replace", timeout=self.verifier_timeout_s,
            )
            ver_rc = ver.returncode
            ver_log = (ver.stdout or "") + "\n" + (ver.stderr or "")
        except subprocess.TimeoutExpired as e:
            timed_out = True
            ver_rc = 124
            out = (e.stdout.decode("utf-8", errors="replace") if isinstance(e.stdout, bytes) else (e.stdout or ""))
            err = (e.stderr.decode("utf-8", errors="replace") if isinstance(e.stderr, bytes) else (e.stderr or ""))
            ver_log = out + "\n" + err + f"\n[VERIFIER TIMEOUT after {self.verifier_timeout_s}s]"

        (log_dir / "verifier.log").write_text(ver_log, encoding="utf-8", errors="replace")

        rw = subprocess.run(
            ["podman", "exec", self.container_name, "cat", "/logs/verifier/reward.txt"],
            capture_output=True, text=True, timeout=15,
        )
        reward_raw = rw.stdout.strip() if rw.returncode == 0 else "MISSING"
        (log_dir / "reward.txt").write_text(reward_raw + "\n", encoding="utf-8")

        subprocess.run(
            ["podman", "cp", f"{self.container_name}:/logs/verifier/ctrf.json", str(log_dir / "ctrf.json")],
            capture_output=True, text=True, timeout=15,
        )

        try:
            reward_val = float(reward_raw)
        except ValueError:
            reward_val = 0.0

        return {
            "passed": reward_val >= 1.0,
            "reward": reward_val,
            "reward_raw": reward_raw,
            "verifier_rc": ver_rc,
            "verifier_timed_out": timed_out,
            "verifier_wall_s": round(time.perf_counter() - t0, 2),
            "verifier_log_path": str(log_dir / "verifier.log"),
            "verifier_tail": "\n".join(ver_log.strip().splitlines()[-12:]),
        }

    def close(self) -> None:
        if self.started:
            subprocess.run(
                ["podman", "rm", "-f", self.container_name],
                capture_output=True, text=True, timeout=30,
            )
            self.started = False

    def __enter__(self) -> "PodmanTaskSandbox":
        self.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()
