"""Isolated C11 & Python verifier for C7-CODE (public in-search + offline hidden grading).

Security & Determinism Guarantees:
  - Every verification runs in a fresh scratch directory under /tmp/minsky-omega-build/c7-code-arena/ver/.
  - Python runs with `python3 -I -B` (isolated mode, no user site-packages, no bytecode).
  - Public C11 runs `clang-21 -std=c11 -O1 -g -Wall -Wextra -Werror -fsanitize=address,undefined
    -fno-sanitize-recover=all` so memory safety & UB bugs produce immediate, crisp diagnostics.
  - Hidden C11 runs BOTH `gcc -std=c11 -O3 -Wall -Wextra -Werror` (performance/optimizer UB) AND
    `clang-21 -std=c11 -O1 -g -Wall -Wextra -Werror -fsanitize=address,undefined -fno-sanitize-recover=all`
    (memory safety/ASan/UBSan). Both MUST exit 0 and print exact `PASS <hidden_test_count>/<hidden_test_count>`.
  - Strict output parser: requires exact `PASS <k>/<n>` line with `n == expected_count`.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import hashlib
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Dict, List, Mapping, Optional, Tuple

from schema import CodeTask


SCRATCH_VER_ROOT = Path(os.environ.get("LLB_C7_VER_ROOT", "/var/tmp/minsky-omega-build/c7-code-arena/ver"))
CLANG_BIN = "/usr/bin/clang-21" if Path("/usr/bin/clang-21").is_file() else "clang"
GCC_BIN = "/usr/bin/gcc" if Path("/usr/bin/gcc").is_file() else "gcc"

_PASS_RE = re.compile(r"^PASS\s+(\d+)/(\d+)\s*$")
_TMASK_RE = re.compile(r"^C7_TMASK\s+([0-9a-fA-F]+)\s+(\d+)/(\d+)\s*$")
_FAIL_NAME_RE = re.compile(r"^FAIL\s+([^\s:]+)")


@dataclass(frozen=True)
class VerifyResult:
    ok: bool
    passed: int
    total: int
    compile_error: bool
    timeout: bool
    sanitizer_error: bool
    returncode: int
    diagnostic: str
    fail_signature: str
    wall_sec: float
    gcc_o3_ok: Optional[bool] = None
    clang_asan_ok: Optional[bool] = None
    summary_found: bool = False
    passed_mask: Optional[int] = None
    failed_tests: Tuple[str, ...] = ()


def _make_fail_sig(tag: str, diag: str) -> str:
    return hashlib.sha256(f"{tag}|{diag[:180]}".encode("utf-8", errors="replace")).hexdigest()[:16]


def _write_tree(root: Path, files: Mapping[str, str]) -> None:
    for rel, content in files.items():
        if rel.startswith("/") or ".." in Path(rel).parts:
            raise ValueError(f"Illegal path in workspace tree: {rel!r}")
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")


def _instrument_public_driver(src: str, language: str, expected_total: int) -> str:
    """Instrument scratch copy ONLY (never modifies frozen manifests) to emit C7_TMASK <hex> <p>/<t>."""
    if expected_total <= 0 or expected_total > 62:
        return src
    if language == "c11":
        if "tests[i].fn()" in src:
            out = src.replace("int passed = 0", "unsigned long long _c7_mask = 0ULL; int passed = 0", 1)
            out = out.replace("passed++;", "{ passed++; _c7_mask |= (1ULL << (unsigned)i); }", 1)
            out = out.replace(
                'printf("PASS %d/%d\\n", passed, total);',
                'printf("C7_TMASK %llx %d/%d\\nPASS %d/%d\\n", _c7_mask, passed, total, passed, total);',
                1,
            )
            return out
        matches = list(re.finditer(r"\bpassed\+\+;", src))
        if len(matches) == expected_total:
            out = src.replace("int passed = 0;", "unsigned long long _c7_mask = 0ULL;\n    int passed = 0;", 1)
            idx = 0
            def _repl_c(_m: re.Match[str]) -> str:
                nonlocal idx
                bit = idx
                idx += 1
                return f"{{ passed++; _c7_mask |= (1ULL << {bit}u); }}"
            out = re.sub(r"\bpassed\+\+;", _repl_c, out)
            out = out.replace(
                'printf("PASS %d/%d\\n", passed, total);',
                'printf("C7_TMASK %llx %d/%d\\nPASS %d/%d\\n", _c7_mask, passed, total, passed, total);',
                1,
            )
            return out
        return src
    if language == "python":
        if "for name, fn in TESTS:" in src:
            out = src.replace("passed = 0", "_c7_mask = 0\n    passed = 0", 1)
            out = out.replace("for name, fn in TESTS:", "for _c7_i, (name, fn) in enumerate(TESTS):", 1)
            out = out.replace("passed += 1", "passed += 1; _c7_mask |= (1 << _c7_i)", 1)
            out = out.replace(
                'print(f"PASS {passed}/{len(TESTS)}")',
                'print(f"C7_TMASK {_c7_mask:x} {passed}/{len(TESTS)}")\n    print(f"PASS {passed}/{len(TESTS)}")',
                1,
            )
            return out
        matches = list(re.finditer(r"\bpassed\s*\+=\s*1\b", src))
        if len(matches) == expected_total:
            out = src.replace("passed = 0", "_c7_mask = 0\n    passed = 0", 1)
            idx = 0
            def _repl_py(_m: re.Match[str]) -> str:
                nonlocal idx
                bit = idx
                idx += 1
                return f"passed += 1; _c7_mask |= (1 << {bit})"
            out = re.sub(r"\bpassed\s*\+=\s*1\b", _repl_py, out)
            out = out.replace(
                'print(f"PASS {passed}/{total}")',
                'print(f"C7_TMASK {_c7_mask:x} {passed}/{total}")\n    print(f"PASS {passed}/{total}")',
                1,
            )
            return out
    return src


def _parse_pass_and_diag(
    stdout: str, stderr: str, expected_total: int,
) -> Tuple[int, int, str, bool, Optional[int], Tuple[str, ...]]:
    passed = 0
    total = expected_total
    found_pass = False
    first_fail = ""
    passed_mask: Optional[int] = None
    failed_tests: List[str] = []
    for ln in stdout.splitlines():
        s = ln.strip()
        mm = _TMASK_RE.match(s)
        if mm:
            m_val = int(mm.group(1), 16)
            m_p = int(mm.group(2))
            m_t = int(mm.group(3))
            if m_t == expected_total and bin(m_val).count("1") == m_p and (m_val >> expected_total) == 0:
                passed_mask = m_val
            continue
        m = _PASS_RE.match(s)
        if m:
            passed = int(m.group(1))
            total = int(m.group(2))
            found_pass = True
        else:
            fm = _FAIL_NAME_RE.match(s)
            if fm:
                fname = fm.group(1)[:64]
                if fname not in failed_tests:
                    failed_tests.append(fname)
            if not first_fail and (s.startswith("FAIL") or "AssertionError" in s or "Error:" in s):
                first_fail = s[:220]
    if not first_fail:
        for ln in stderr.splitlines():
            s = ln.strip()
            if s and (
                "AddressSanitizer" in s
                or "UndefinedBehaviorSanitizer" in s
                or "runtime error:" in s
                or "ERROR:" in s
                or "Error:" in s
                or "FAIL" in s
                or "Traceback" in s
            ):
                first_fail = s[:220]
                break
    if not first_fail:
        tail = [ln.strip() for ln in (stderr.splitlines() + stdout.splitlines()) if ln.strip()]
        first_fail = tail[-1][:220] if tail else "no diagnostic output"
    if not found_pass:
        passed = 0
        passed_mask = None
    elif passed_mask is not None and (total != expected_total or bin(passed_mask).count("1") != passed):
        passed_mask = None
    return passed, total, first_fail, found_pass, passed_mask, tuple(failed_tests)


def _extract_compiler_error(stderr: str) -> str:
    for ln in stderr.splitlines():
        s = ln.strip()
        if "error:" in s or "fatal error:" in s:
            return s[:220]
    for ln in stderr.splitlines():
        s = ln.strip()
        if s:
            return s[:220]
    return "compilation failed"


def _run_c11_once(
    workdir: Path,
    compiler: str,
    flags: List[str],
    sources: List[str],
    driver: str,
    bin_name: str,
    expected_total: int,
    timeout_sec: float,
    *,
    is_sanitizer: bool = False,
) -> VerifyResult:
    t0 = time.monotonic()
    bin_path = workdir / bin_name
    cmd = [compiler, "-std=c11", *flags, f"-I{workdir}", *sources, driver, "-lm", "-o", str(bin_path)]
    try:
        cp = subprocess.run(
            cmd, cwd=workdir, capture_output=True, text=True, timeout=max(10.0, timeout_sec * 2.0)
        )
    except subprocess.TimeoutExpired:
        dt = round(time.monotonic() - t0, 6)
        diag = f"{compiler} compile timeout"
        return VerifyResult(False, 0, expected_total, True, True, False, -1, diag, _make_fail_sig("compile_to", diag), dt)

    if cp.returncode != 0:
        dt = round(time.monotonic() - t0, 6)
        diag = _extract_compiler_error(cp.stderr)
        return VerifyResult(False, 0, expected_total, True, False, False, cp.returncode, diag, _make_fail_sig("compile", diag), dt)

    env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "LC_ALL": "C"}
    if is_sanitizer:
        env["ASAN_OPTIONS"] = "detect_leaks=1:abort_on_error=1:halt_on_error=1:symbolize=0"
        env["UBSAN_OPTIONS"] = "halt_on_error=1:print_stacktrace=0"

    try:
        rp = subprocess.run(
            [str(bin_path)], cwd=workdir, env=env, capture_output=True, text=True, timeout=timeout_sec
        )
    except subprocess.TimeoutExpired:
        dt = round(time.monotonic() - t0, 6)
        diag = f"timeout after {timeout_sec:.1f}s (possible infinite loop or O(N^2) blowup)"
        return VerifyResult(False, 0, expected_total, False, True, False, -1, diag, _make_fail_sig("timeout", diag), dt)

    dt = round(time.monotonic() - t0, 6)
    passed, total, diag, found_pass, pmask, ftests = _parse_pass_and_diag(rp.stdout, rp.stderr, expected_total)
    san_err = bool(
        is_sanitizer
        and rp.returncode != 0
        and (
            "AddressSanitizer" in rp.stderr
            or "LeakSanitizer" in rp.stderr
            or "UndefinedBehaviorSanitizer" in rp.stderr
            or "runtime error:" in rp.stderr
            or rp.returncode < 0
        )
    )
    ok = (rp.returncode == 0 and found_pass and total == expected_total and passed == expected_total and not san_err)
    valid_exec = (
        not san_err
        and rp.returncode in (0, 1)
        and found_pass
        and total == expected_total
        and 0 <= passed <= expected_total
        and ((rp.returncode == 0) == (passed == expected_total))
    )
    if not valid_exec:
        passed = 0
        pmask = None
    if ok:
        diag = f"PASS {passed}/{total}"
    elif total != expected_total:
        diag = f"test count mismatch ({total} != {expected_total}): {diag}"
    sig = _make_fail_sig("asan" if san_err else ("pass" if ok else "fail"), diag)
    return VerifyResult(
        ok, min(passed, expected_total), expected_total, False, False, san_err, rp.returncode, diag, sig, dt,
        summary_found=valid_exec, passed_mask=pmask, failed_tests=ftests,
    )


def _run_python_once(
    workdir: Path,
    candidate_files: Mapping[str, str],
    driver: str,
    expected_total: int,
    timeout_sec: float,
) -> VerifyResult:
    t0 = time.monotonic()
    # Pre-check syntax of all candidate .py files so SyntaxError classifies cleanly as compile_error
    for rel, src in sorted(candidate_files.items()):
        if rel.endswith(".py"):
            try:
                compile(src, rel, "exec")
            except SyntaxError as exc:
                dt = round(time.monotonic() - t0, 6)
                diag = f"SyntaxError in {rel}:{exc.lineno}: {exc.msg}"
                return VerifyResult(False, 0, expected_total, True, False, False, 2, diag, _make_fail_sig("syntax", diag), dt)

    env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONHASHSEED": "0",
        "LC_ALL": "C",
    }
    try:
        rp = subprocess.run(
            [sys.executable, "-I", "-B", driver],
            cwd=workdir, env=env, capture_output=True, text=True, timeout=timeout_sec,
        )
    except subprocess.TimeoutExpired:
        dt = round(time.monotonic() - t0, 6)
        diag = f"timeout after {timeout_sec:.1f}s (infinite loop or suboptimal complexity)"
        return VerifyResult(False, 0, expected_total, False, True, False, -1, diag, _make_fail_sig("timeout", diag), dt)

    dt = round(time.monotonic() - t0, 6)
    passed, total, diag, found_pass, pmask, ftests = _parse_pass_and_diag(rp.stdout, rp.stderr, expected_total)
    ok = (rp.returncode == 0 and found_pass and total == expected_total and passed == expected_total)
    valid_exec = (
        rp.returncode in (0, 1)
        and found_pass
        and total == expected_total
        and 0 <= passed <= expected_total
        and ((rp.returncode == 0) == (passed == expected_total))
    )
    if not valid_exec:
        passed = 0
        pmask = None
    if ok:
        diag = f"PASS {passed}/{total}"
    elif total != expected_total:
        diag = f"test count mismatch ({total} != {expected_total}): {diag}"
    sig = _make_fail_sig("pass" if ok else "fail", diag)
    return VerifyResult(
        ok, min(passed, expected_total), expected_total, False, False, False, rp.returncode, diag, sig, dt,
        summary_found=valid_exec, passed_mask=pmask, failed_tests=ftests,
    )


def verify_candidate(
    task: CodeTask,
    candidate_files: Mapping[str, str],
    *,
    mode: str = "public",
) -> VerifyResult:
    """Verify candidate files against strictly isolated public or hidden test harness."""
    if mode not in ("public", "hidden"):
        raise ValueError(f"mode must be 'public' or 'hidden', got {mode!r}")

    SCRATCH_VER_ROOT.mkdir(parents=True, exist_ok=True)
    workdir = Path(tempfile.mkdtemp(prefix=f"{task.task_id}_{mode}_", dir=SCRATCH_VER_ROOT))
    try:
        test_files = dict(task.public_test_files if mode == "public" else task.hidden_test_files)
        expected_total = task.public_test_count if mode == "public" else task.hidden_test_count
        if mode == "public":
            drv_key = task.py_public_driver if task.language == "python" else task.c11_public_driver
            if drv_key in test_files:
                test_files[drv_key] = _instrument_public_driver(test_files[drv_key], task.language, expected_total)

        # Write candidate files FIRST, then authoritative test files so candidate cannot shadow tests
        _write_tree(workdir, candidate_files)
        _write_tree(workdir, test_files)

        if task.language == "python":
            driver = task.py_public_driver if mode == "public" else task.py_hidden_driver
            return _run_python_once(workdir, candidate_files, driver, expected_total, task.timeout_sec)

        if task.language == "c11":
            driver = task.c11_public_driver if mode == "public" else task.c11_hidden_driver
            sources = list(task.c11_sources)
            if mode == "public":
                res = _run_c11_once(
                    workdir,
                    CLANG_BIN,
                    ["-O1", "-g", "-Wall", "-Wextra", "-Werror", "-fsanitize=address,undefined", "-fno-sanitize-recover=all"],
                    sources,
                    driver,
                    "test_public_asan",
                    expected_total,
                    task.timeout_sec,
                    is_sanitizer=True,
                )
                return replace(res, gcc_o3_ok=None, clang_asan_ok=res.ok)

            # Hidden mode: BOTH gcc -O3 AND clang-21 ASan/UBSan MUST pass 100%!
            r_gcc = _run_c11_once(
                workdir,
                GCC_BIN,
                ["-O3", "-Wall", "-Wextra", "-Werror"],
                sources,
                driver,
                "test_hidden_gcc_o3",
                expected_total,
                task.timeout_sec,
                is_sanitizer=False,
            )
            r_asan = _run_c11_once(
                workdir,
                CLANG_BIN,
                ["-O1", "-g", "-Wall", "-Wextra", "-Werror", "-fsanitize=address,undefined", "-fno-sanitize-recover=all"],
                sources,
                driver,
                "test_hidden_clang_asan",
                expected_total,
                task.timeout_sec,
                is_sanitizer=True,
            )
            both_ok = bool(r_gcc.ok and r_asan.ok)
            passed = min(r_gcc.passed, r_asan.passed)
            if both_ok:
                diag = f"PASS {passed}/{expected_total} (gcc -O3 + clang-21 ASan/UBSan)"
            elif not r_asan.ok:
                diag = f"[clang-asan] {r_asan.diagnostic}"
            else:
                diag = f"[gcc-O3] {r_gcc.diagnostic}"
            return VerifyResult(
                ok=both_ok,
                passed=passed,
                total=expected_total,
                compile_error=r_gcc.compile_error or r_asan.compile_error,
                timeout=r_gcc.timeout or r_asan.timeout,
                sanitizer_error=r_asan.sanitizer_error,
                returncode=0 if both_ok else (r_asan.returncode or r_gcc.returncode),
                diagnostic=diag,
                fail_signature=_make_fail_sig("hidden_ok" if both_ok else "hidden_fail", diag),
                wall_sec=round(r_gcc.wall_sec + r_asan.wall_sec, 6),
                gcc_o3_ok=r_gcc.ok,
                clang_asan_ok=r_asan.ok,
                summary_found=(r_gcc.summary_found and r_asan.summary_found),
            )

        raise ValueError(f"Unsupported task language: {task.language!r}")
    finally:
        shutil.rmtree(workdir, ignore_errors=True)
