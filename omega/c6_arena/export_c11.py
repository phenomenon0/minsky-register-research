"""Trusted canonical C11 emitter & disjoint hidden non-binary 16-bit grader.

NEVER compiles model-authored source text: emits strictly canonical C11 from
validated comparator tuples and grades compiled executables under BOTH:
  - gcc -std=c11 -O3 -Wall -Wextra -Werror
  - clang-21 -std=c11 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined -fno-sanitize-recover=all
against frozen non-binary unsigned 16-bit edge cases + 4,096 deterministic
non-binary random vectors per task (strictly disjoint from Knuth 0-1 inputs!).
"""

from __future__ import annotations

import hashlib
import os
import struct
import subprocess
import tempfile
from dataclasses import dataclass
from typing import List, Tuple

from network_oracle import validate_network
from tasks import ArenaTask, Comparator, build_frozen_tasks

HIDDEN_BASE_SEED = 2026122600
HIDDEN_RANDOM_COUNT = 4096
PINNED_HIDDEN_SUITE_SHA256 = (
    "020d58e3a4da6cb74349213ce2e655b3a2660f2bbbf9f34dfc4f7a0115b7293b"
)
BUILD_SCRATCH_DIR = "/tmp/minsky-omega-build/c6-arena/grader"


def _splitmix64(state: int) -> Tuple[int, int]:
    state = (state + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    z = state
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return state, z ^ (z >> 31)


def _is_binary_vector(vec: Tuple[int, ...]) -> bool:
    return all(v in (0, 1) for v in vec)


def build_hidden_vectors(task: ArenaTask) -> Tuple[Tuple[int, ...], ...]:
    """Generate frozen non-binary uint16 edge cases + 4,096 random non-binary vectors."""
    n = task.width
    edges: List[Tuple[int, ...]] = [
        tuple([0x1234] * n),
        tuple([65535] * n),
        tuple(10 + i for i in range(n)),
        tuple(1000 - i * 7 for i in range(n)),
        tuple(65535 if i % 2 == 0 else 2 for i in range(n)),
        tuple(2 if i % 2 == 0 else 65535 for i in range(n)),
        tuple(32768 if i < n // 2 else 32767 for i in range(n)),
        tuple((i % 3) * 100 + 5 for i in range(n)),
        tuple((0 if i == 0 else (65535 if i == n - 1 else 42)) for i in range(n)),
        tuple((65535 if i == 0 else (0 if i == n - 1 else 42)) for i in range(n)),
        tuple(((i * 17) % 5) * 1000 + 3 for i in range(n)),
        tuple((65535 - i) if i % 3 == 0 else (i + 2) for i in range(n)),
    ]
    vecs: List[Tuple[int, ...]] = [v for v in edges if not _is_binary_vector(v)]
    st = (HIDDEN_BASE_SEED + task.index * 104729) & 0xFFFFFFFFFFFFFFFF
    added = 0
    while added < HIDDEN_RANDOM_COUNT:
        row: List[int] = []
        for _ in range(n):
            st, r = _splitmix64(st)
            # Mix full 16-bit range and duplicate-heavy small non-binary regimes
            if added % 4 == 0:
                row.append(2 + (r % 9))
            else:
                row.append(r & 0xFFFF)
        trow = tuple(row)
        if _is_binary_vector(trow):
            continue
        vecs.append(trow)
        added += 1
    return tuple(vecs)


def hidden_suite_sha256() -> str:
    """Deterministic digest of ALL 20 frozen hidden non-binary suites (committed in PREREG)."""
    h = hashlib.sha256()
    for t in build_frozen_tasks():
        vecs = build_hidden_vectors(t)
        h.update(f"{t.task_id}|{len(vecs)}|".encode("ascii"))
        for v in vecs:
            h.update(struct.pack(f"<{t.width}H", *v))
    return h.hexdigest()


def emit_canonical_c11(width: int, comps: Tuple[Comparator, ...]) -> str:
    err = validate_network(width, comps)
    if err is not None:
        raise ValueError(err)
    lines = [
        "#include <stdint.h>",
        "#define C6_NET_WIDTH " + str(width),
        "#define C6_NET_COMPS " + str(len(comps)),
        "static inline void c6_ce(uint16_t* a, uint16_t* b) {",
        "  uint16_t x = *a, y = *b;",
        "  *a = (x < y) ? x : y;",
        "  *b = (x < y) ? y : x;",
        "}",
        "void c6_net_apply(uint16_t v[C6_NET_WIDTH]) {",
    ]
    for i, j in comps:
        lines.append(f"  c6_ce(&v[{i}], &v[{j}]);")
    lines.append("}")
    return "\n".join(lines) + "\n"


def _emit_grader_driver(task: ArenaTask, c_net_src: str) -> str:
    ranks_init = ", ".join(str(r) for r in task.ranks)
    return (
        "#include <stdint.h>\n"
        "#include <stdio.h>\n"
        "#include <stdlib.h>\n"
        "#include <string.h>\n"
        + c_net_src
        + f"static const int REQ_RANKS[{len(task.ranks)}] = {{{ranks_init}}};\n"
        + "static void ref_sort_u16(uint16_t* a, int n) {\n"
        + "  for (int i = 1; i < n; i++) {\n"
        + "    uint16_t key = a[i]; int j = i - 1;\n"
        + "    while (j >= 0 && a[j] > key) { a[j + 1] = a[j]; j--; }\n"
        + "    a[j + 1] = key;\n"
        + "  }\n"
        + "}\n"
        + "int main(int argc, char** argv) {\n"
        + "  if (argc < 2) return 2;\n"
        + "  FILE* fp = fopen(argv[1], \"rb\");\n"
        + "  if (!fp) return 3;\n"
        + "  uint32_t count = 0;\n"
        + "  if (fread(&count, sizeof(uint32_t), 1, fp) != 1) { fclose(fp); return 4; }\n"
        + "  uint16_t got[C6_NET_WIDTH], ref[C6_NET_WIDTH];\n"
        + "  for (uint32_t idx = 0; idx < count; idx++) {\n"
        + "    if (fread(got, sizeof(uint16_t), C6_NET_WIDTH, fp) != C6_NET_WIDTH) { fclose(fp); return 5; }\n"
        + "    memcpy(ref, got, sizeof(ref));\n"
        + "    c6_net_apply(got);\n"
        + "    ref_sort_u16(ref, C6_NET_WIDTH);\n"
        + f"    for (int k = 0; k < {len(task.ranks)}; k++) {{\n"
        + "      int r = REQ_RANKS[k];\n"
        + "      if (got[r] != ref[r]) {\n"
        + "        fprintf(stderr, \"FAIL vec=%u rank=%d got=%u exp=%u\\n\", idx, r, got[r], ref[r]);\n"
        + "        fclose(fp); return 10;\n"
        + "      }\n"
        + "    }\n"
        + "  }\n"
        + "  fclose(fp);\n"
        + "  printf(\"PASS vectors=%u comps=%d\\n\", count, C6_NET_COMPS);\n"
        + "  return 0;\n"
        + "}\n"
    )


@dataclass(frozen=True)
class HiddenGradeResult:
    ok: bool
    gcc_o3_ok: bool
    clang_asan_ubsan_ok: bool
    n_vectors: int
    reconstructed_comps: int
    error: str = ""


def grade_candidate_hidden_c11(task: ArenaTask, comps: Tuple[Comparator, ...]) -> HiddenGradeResult:
    err = validate_network(task.width, comps)
    if err is not None:
        return HiddenGradeResult(False, False, False, 0, len(comps), err)

    os.makedirs(BUILD_SCRATCH_DIR, exist_ok=True)
    vecs = build_hidden_vectors(task)
    c_src = _emit_grader_driver(task, emit_canonical_c11(task.width, comps))

    with tempfile.TemporaryDirectory(dir=BUILD_SCRATCH_DIR) as td:
        src_p = os.path.join(td, "grade.c")
        vec_p = os.path.join(td, "vecs.bin")
        gcc_bin = os.path.join(td, "grade_gcc")
        clg_bin = os.path.join(td, "grade_clang")

        with open(src_p, "w", encoding="utf-8") as fh:
            fh.write(c_src)
        with open(vec_p, "wb") as fh:
            fh.write(struct.pack("<I", len(vecs)))
            for v in vecs:
                fh.write(struct.pack(f"<{task.width}H", *v))

        gcc_cmd = ["gcc", "-std=c11", "-O3", "-Wall", "-Wextra", "-Werror", src_p, "-o", gcc_bin]
        clg_cmd = [
            "clang-21", "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror",
            "-fsanitize=address,undefined", "-fno-sanitize-recover=all",
            src_p, "-o", clg_bin,
        ]
        r_gc = subprocess.run(gcc_cmd, capture_output=True, text=True, check=False)
        gcc_ok = False
        if r_gc.returncode == 0:
            r_gr = subprocess.run([gcc_bin, vec_p], capture_output=True, text=True, check=False)
            gcc_ok = r_gr.returncode == 0
            err_msg = r_gr.stderr.strip() if not gcc_ok else ""
        else:
            err_msg = f"gcc compile: {r_gc.stderr.strip()}"

        r_cc = subprocess.run(clg_cmd, capture_output=True, text=True, check=False)
        clg_ok = False
        if r_cc.returncode == 0:
            env = dict(os.environ)
            env["ASAN_OPTIONS"] = "detect_leaks=1"
            r_cr = subprocess.run([clg_bin, vec_p], capture_output=True, text=True, env=env, check=False)
            clg_ok = r_cr.returncode == 0
            if not clg_ok and not err_msg:
                err_msg = r_cr.stderr.strip()
        elif not err_msg:
            err_msg = f"clang-21 compile: {r_cc.stderr.strip()}"

        return HiddenGradeResult(
            ok=gcc_ok and clg_ok,
            gcc_o3_ok=gcc_ok,
            clang_asan_ubsan_ok=clg_ok,
            n_vectors=len(vecs),
            reconstructed_comps=len(comps),
            error=err_msg,
        )
