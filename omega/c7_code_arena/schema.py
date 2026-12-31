"""Canonical schema for C7-CODE (Path 1 Domain-Native Diverse Verifier Arena).

Every task provides:
- Real buggy starter file(s) staged into an LlbWorldStm POSIX workspace
- Exact reference fix (STRICTLY isolated for self-test & feasibility; NEVER exposed in prompts)
- Public test driver (visible failure diagnostics during search; feeds 232 B OECP-2 witnesses)
- Disjoint hidden test driver (offline --grade-only only; C11 runs BOTH gcc -O3 and clang-21 ASan/UBSan)
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Dict, Tuple


DOMAINS: Tuple[str, ...] = (
    "c11_mem",       # Domain 1: C11 memory safety, integer overflow, UB repair
    "c11_algo",      # Domain 2: C11 data structures & O(N) algorithmic performance
    "py_algo",       # Domain 3: Python multi-constraint algorithms & complexity
    "py_proto",      # Domain 4: Python RFC / wire-protocol incremental state machines
    "num_bit",       # Domain 5: Numerical conditioning, IEEE-754 & GF(2)/128-bit math
    "multi_file",    # Domain 6: Multi-file coupled repo debugging (LlbWorldStm atomic commits)
)


@dataclass(frozen=True)
class CodeTask:
    task_id: str                 # e.g. "c11_mem_tlv_parser"
    domain: str                  # one of DOMAINS
    language: str                # "c11" or "python"
    is_canary: bool              # True for the 6-task diverse calibration canary (1 per domain)
    title: str                   # Short engineering title
    prompt_spec: str             # Concise specification + exact contract (NO reference code, NO hidden tests)
    starter_files: Dict[str, str]    # relative filename -> buggy starter source
    reference_files: Dict[str, str]  # relative filename -> clean verified reference fix
    public_test_files: Dict[str, str]  # relative test file(s); stdout must print "PASS <k>/<n>" and exit 0 iff k==n
    hidden_test_files: Dict[str, str]  # disjoint hidden test file(s); stdout "PASS <k>/<n>", exit 0 iff k==n
    public_test_count: int       # total public unit tests (>= 4)
    hidden_test_count: int       # total disjoint hidden tests (>= 8)
    c11_sources: Tuple[str, ...] = ()  # source files compiled into C11 test harnesses (excluding test driver)
    c11_public_driver: str = "test_public.c"
    c11_hidden_driver: str = "test_hidden.c"
    py_public_driver: str = "test_public.py"
    py_hidden_driver: str = "test_hidden.py"
    timeout_sec: float = 5.0     # per-execution timeout for test binary/script
    reference_notes: str = ""    # brief audit note on root causes & edge cases

    def canonical_digest(self) -> str:
        payload = json.dumps(
            {
                "task_id": self.task_id,
                "domain": self.domain,
                "language": self.language,
                "is_canary": self.is_canary,
                "prompt_spec": self.prompt_spec,
                "starter_files": sorted(self.starter_files.items()),
                "public_test_files": sorted(self.public_test_files.items()),
                "public_test_count": self.public_test_count,
                "hidden_test_count": self.hidden_test_count,
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    def hidden_digest(self) -> str:
        payload = json.dumps(
            sorted(self.hidden_test_files.items()),
            separators=(",", ":"),
        ).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()
