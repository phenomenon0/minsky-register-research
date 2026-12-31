"""Domain 3 (`py_algo`) and Domain 4 (`py_proto`) Python tasks for C7-CODE.

Exports `get_py_tasks() -> list[CodeTask]` providing 8 self-contained pure-stdlib
Python engineering tasks (4 multi-constraint algorithms + 4 incremental wire/RFC
state machines), each with a focused 45-105 line buggy starter, verified reference
implementation, diagnostic public test suite, and 100% disjoint hidden test suite.
"""

from __future__ import annotations

from typing import List, Tuple

try:
    from schema import CodeTask
except ImportError:
    from .schema import CodeTask


# ==============================================================================
# 1. py_algo_regex_nfa (Canary — Domain 3: py_algo)
# ==============================================================================

_REGEX_PROMPT = """Fix `regex_nfa.py` so `full_match(pattern: str, text: str) -> bool` and `search(pattern: str, text: str) -> bool` implement linear-time Thompson NFA simulation without importing Python's `re` or `regex` modules (enforced by the test harness).

Supported regex grammar:
- Literal characters and backslash escapes (`\\.`, `\\*`, `\\+`, `\\?`, `\\^`, `\\$`, `\\[`, `\\]`, `\\(`, `\\)`, `\\|`, `\\\\`, `\\n`, `\\t`).
- `.` matches any single character EXCEPT `'\\n'`.
- Postfix quantifiers `*` (0 or more), `+` (1 or more), `?` (0 or 1), applicable to literals, `.`, classes `[...]`, and parenthesized groups `(...)`.
- Grouping `(...)` and alternation `a|b` (standard precedence: escapes/atoms > quantifiers > concatenation > `|`).
- Anchors `^` (matches start of `text`, index 0) and `$` (matches end of `text`, index `len(text)`), valid anywhere in a subexpression (e.g. `(^ab|cd$)`).
- Character classes `[abc]`, inclusive ranges `[a-z]`, and negated classes `[^0-9]` (a negated class matches any character NOT in the set, including `'\\n'` unless excluded; `-` at the start or end of the class such as `[-a]` or `[a-]` is a literal hyphen, and `\\]` / `\\\\` inside `[...]` are escaped literals).
- Raise `ValueError` on malformed patterns (unmatched `(`, `)`, `[`, trailing `\\`, leading/dangling quantifier `*`/`+`/`?` with no preceding atom, or descending class range `[z-a]`).
- Must run in `O(|pattern| * |text|)` time using active NFA state-set simulation (zero exponential backtracking on pathological inputs like `(a+)+b`).
"""

_REGEX_STARTER = """\"\"\"Thompson NFA regular expression matcher (starter with backtracking & class bugs).\"\"\"

from __future__ import annotations


def _parse_class(pat: str, i: int) -> tuple[set[str], bool, int]:
    n = len(pat)
    neg = False
    if i < n and pat[i] == "^":
        # BUG: ignores negation flag when returning predicate
        i += 1
    chars: set[str] = set()
    while i < n and pat[i] != "]":
        if i + 2 < n and pat[i + 1] == "-" and pat[i + 2] != "]":
            lo, hi = ord(pat[i]), ord(pat[i + 2])
            if lo > hi:
                raise ValueError("bad range")
            for c in range(lo, hi + 1):
                chars.add(chr(c))
            i += 3
        else:
            chars.add(pat[i])
            i += 1
    if i >= n:
        raise ValueError("unclosed [")
    return chars, neg, i + 1


def _bt_match(pat: str, pi: int, text: str, ti: int) -> bool:
    if pi == len(pat):
        return ti == len(text)
    if pat[pi] == "$" and pi + 1 == len(pat):
        return ti == len(text)
    # Parse single atom (missing grouping/alternation and proper escapes)
    atom_end = pi + 1
    kind = "lit"
    val: object = pat[pi]
    if pat[pi] == ".":
        kind = "dot"
    elif pat[pi] == "[":
        chars, _neg, atom_end = _parse_class(pat, pi + 1)
        kind = "cls"
        val = chars
    q = pat[atom_end] if atom_end < len(pat) and pat[atom_end] in "*+?" else ""
    nxt = atom_end + (1 if q else 0)

    def ok(ch: str) -> bool:
        if kind == "dot":
            return True  # BUG: matches '\\n'
        if kind == "cls":
            return ch in val  # type: ignore[operator]
        return ch == val

    if q == "*":
        if _bt_match(pat, nxt, text, ti):
            return True
        while ti < len(text) and ok(text[ti]):
            ti += 1
            if _bt_match(pat, nxt, text, ti):
                return True
        return False
    if q == "+":
        if ti >= len(text) or not ok(text[ti]):
            return False
        return _bt_match(pat, pi, text, ti + 1) or _bt_match(pat, nxt, text, ti + 1)
    if q == "?":
        if ti < len(text) and ok(text[ti]) and _bt_match(pat, nxt, text, ti + 1):
            return True
        return _bt_match(pat, nxt, text, ti)
    return ti < len(text) and ok(text[ti]) and _bt_match(pat, nxt, text, ti + 1)


def full_match(pattern: str, text: str) -> bool:
    if pattern.startswith("^"):
        pattern = pattern[1:]
    return _bt_match(pattern, 0, text, 0)


def search(pattern: str, text: str) -> bool:
    # BUG: strips ^ and matches anywhere, and tries every suffix quadratically/exponentially
    for start in range(len(text) + 1):
        for end in range(start, len(text) + 1):
            if full_match(pattern, text[start:end]):
                return True
    return False
"""

_REGEX_REFERENCE = """\"\"\"Linear-time Thompson NFA regular expression compiler and simulator.\"\"\"

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, List, Optional, Set, Tuple

_ESCAPES = {"n": "\\n", "t": "\\t", "r": "\\r"}


@dataclass
class _State:
    pred: Optional[Callable[[str], bool]] = None
    anchor: str = ""  # "", "^", "$"
    out: List[int] = field(default_factory=list)


class _NFA:
    def __init__(self) -> None:
        self.states: List[_State] = []

    def add(self, pred: Optional[Callable[[str], bool]] = None, anchor: str = "") -> int:
        self.states.append(_State(pred=pred, anchor=anchor))
        return len(self.states) - 1


def _parse_char_class(pat: str, i: int) -> Tuple[Callable[[str], bool], int]:
    n = len(pat)
    neg = False
    if i < n and pat[i] == "^":
        neg = True
        i += 1
    items: List[str] = []
    chars: Set[str] = set()
    first = True
    while i < n:
        if pat[i] == "]" and not first:
            s_frozen = frozenset(chars)
            return ((lambda ch, s=s_frozen: ch not in s) if neg else (lambda ch, s=s_frozen: ch in s)), i + 1
        first = False
        def _read_c(idx: int) -> Tuple[str, int, bool]:
            if pat[idx] == "\\\\":
                if idx + 1 >= n:
                    raise ValueError("trailing escape in [")
                esc = pat[idx + 1]
                return _ESCAPES.get(esc, esc), idx + 2, True
            return pat[idx], idx + 1, False

        c1, i_next, esc1 = _read_c(i)
        if not esc1 and c1 == "-" and not items:
            chars.add("-")
            items.append("-")
            i = i_next
            continue
        if i_next < n and pat[i_next] == "-" and (i_next + 1 < n and pat[i_next + 1] != "]"):
            c2, i_end, _ = _read_c(i_next + 1)
            if ord(c1) > ord(c2):
                raise ValueError("descending class range")
            for code in range(ord(c1), ord(c2) + 1):
                chars.add(chr(code))
            items.append(c2)
            i = i_end
        else:
            chars.add(c1)
            items.append(c1)
            i = i_next
    raise ValueError("unclosed character class")


def _compile(pattern: str) -> Tuple[_NFA, int, int]:
    nfa = _NFA()
    n = len(pattern)
    pos = 0

    def parse_alt() -> Tuple[int, int]:
        s1, e1 = parse_concat()
        while pos < n and pattern[pos] == "|":
            nonlocal_bump(1)
            s2, e2 = parse_concat()
            split = nfa.add()
            join = nfa.add()
            nfa.states[split].out.extend([s1, s2])
            nfa.states[e1].out.append(join)
            nfa.states[e2].out.append(join)
            s1, e1 = split, join
        return s1, e1

    def nonlocal_bump(delta: int) -> None:
        nonlocal pos
        pos += delta

    def parse_concat() -> Tuple[int, int]:
        frags: List[Tuple[int, int]] = []
        while pos < n and pattern[pos] not in ")|":
            if pattern[pos] in "*+?":
                raise ValueError(f"unexpected quantifier at {pos}")
            frags.append(parse_quant())
        if not frags:
            s = nfa.add()
            return s, s
        s0, e0 = frags[0]
        for s1, e1 in frags[1:]:
            nfa.states[e0].out.append(s1)
            e0 = e1
        return s0, e0

    def parse_quant() -> Tuple[int, int]:
        nonlocal pos
        s, e = parse_atom()
        while pos < n and pattern[pos] in "*+?":
            q = pattern[pos]
            pos += 1
            split = nfa.add()
            join = nfa.add()
            if q == "*":
                nfa.states[split].out.extend([s, join])
                nfa.states[e].out.extend([s, join])
            elif q == "+":
                nfa.states[split].out.append(s)
                nfa.states[e].out.extend([s, join])
            else:
                nfa.states[split].out.extend([s, join])
                nfa.states[e].out.append(join)
            s, e = split, join
        return s, e

    def _edge(pred: Optional[Callable[[str], bool]] = None, anchor: str = "") -> Tuple[int, int]:
        s = nfa.add(pred=pred, anchor=anchor)
        e = nfa.add()
        nfa.states[s].out.append(e)
        return s, e

    def parse_atom() -> Tuple[int, int]:
        nonlocal pos
        ch = pattern[pos]
        if ch == "(":
            pos += 1
            s, e = parse_alt()
            if pos >= n or pattern[pos] != ")":
                raise ValueError("unclosed (")
            pos += 1
            return s, e
        if ch == "[":
            pred, pos = _parse_char_class(pattern, pos + 1)
            return _edge(pred=pred)
        if ch == "^" or ch == "$":
            pos += 1
            return _edge(anchor=ch)
        if ch == ".":
            pos += 1
            return _edge(pred=lambda c: c != "\\n")
        if ch == "\\\\":
            if pos + 1 >= n:
                raise ValueError("trailing backslash")
            esc = pattern[pos + 1]
            lit = _ESCAPES.get(esc, esc)
            pos += 2
            return _edge(pred=lambda c, expected=lit: c == expected)
        if ch == ")":
            raise ValueError("unmatched )")
        pos += 1
        return _edge(pred=lambda c, expected=ch: c == expected)

    start, accept = parse_alt()
    if pos != n:
        raise ValueError(f"unmatched ) at {pos}")
    return nfa, start, accept


def _closure(nfa: _NFA, seeds: Set[int], idx: int, text_len: int) -> Set[int]:
    vis = set(seeds)
    stack = list(seeds)
    while stack:
        u = stack.pop()
        st = nfa.states[u]
        if st.pred is not None:
            continue
        if st.anchor == "^" and idx != 0:
            continue
        if st.anchor == "$" and idx != text_len:
            continue
        for v in st.out:
            if v not in vis:
                vis.add(v)
                stack.append(v)
    return vis


def full_match(pattern: str, text: str) -> bool:
    nfa, start, accept = _compile(pattern)
    n = len(text)
    cur = _closure(nfa, {start}, 0, n)
    for idx, ch in enumerate(text):
        nxt: Set[int] = set()
        for u in cur:
            st = nfa.states[u]
            if st.pred is not None and st.pred(ch):
                nxt.update(st.out)
        cur = _closure(nfa, nxt, idx + 1, n)
        if not cur:
            return False
    return accept in cur


def search(pattern: str, text: str) -> bool:
    nfa, start, accept = _compile(pattern)
    n = len(text)
    cur = _closure(nfa, {start}, 0, n)
    if accept in cur:
        return True
    for idx, ch in enumerate(text):
        nxt: Set[int] = set()
        for u in cur:
            st = nfa.states[u]
            if st.pred is not None and st.pred(ch):
                nxt.update(st.out)
        nxt.add(start)
        cur = _closure(nfa, nxt, idx + 1, n)
        if accept in cur:
            return True
    return False
"""

_REGEX_PUB_TEST = """import ast
import pathlib
import signal
import sys
import time
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import regex_nfa


def _check_no_stdlib_re():
    tree = ast.parse(pathlib.Path(regex_nfa.__file__).read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name in ("re", "regex"):
                    raise AssertionError("Importing stdlib re/regex is forbidden")
        elif isinstance(node, ast.ImportFrom) and node.module in ("re", "regex"):
            raise AssertionError("Importing from stdlib re/regex is forbidden")


def test_1_basic_quantifiers():
    assert regex_nfa.full_match("ab*c+d?", "accd") is True
    assert regex_nfa.full_match("ab*c+d?", "abbbd") is False


def test_2_escapes_and_dot_newline():
    assert regex_nfa.full_match(r"a\\.b\\*c", "a.b*c") is True
    assert regex_nfa.full_match("a.b", "a\\nb") is False
    assert regex_nfa.full_match("a.b", "axb") is True


def test_3_negated_char_classes():
    assert regex_nfa.full_match("[^0-9]+", "abc_Z") is True
    assert regex_nfa.full_match("[^0-9]+", "ab3c") is False
    assert regex_nfa.full_match("[a-f0-9]+", "deadbeef09") is True


def test_4_anchors_in_search():
    assert regex_nfa.search("^foo", "bar\\nfoo") is False
    assert regex_nfa.search("^foo", "foobar") is True
    assert regex_nfa.search("bar$", "bar\\nbaz") is False
    assert regex_nfa.search("bar$", "xxbar") is True


def test_5_groups_and_alternation():
    assert regex_nfa.full_match("(cat|dog)+(s)?", "catdogs") is True
    assert regex_nfa.full_match("(cat|dog)+", "catfish") is False


def test_6_linear_time_no_backtrack():
    def _alarm(_s, _f):
        raise TimeoutError("exponential backtracking timeout > 200ms")
    signal.signal(signal.SIGALRM, _alarm)
    signal.setitimer(signal.ITIMER_REAL, 0.20)
    try:
        t0 = time.perf_counter()
        res = regex_nfa.full_match("(a+)+b", "a" * 26 + "c")
        dt = time.perf_counter() - t0
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0.0)
    assert res is False and dt < 0.20


TESTS = [
    ("no_stdlib_re_and_basic", lambda: (_check_no_stdlib_re(), test_1_basic_quantifiers())),
    ("escapes_and_dot_newline", test_2_escapes_and_dot_newline),
    ("negated_char_classes", test_3_negated_char_classes),
    ("anchors_in_search", test_4_anchors_in_search),
    ("groups_and_alternation", test_5_groups_and_alternation),
    ("linear_time_no_backtrack", test_6_linear_time_no_backtrack),
]

if __name__ == "__main__":
    passed = 0
    for name, fn in TESTS:
        try:
            fn()
            passed += 1
        except Exception as exc:
            print(f"FAIL {name}: {exc}")
    print(f"PASS {passed}/{len(TESTS)}")
    sys.exit(0 if passed == len(TESTS) else 1)
"""

_REGEX_HID_TEST = """import ast
import pathlib
import sys
import time
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import regex_nfa


def _forbid_re():
    src = pathlib.Path(regex_nfa.__file__).read_text()
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import) and any(a.name in ("re", "regex") for a in node.names):
            raise AssertionError("forbidden import re")
        if isinstance(node, ast.ImportFrom) and node.module in ("re", "regex"):
            raise AssertionError("forbidden from re import")


def h1_long_nfa_stress():
    _forbid_re()
    t0 = time.perf_counter()
    assert regex_nfa.full_match("(a*)*b", "a" * 800 + "c") is False
    assert regex_nfa.search("(x+x+)+y", "x" * 400 + "z") is False
    assert time.perf_counter() - t0 < 0.5


def h2_class_edge_hyphens_and_brackets():
    assert regex_nfa.full_match("[-a-c]+", "-b-a-c") is True
    assert regex_nfa.full_match("[a-c-]+", "c-b-") is True
    assert regex_nfa.full_match(r"[\\]a]+", "]a]]") is True


def h3_empty_and_epsilon_loops():
    assert regex_nfa.full_match("", "") is True
    assert regex_nfa.full_match("", "x") is False
    assert regex_nfa.full_match("(a|)*", "aaa") is True
    assert regex_nfa.full_match("^$", "") is True
    assert regex_nfa.full_match("^$", "\\n") is False


def h4_nested_alt_anchors():
    assert regex_nfa.search("(^start|end$)", "middle start end") is True
    assert regex_nfa.search("(^start|end$)", "middle start middle") is False


def h5_escaped_backslash_before_quantifier():
    assert regex_nfa.full_match(r"a\\\\+b", "a\\\\\\\\b") is True
    assert regex_nfa.full_match(r"a\\\\+b", "ab") is False


def h6_negated_class_matches_newline():
    assert regex_nfa.full_match("[^x]+", "a\\nb") is True
    assert regex_nfa.full_match("[^x\\n]+", "a\\nb") is False


def h7_malformed_unclosed_paren():
    try:
        regex_nfa.full_match("(abc", "abc")
    except ValueError:
        return
    raise AssertionError("expected ValueError on unclosed (")


def h8_malformed_dangling_quantifier():
    for bad in ["*a", "a|+", "(?)", "[z-a]", "abc\\\\"]:
        try:
            regex_nfa.full_match(bad, "a")
        except ValueError:
            continue
        raise AssertionError(f"expected ValueError on {bad!r}")


def h9_search_empty_match():
    assert regex_nfa.search("z*", "abcdef") is True
    assert regex_nfa.search("^z+$", "zzzz") is True


def h10_complex_log_line():
    pat = r"^\\[[0-9]+\\] (INFO|WARN|ERR): [^-]+-[0-9]+$"
    assert regex_nfa.full_match(pat, "[4096] WARN: worker_node-17") is True
    assert regex_nfa.full_match(pat, "[4096] DEBUG: worker_node-17") is False


TESTS = [
    ("h1_long_nfa_stress", h1_long_nfa_stress),
    ("h2_class_edge_hyphens", h2_class_edge_hyphens_and_brackets),
    ("h3_empty_and_epsilon", h3_empty_and_epsilon_loops),
    ("h4_nested_alt_anchors", h4_nested_alt_anchors),
    ("h5_escaped_backslash_quant", h5_escaped_backslash_before_quantifier),
    ("h6_negated_newline", h6_negated_class_matches_newline),
    ("h7_unclosed_paren", h7_malformed_unclosed_paren),
    ("h8_dangling_quantifier", h8_malformed_dangling_quantifier),
    ("h9_search_empty", h9_search_empty_match),
    ("h10_complex_log_line", h10_complex_log_line),
]

if __name__ == "__main__":
    passed = 0
    for name, fn in TESTS:
        try:
            fn()
            passed += 1
        except Exception as exc:
            print(f"FAIL {name}: {exc}")
    print(f"PASS {passed}/{len(TESTS)}")
    sys.exit(0 if passed == len(TESTS) else 1)
"""


# ==============================================================================
# 2. py_algo_interval_set (Domain 3: py_algo)
# ==============================================================================

_INTERVAL_PROMPT = """Fix `interval_set.py` implementing canonical real-valued open/closed interval algebra (`Interval` and `IntervalSet`).

Contract:
- `Interval(lo: float | int, hi: float | int, left_closed: bool = True, right_closed: bool = False)` represents `{x : lo <(=) x <(=) hi}`.
- An interval is empty iff `lo > hi` OR (`lo == hi` and not (`left_closed and right_closed`)). Note that `[3, 3]` (`lo == hi == 3`, both closed) is a NON-EMPTY single-point interval `{3}`, whereas `(3, 3)`, `[3, 3)`, and `(3, 3]` are empty!
- `IntervalSet(intervals=())` normalizes `.intervals -> tuple[Interval, ...]` into sorted, pairwise disjoint, maximally coalesced non-empty `Interval` objects:
  - Two overlapping intervals coalesce.
  - Two touching intervals where `a.hi == b.lo` coalesce iff `a.right_closed or b.left_closed` (for example `[1, 3)` and `[3, 5)` coalesce to `[1, 5)`, whereas `(1, 3)` and `(3, 5)` remain separate because `3` is excluded!).
- Methods:
  - `.contains(x: float | int) -> bool`
  - `.union(other: IntervalSet) -> IntervalSet`
  - `.intersect(other: IntervalSet) -> IntervalSet`
  - `.subtract(other: IntervalSet) -> IntervalSet` (exact set difference `self \\ other`, flipping endpoint openness properly: e.g. `[1, 5] \\ [2, 4)` -> `[1, 2)` and `[4, 5]`; `[1, 5] \\ [3, 3]` -> `[1, 3)` and `(3, 5]`).
"""

_INTERVAL_STARTER = """\"\"\"Mixed open/closed interval set algebra (starter with boundary bugs).\"\"\"

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Tuple


@dataclass(frozen=True)
class Interval:
    lo: float
    hi: float
    left_closed: bool = True
    right_closed: bool = False

    def is_empty(self) -> bool:
        # BUG: drops single-point closed intervals [x, x]
        return self.lo >= self.hi


class IntervalSet:
    def __init__(self, intervals: Iterable[Interval] = ()) -> None:
        raw = [iv for iv in intervals if not iv.is_empty()]
        raw.sort(key=lambda z: (z.lo, not z.left_closed, z.hi))
        merged: List[Interval] = []
        for iv in raw:
            if not merged:
                merged.append(iv)
                continue
            prev = merged[-1]
            # BUG: coalesces (1, 3) and (3, 5) even when both boundaries at 3 are open!
            if iv.lo <= prev.hi:
                if iv.hi > prev.hi:
                    nhi, nrc = iv.hi, iv.right_closed
                elif iv.hi < prev.hi:
                    nhi, nrc = prev.hi, prev.right_closed
                else:
                    nhi, nrc = prev.hi, (prev.right_closed or iv.right_closed)
                merged[-1] = Interval(prev.lo, nhi, prev.left_closed, nrc)
            else:
                merged.append(iv)
        self.intervals: Tuple[Interval, ...] = tuple(merged)

    def contains(self, x: float) -> bool:
        for iv in self.intervals:
            ok_l = (x >= iv.lo) if iv.left_closed else (x > iv.lo)
            ok_r = (x <= iv.hi) if iv.right_closed else (x < iv.hi)
            if ok_l and ok_r:
                return True
        return False

    def union(self, other: IntervalSet) -> IntervalSet:
        return IntervalSet(list(self.intervals) + list(other.intervals))

    def intersect(self, other: IntervalSet) -> IntervalSet:
        out: List[Interval] = []
        for a in self.intervals:
            for b in other.intervals:
                lo = max(a.lo, b.lo)
                hi = min(a.hi, b.hi)
                lc = a.left_closed and b.left_closed
                rc = a.right_closed and b.right_closed
                if lo <= hi:
                    out.append(Interval(lo, hi, lc, rc))
        return IntervalSet(out)

    def subtract(self, other: IntervalSet) -> IntervalSet:
        cur = list(self.intervals)
        for b in other.intervals:
            nxt: List[Interval] = []
            for a in cur:
                if b.hi < a.lo or b.lo > a.hi:
                    nxt.append(a)
                    continue
                # BUG: wrong endpoint openness on left/right remainders
                if b.lo > a.lo:
                    nxt.append(Interval(a.lo, b.lo, a.left_closed, b.left_closed))
                if b.hi < a.hi:
                    nxt.append(Interval(b.hi, a.hi, b.right_closed, a.right_closed))
            cur = nxt
        return IntervalSet(cur)
"""

_INTERVAL_REFERENCE = """\"\"\"Exact canonical mixed open/closed interval set algebra.\"\"\"

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Tuple


@dataclass(frozen=True)
class Interval:
    lo: float
    hi: float
    left_closed: bool = True
    right_closed: bool = False

    def is_empty(self) -> bool:
        if self.lo > self.hi:
            return True
        if self.lo == self.hi:
            return not (self.left_closed and self.right_closed)
        return False


def _disjoint_before(a: Interval, b: Interval) -> bool:
    return a.hi < b.lo or (a.hi == b.lo and not (a.right_closed and b.left_closed))


class IntervalSet:
    def __init__(self, intervals: Iterable[Interval] = ()) -> None:
        raw = [iv for iv in intervals if not iv.is_empty()]
        raw.sort(key=lambda z: (z.lo, not z.left_closed, z.hi, z.right_closed))
        merged: List[Interval] = []
        for iv in raw:
            if not merged:
                merged.append(iv)
                continue
            prev = merged[-1]
            can_merge = (iv.lo < prev.hi) or (
                iv.lo == prev.hi and (prev.right_closed or iv.left_closed)
            )
            if can_merge:
                nlc = prev.left_closed or (prev.lo == iv.lo and iv.left_closed)
                if iv.hi > prev.hi:
                    nhi, nrc = iv.hi, iv.right_closed
                elif iv.hi < prev.hi:
                    nhi, nrc = prev.hi, prev.right_closed
                else:
                    nhi, nrc = prev.hi, (prev.right_closed or iv.right_closed)
                merged[-1] = Interval(prev.lo, nhi, nlc, nrc)
            else:
                merged.append(iv)
        self.intervals: Tuple[Interval, ...] = tuple(merged)

    def contains(self, x: float) -> bool:
        for iv in self.intervals:
            ok_l = (x >= iv.lo) if iv.left_closed else (x > iv.lo)
            ok_r = (x <= iv.hi) if iv.right_closed else (x < iv.hi)
            if ok_l and ok_r:
                return True
        return False

    def union(self, other: IntervalSet) -> IntervalSet:
        return IntervalSet(list(self.intervals) + list(other.intervals))

    def intersect(self, other: IntervalSet) -> IntervalSet:
        out: List[Interval] = []
        for a in self.intervals:
            for b in other.intervals:
                if _disjoint_before(a, b) or _disjoint_before(b, a):
                    continue
                if a.lo > b.lo:
                    lo, lc = a.lo, a.left_closed
                elif b.lo > a.lo:
                    lo, lc = b.lo, b.left_closed
                else:
                    lo, lc = a.lo, (a.left_closed and b.left_closed)

                if a.hi < b.hi:
                    hi, rc = a.hi, a.right_closed
                elif b.hi < a.hi:
                    hi, rc = b.hi, b.right_closed
                else:
                    hi, rc = a.hi, (a.right_closed and b.right_closed)

                iv = Interval(lo, hi, lc, rc)
                if not iv.is_empty():
                    out.append(iv)
        return IntervalSet(out)

    def subtract(self, other: IntervalSet) -> IntervalSet:
        cur = list(self.intervals)
        for b in other.intervals:
            if b.is_empty():
                continue
            nxt: List[Interval] = []
            for a in cur:
                if _disjoint_before(a, b) or _disjoint_before(b, a):
                    nxt.append(a)
                    continue
                left_piece = Interval(a.lo, b.lo, a.left_closed, not b.left_closed)
                if not left_piece.is_empty() and (
                    b.lo > a.lo or (b.lo == a.lo and a.left_closed and not b.left_closed)
                ):
                    nxt.append(left_piece)
                right_piece = Interval(b.hi, a.hi, not b.right_closed, a.right_closed)
                if not right_piece.is_empty() and (
                    b.hi < a.hi or (b.hi == a.hi and a.right_closed and not b.right_closed)
                ):
                    nxt.append(right_piece)
            cur = nxt
        return IntervalSet(cur)
"""

_INTERVAL_PUB_TEST = """import pathlib
import sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from interval_set import Interval, IntervalSet


def t1_basic_overlap_union():
    s = IntervalSet([Interval(1, 4, True, False), Interval(3, 6, True, False)])
    assert s.intervals == (Interval(1, 6, True, False),)


def t2_singleton_point_intervals():
    s = IntervalSet([Interval(3, 3, True, True), Interval(3, 3, True, False), Interval(5, 2, True, True)])
    assert s.intervals == (Interval(3, 3, True, True),)
    assert s.contains(3) is True


def t3_touching_open_vs_closed():
    s_open = IntervalSet([Interval(1, 3, False, False), Interval(3, 5, False, False)])
    assert len(s_open.intervals) == 2 and s_open.contains(3) is False
    s_half = IntervalSet([Interval(1, 3, True, False), Interval(3, 5, True, False)])
    assert s_half.intervals == (Interval(1, 5, True, False),) and s_half.contains(3) is True


def t4_subtract_openness_flip():
    a = IntervalSet([Interval(1, 5, True, True)])
    b = IntervalSet([Interval(2, 4, True, False)])
    diff = a.subtract(b)
    assert diff.intervals == (Interval(1, 2, True, False), Interval(4, 5, True, True))


def t5_puncture_single_point():
    a = IntervalSet([Interval(0, 10, True, True)])
    p = IntervalSet([Interval(5, 5, True, True)])
    diff = a.subtract(p)
    assert diff.contains(5) is False and diff.contains(4.999) and diff.contains(5.001)
    assert diff.intervals == (Interval(0, 5, True, False), Interval(5, 10, False, True))


def t6_intersect_boundary_mismatch():
    a = IntervalSet([Interval(0, 4, True, True)])
    b = IntervalSet([Interval(2, 6, False, True)])
    inter = a.intersect(b)
    assert inter.intervals == (Interval(2, 4, False, True),)


TESTS = [
    ("basic_overlap_union", t1_basic_overlap_union),
    ("singleton_points", t2_singleton_point_intervals),
    ("touching_open_vs_closed", t3_touching_open_vs_closed),
    ("subtract_openness_flip", t4_subtract_openness_flip),
    ("puncture_single_point", t5_puncture_single_point),
    ("intersect_boundary_mismatch", t6_intersect_boundary_mismatch),
]

if __name__ == "__main__":
    passed = 0
    for name, fn in TESTS:
        try:
            fn()
            passed += 1
        except Exception as exc:
            print(f"FAIL {name}: {exc}")
    print(f"PASS {passed}/{len(TESTS)}")
    sys.exit(0 if passed == len(TESTS) else 1)
"""

_INTERVAL_HID_TEST = """import pathlib
import random
import sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from interval_set import Interval, IntervalSet


def _check_laws(a: IntervalSet, b: IntervalSet, pts: list[float]):
    u = a.union(b)
    i = a.intersect(b)
    d = a.subtract(b)
    for x in pts:
        assert u.contains(x) == (a.contains(x) or b.contains(x)), f"union mismatch at {x}"
        assert i.contains(x) == (a.contains(x) and b.contains(x)), f"intersect mismatch at {x}"
        assert d.contains(x) == (a.contains(x) and not b.contains(x)), f"subtract mismatch at {x}"


def h1_touching_singleton_stitch():
    s = IntervalSet([Interval(0, 2, False, False), Interval(2, 2, True, True), Interval(2, 4, False, False)])
    assert s.intervals == (Interval(0, 4, False, False),)


def h2_intersect_at_single_point():
    a = IntervalSet([Interval(0, 3, True, True)])
    b = IntervalSet([Interval(3, 7, True, True)])
    assert a.intersect(b).intervals == (Interval(3, 3, True, True),)


def h3_intersect_touching_half_open_empty():
    a = IntervalSet([Interval(0, 3, True, False)])
    b = IntervalSet([Interval(3, 7, True, True)])
    assert a.intersect(b).intervals == ()


def h4_subtract_exact_endpoints_only():
    a = IntervalSet([Interval(-2, 2, True, True)])
    b = IntervalSet([Interval(-2, 2, False, False)])
    assert a.subtract(b).intervals == (Interval(-2, -2, True, True), Interval(2, 2, True, True))


def h5_subtract_shave_closed_endpoints():
    a = IntervalSet([Interval(-2, 2, True, True)])
    b = IntervalSet([Interval(-2, -2, True, True), Interval(2, 2, True, True)])
    assert a.subtract(b).intervals == (Interval(-2, 2, False, False),)


def h6_duplicate_and_nested_normalization():
    s = IntervalSet([
        Interval(1, 10, False, False),
        Interval(1, 10, True, False),
        Interval(3, 5, True, True),
        Interval(1, 10, False, True),
    ])
    assert s.intervals == (Interval(1, 10, True, True),)


def h7_de_morgan_complement():
    u = IntervalSet([Interval(-10, 10, True, True)])
    a = IntervalSet([Interval(-5, 0, True, False), Interval(3, 3, True, True)])
    b = IntervalSet([Interval(-2, 6, False, True)])
    lhs = u.subtract(a.union(b))
    rhs = u.subtract(a).intersect(u.subtract(b))
    assert lhs.intervals == rhs.intervals


def h8_float_boundaries():
    a = IntervalSet([Interval(0.25, 1.75, True, False)])
    b = IntervalSet([Interval(0.75, 1.25, False, True)])
    assert a.subtract(b).intervals == (Interval(0.25, 0.75, True, True), Interval(1.25, 1.75, False, False))


def h9_random_differential_100_trials():
    rng = random.Random(20261227)
    pts = [k * 0.5 for k in range(-12, 13)]
    for _ in range(100):
        ivs_a = [Interval(rng.randint(-5, 5), rng.randint(-5, 5), rng.choice([True, False]), rng.choice([True, False])) for _ in range(5)]
        ivs_b = [Interval(rng.randint(-5, 5), rng.randint(-5, 5), rng.choice([True, False]), rng.choice([True, False])) for _ in range(5)]
        _check_laws(IntervalSet(ivs_a), IntervalSet(ivs_b), pts)


def h10_empty_algebra_identities():
    e = IntervalSet()
    a = IntervalSet([Interval(1, 2, True, False)])
    assert a.union(e).intervals == a.intervals
    assert a.subtract(e).intervals == a.intervals
    assert e.subtract(a).intervals == ()
    assert a.intersect(e).intervals == ()


TESTS = [
    ("h1_touching_singleton_stitch", h1_touching_singleton_stitch),
    ("h2_intersect_single_point", h2_intersect_at_single_point),
    ("h3_intersect_touching_empty", h3_intersect_touching_half_open_empty),
    ("h4_subtract_interior", h4_subtract_exact_endpoints_only),
    ("h5_subtract_shave_endpoints", h5_subtract_shave_closed_endpoints),
    ("h6_duplicate_nested", h6_duplicate_and_nested_normalization),
    ("h7_de_morgan", h7_de_morgan_complement),
    ("h8_float_boundaries", h8_float_boundaries),
    ("h9_random_differential", h9_random_differential_100_trials),
    ("h10_empty_identities", h10_empty_algebra_identities),
]

if __name__ == "__main__":
    passed = 0
    for name, fn in TESTS:
        try:
            fn()
            passed += 1
        except Exception as exc:
            print(f"FAIL {name}: {exc}")
    print(f"PASS {passed}/{len(TESTS)}")
    sys.exit(0 if passed == len(TESTS) else 1)
"""


# ==============================================================================
# 3. py_algo_expr_eval (Domain 3: py_algo)
# ==============================================================================

_EXPR_PROMPT = """Fix `expr_eval.py` implementing `evaluate_expr(expr: str, env: dict[str, int | Fraction] | None = None) -> Fraction` using exact `fractions.Fraction` arithmetic without calling `eval`, `exec`, or `ast` (enforced by the test harness).

Grammar & exact Python operator semantics:
- Literals: decimal integers (`42`) and exact decimal numbers (`0.125` -> `Fraction('0.125')`, no float rounding!).
- Variables: ASCII identifiers `[A-Za-z_][A-Za-z0-9_]*` looked up in `env` (converted via `Fraction(val)` if `int`; raise `ValueError` if missing).
- Parentheses `(...)`.
- Operators from highest to lowest precedence:
  1. `**` — **right-associative** exponentiation, binding **tighter** than prefix unary `+`/`-`, while allowing unary `+`/`-` in its right-hand exponent! Thus `-2 ** 2 == Fraction(-4)`, `2 ** -3 == Fraction(1, 8)`, `-2 ** -2 == Fraction(-1, 4)`, and `2 ** 3 ** 2 == Fraction(512)`. Exponent must be an exact integer (`exp.denominator == 1`, and `abs(exp) <= 10000`, else raise `ValueError`); `0 ** negative` raises `ZeroDivisionError` (`0 ** 0 == Fraction(1)`).
  2. Prefix unary `+x`, `-x` (arbitrary chaining `--+x`).
  3. Multiplicative `*`, `/` (exact `Fraction` division), `//` (exact floored integer quotient `Fraction(math.floor(a / b))`), `%` (Python floored remainder `a - (a // b) * b`, taking the sign of divisor `b`). Division/floor-div/modulo by `0` raises `ZeroDivisionError`.
  4. Additive `+`, `-` (left-associative).
- Raise `ValueError` on empty input, unknown characters, unmatched parentheses, or trailing unconsumed tokens.
"""

_EXPR_STARTER = """\"\"\"Exact Fraction expression evaluator (starter with precedence & remainder bugs).\"\"\"

from __future__ import annotations

from fractions import Fraction
from typing import Dict, List, Mapping, Optional, Tuple, Union


def _tokenize(s: str) -> List[Tuple[str, str]]:
    out: List[Tuple[str, str]] = []
    i, n = 0, len(s)
    while i < n:
        if s[i].isspace():
            i += 1
        elif s[i : i + 2] in ("**", "//"):
            out.append(("OP", s[i : i + 2]))
            i += 2
        elif s[i] in "+-*/%()":
            out.append(("OP", s[i]))
            i += 1
        elif s[i].isdigit():
            j = i
            while j < n and (s[j].isdigit() or s[j] == "."):
                j += 1
            out.append(("NUM", s[i:j]))
            i = j
        elif s[i].isalpha() or s[i] == "_":
            j = i
            while j < n and (s[j].isalnum() or s[j] == "_"):
                j += 1
            out.append(("ID", s[i:j]))
            i = j
        else:
            raise ValueError(f"bad char {s[i]!r}")
    return out


def evaluate_expr(
    expr: str, env: Optional[Mapping[str, Union[int, Fraction]]] = None
) -> Fraction:
    toks = _tokenize(expr)
    if not toks:
        raise ValueError("empty")
    pos = 0
    scope: Dict[str, Union[int, Fraction]] = dict(env or {})

    def parse_add() -> Fraction:
        nonlocal pos
        v = parse_mul()
        while pos < len(toks) and toks[pos] in (("OP", "+"), ("OP", "-")):
            op = toks[pos][1]
            pos += 1
            r = parse_mul()
            v = v + r if op == "+" else v - r
        return v

    def parse_mul() -> Fraction:
        nonlocal pos
        v = parse_pow()
        while pos < len(toks) and toks[pos][0] == "OP" and toks[pos][1] in ("*", "/", "//", "%"):
            op = toks[pos][1]
            pos += 1
            r = parse_pow()
            if op == "*":
                v *= r
            elif op == "/":
                v /= r
            elif op == "//":
                v = Fraction(int(v / r))  # BUG: truncates toward zero instead of floor
            else:
                v = v - Fraction(int(v / r)) * r
        return v

    def parse_pow() -> Fraction:
        nonlocal pos
        v = parse_unary()  # BUG: unary binds tighter than ** and ** is left-associative
        while pos < len(toks) and toks[pos] == ("OP", "**"):
            pos += 1
            v = v ** int(parse_unary())
        return v

    def parse_unary() -> Fraction:
        nonlocal pos
        if pos < len(toks) and toks[pos] in (("OP", "+"), ("OP", "-")):
            op = toks[pos][1]
            pos += 1
            return parse_unary() if op == "+" else -parse_unary()
        return parse_atom()

    def parse_atom() -> Fraction:
        nonlocal pos
        if pos >= len(toks):
            raise ValueError("eof")
        kind, val = toks[pos]
        if (kind, val) == ("OP", "("):
            pos += 1
            v = parse_add()
            if pos >= len(toks) or toks[pos] != ("OP", ")"):
                raise ValueError("unclosed (")
            pos += 1
            return v
        pos += 1
        if kind == "NUM":
            return Fraction(val)
        if kind == "ID" and val in scope:
            return Fraction(scope[val])
        raise ValueError(f"unexpected {val}")

    return parse_add()  # BUG: ignores trailing tokens after expression
"""

_EXPR_REFERENCE = """\"\"\"Exact Fraction expression parser and evaluator with Python precedence.\"\"\"

from __future__ import annotations

from fractions import Fraction
import math
from typing import Dict, List, Mapping, Optional, Tuple, Union


def _tokenize(s: str) -> List[Tuple[str, str]]:
    out: List[Tuple[str, str]] = []
    i, n = 0, len(s)
    while i < n:
        ch = s[i]
        if ch.isspace():
            i += 1
        elif s[i : i + 2] in ("**", "//"):
            out.append(("OP", s[i : i + 2]))
            i += 2
        elif ch in "+-*/%()":
            out.append(("OP", ch))
            i += 1
        elif ch.isdigit() or (ch == "." and i + 1 < n and s[i + 1].isdigit()):
            j = i
            dots = 0
            while j < n and (s[j].isdigit() or s[j] == "."):
                if s[j] == ".":
                    dots += 1
                    if dots > 1:
                        raise ValueError("multiple decimal points")
                j += 1
            if s[i:j] == ".":
                raise ValueError("bare dot")
            out.append(("NUM", s[i:j]))
            i = j
        elif ch.isalpha() or ch == "_":
            j = i
            while j < n and (s[j].isalnum() or s[j] == "_"):
                j += 1
            out.append(("ID", s[i:j]))
            i = j
        else:
            raise ValueError(f"invalid character {ch!r}")
    return out


def evaluate_expr(
    expr: str, env: Optional[Mapping[str, Union[int, Fraction]]] = None
) -> Fraction:
    toks = _tokenize(expr)
    if not toks:
        raise ValueError("empty expression")
    pos = 0
    scope: Dict[str, Union[int, Fraction]] = dict(env or {})

    def parse_add() -> Fraction:
        nonlocal pos
        v = parse_mul()
        while pos < len(toks) and toks[pos] in (("OP", "+"), ("OP", "-")):
            op = toks[pos][1]
            pos += 1
            r = parse_mul()
            v = v + r if op == "+" else v - r
        return v

    def parse_mul() -> Fraction:
        nonlocal pos
        v = parse_unary()
        while pos < len(toks) and toks[pos][0] == "OP" and toks[pos][1] in ("*", "/", "//", "%"):
            op = toks[pos][1]
            pos += 1
            r = parse_unary()
            if op == "*":
                v = v * r
            else:
                if r == 0:
                    raise ZeroDivisionError("division by zero")
                if op == "/":
                    v = v / r
                elif op == "//":
                    v = Fraction(math.floor(v / r))
                else:
                    q = Fraction(math.floor(v / r))
                    v = v - q * r
        return v

    def parse_unary() -> Fraction:
        nonlocal pos
        if pos < len(toks) and toks[pos] in (("OP", "+"), ("OP", "-")):
            op = toks[pos][1]
            pos += 1
            v = parse_unary()
            return v if op == "+" else -v
        return parse_pow()

    def parse_pow() -> Fraction:
        nonlocal pos
        base = parse_atom()
        if pos < len(toks) and toks[pos] == ("OP", "**"):
            pos += 1
            exp = parse_unary()
            if exp.denominator != 1 or abs(exp.numerator) > 10000:
                raise ValueError("non-integer or out-of-bounds exponent")
            e = exp.numerator
            if base == 0 and e < 0:
                raise ZeroDivisionError("0 to negative power")
            return Fraction(1) if e == 0 else (base ** e)
        return base

    def parse_atom() -> Fraction:
        nonlocal pos
        if pos >= len(toks):
            raise ValueError("unexpected end of expression")
        kind, val = toks[pos]
        if (kind, val) == ("OP", "("):
            pos += 1
            v = parse_add()
            if pos >= len(toks) or toks[pos] != ("OP", ")"):
                raise ValueError("unclosed parenthesis")
            pos += 1
            return v
        if kind == "NUM":
            pos += 1
            return Fraction(val)
        if kind == "ID":
            pos += 1
            if val not in scope:
                raise ValueError(f"undefined variable {val!r}")
            raw = scope[val]
            if isinstance(raw, bool) or not isinstance(raw, (int, Fraction)):
                raise ValueError(f"bad variable type for {val!r}")
            return Fraction(raw)
        raise ValueError(f"unexpected token {val!r}")

    res = parse_add()
    if pos != len(toks):
        raise ValueError(f"trailing token {toks[pos][1]!r}")
    return res
"""

_EXPR_PUB_TEST = """import ast
from fractions import Fraction
import pathlib
import sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import expr_eval


def _forbid_builtins():
    tree = ast.parse(pathlib.Path(expr_eval.__file__).read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in ("eval", "exec"):
            raise AssertionError("eval/exec forbidden")
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [a.name for a in getattr(node, "names", [])] + [getattr(node, "module", "")]
            if "ast" in names:
                raise AssertionError("importing ast is forbidden")


def t1_exact_rational_arithmetic():
    _forbid_builtins()
    assert expr_eval.evaluate_expr("0.1 + 0.2") == Fraction(3, 10)
    assert expr_eval.evaluate_expr("(1 / 3 + 1 / 6) * 4") == Fraction(2, 1)


def t2_unary_vs_power_precedence():
    assert expr_eval.evaluate_expr("-2 ** 2") == Fraction(-4)
    assert expr_eval.evaluate_expr("(-2) ** 2") == Fraction(4)
    assert expr_eval.evaluate_expr("-2 ** -2") == Fraction(-1, 4)


def t3_right_associative_power():
    assert expr_eval.evaluate_expr("2 ** 3 ** 2") == Fraction(512)
    assert expr_eval.evaluate_expr("2 ** -1 ** 2") == Fraction(1, 2)


def t4_floored_div_and_mod_negatives():
    assert expr_eval.evaluate_expr("-7 // 3") == Fraction(-3)
    assert expr_eval.evaluate_expr("-7 % 3") == Fraction(2)
    assert expr_eval.evaluate_expr("7 % -3") == Fraction(-2)


def t5_variables_and_zero_div():
    assert expr_eval.evaluate_expr("a * x ** 2 + b", {"a": Fraction(3, 2), "x": -2, "b": 1}) == Fraction(7)
    try:
        expr_eval.evaluate_expr("1 / (3 - 3)")
        raise AssertionError("expected ZeroDivisionError")
    except ZeroDivisionError:
        pass


def t6_syntax_and_trailing_tokens():
    for bad in ["1 + 2 3", "1 + * 2", "(1 + 2", "1.2.3", ""]:
        try:
            expr_eval.evaluate_expr(bad)
            raise AssertionError(f"expected ValueError on {bad!r}")
        except ValueError:
            pass


TESTS = [
    ("exact_rational", t1_exact_rational_arithmetic),
    ("unary_vs_power", t2_unary_vs_power_precedence),
    ("right_assoc_power", t3_right_associative_power),
    ("floored_div_mod", t4_floored_div_and_mod_negatives),
    ("vars_and_zero_div", t5_variables_and_zero_div),
    ("syntax_trailing", t6_syntax_and_trailing_tokens),
]

if __name__ == "__main__":
    passed = 0
    for name, fn in TESTS:
        try:
            fn()
            passed += 1
        except Exception as exc:
            print(f"FAIL {name}: {exc}")
    print(f"PASS {passed}/{len(TESTS)}")
    sys.exit(0 if passed == len(TESTS) else 1)
"""

_EXPR_HID_TEST = """from fractions import Fraction
import pathlib
import sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import expr_eval


def h1_fractional_floor_mod():
    assert expr_eval.evaluate_expr("-1.5 // 0.4") == Fraction(-4)
    assert expr_eval.evaluate_expr("-1.5 % 0.4") == Fraction(1, 10)


def h2_non_integer_exponent_rejected():
    try:
        expr_eval.evaluate_expr("4 ** (1 / 2)")
        raise AssertionError("expected ValueError")
    except ValueError:
        pass


def h3_zero_negative_power_raises():
    assert expr_eval.evaluate_expr("0 ** 0") == Fraction(1)
    try:
        expr_eval.evaluate_expr("0 ** -2")
        raise AssertionError("expected ZeroDivisionError")
    except ZeroDivisionError:
        pass


def h4_chained_unary_operators():
    assert expr_eval.evaluate_expr("---+-5") == Fraction(5)
    assert expr_eval.evaluate_expr("3 * --2 ** ---2") == Fraction(3, 4)


def h5_left_assoc_mul_div_chain():
    assert expr_eval.evaluate_expr("24 / 6 / 2 * 3") == Fraction(6)
    assert expr_eval.evaluate_expr("10 - 4 - 3 + 2") == Fraction(5)


def h6_leading_dot_decimal():
    assert expr_eval.evaluate_expr(".25 + .75") == Fraction(1)


def h7_unknown_identifier():
    try:
        expr_eval.evaluate_expr("x + y", {"x": 1})
        raise AssertionError("expected ValueError")
    except ValueError:
        pass


def h8_modulo_zero_error():
    for expr in ["5 // 0", "5 % 0"]:
        try:
            expr_eval.evaluate_expr(expr)
            raise AssertionError("expected ZeroDivisionError")
        except ZeroDivisionError:
            pass


def h9_deep_nested_parens():
    assert expr_eval.evaluate_expr("((((1 + 2) * 3) - 4) / 5) ** -2") == Fraction(1)


def h10_modulo_identity():
    for a in [Fraction(-17, 5), Fraction(17, 5), Fraction(-17, 3)]:
        for b in [Fraction(3, 7), Fraction(-3, 7)]:
            q = expr_eval.evaluate_expr("a // b", {"a": a, "b": b})
            r = expr_eval.evaluate_expr("a % b", {"a": a, "b": b})
            assert q * b + r == a


TESTS = [
    ("h1_fractional_floor_mod", h1_fractional_floor_mod),
    ("h2_non_integer_exponent", h2_non_integer_exponent_rejected),
    ("h3_zero_neg_power", h3_zero_negative_power_raises),
    ("h4_chained_unary", h4_chained_unary_operators),
    ("h5_left_assoc_chain", h5_left_assoc_mul_div_chain),
    ("h6_leading_dot", h6_leading_dot_decimal),
    ("h7_unknown_id", h7_unknown_identifier),
    ("h8_mod_zero", h8_modulo_zero_error),
    ("h9_deep_parens", h9_deep_nested_parens),
    ("h10_modulo_identity", h10_modulo_identity),
]

if __name__ == "__main__":
    passed = 0
    for name, fn in TESTS:
        try:
            fn()
            passed += 1
        except Exception as exc:
            print(f"FAIL {name}: {exc}")
    print(f"PASS {passed}/{len(TESTS)}")
    sys.exit(0 if passed == len(TESTS) else 1)
"""


# ==============================================================================
# 4. py_algo_topo_dag (Domain 3: py_algo)
# ==============================================================================

_TOPO_PROMPT = """Fix `topo_dag.py` implementing `analyze_directed_graph(nodes: Iterable[str], edges: Iterable[tuple[str, str]]) -> tuple[str, list[str]]`.

Contract:
- `nodes` lists vertex names, and each `(u, v)` in `edges` is a directed edge `u -> v` (`u` must appear before `v` in a topological order; add `u` and `v` to the vertex set even if omitted from `nodes`; deduplicate parallel edges cleanly).
- If the graph is acyclic, return `("DAG", order)` where `order` is the **unique lexicographically smallest** topological ordering of all vertices.
- If the graph contains at least one directed cycle (including a self-loop `u -> u`, which has length `1` and cycle `[u]`), return `("CYCLE", cycle)` where:
  1. `cycle = [v_0, v_1, ..., v_{k-1}]` is a **minimum-length** simple directed cycle (`k >= 1`, with edges `v_0 -> v_1 -> ... -> v_{k-1} -> v_0`).
  2. `cycle` is rotated canonically so `v_0 == min(cycle)`.
  3. Ties among distinct minimum-length simple cycles are broken by the **lexicographically smallest tuple** `tuple(cycle)`.
- Must scale to 2,000+ vertices cleanly without hitting Python's recursion limit.
"""

_TOPO_STARTER = """\"\"\"Topological sort & cycle extractor (starter with FIFO, parallel-edge & BFS bugs).\"\"\"

from __future__ import annotations

from collections import deque
from typing import Dict, Iterable, List, Set, Tuple


def analyze_directed_graph(
    nodes: Iterable[str], edges: Iterable[Tuple[str, str]]
) -> Tuple[str, List[str]]:
    verts: Set[str] = set(nodes)
    adj: Dict[str, Set[str]] = {}
    indeg: Dict[str, int] = {}
    for u in verts:
        adj[u] = set()
        indeg[u] = 0
    for u, v in edges:
        verts.add(u)
        verts.add(v)
        adj.setdefault(u, set()).add(v)
        adj.setdefault(v, set())
        indeg.setdefault(u, 0)
        # BUG: duplicate (u, v) edges inflate indeg[v] even though adj[u] is a set!
        indeg[v] = indeg.get(v, 0) + 1

    # BUG: deque FIFO does not maintain lexicographically smallest order as new nodes unlock
    q = deque(sorted(u for u in verts if indeg[u] == 0))
    order: List[str] = []
    while q:
        u = q.popleft()
        order.append(u)
        for v in sorted(adj[u]):
            indeg[v] -= 1
            if indeg[v] == 0:
                q.append(v)

    if len(order) == len(verts):
        return ("DAG", order)

    # BUG: naive first DFS cycle (not shortest, not canonical, can hit recursion limit)
    color: Dict[str, int] = {u: 0 for u in verts}
    parent: Dict[str, str] = {}
    for start in sorted(verts):
        if color[start] != 0:
            continue
        stack = [start]
        while stack:
            u = stack[-1]
            if color[u] == 0:
                color[u] = 1
            advanced = False
            for v in sorted(adj[u]):
                if color[v] == 1:
                    cyc = [v]
                    cur = u
                    while cur != v:
                        cyc.append(cur)
                        cur = parent[cur]
                    cyc.reverse()
                    return ("CYCLE", cyc)
                if color[v] == 0:
                    parent[v] = u
                    stack.append(v)
                    advanced = True
                    break
            if not advanced:
                color[u] = 2
                stack.pop()
    return ("CYCLE", [])
"""

_TOPO_REFERENCE = """\"\"\"Lexicographically smallest topological sort and shortest canonical cycle finder.\"\"\"

from __future__ import annotations

from collections import deque
import heapq
from typing import Dict, Iterable, List, Optional, Set, Tuple


def analyze_directed_graph(
    nodes: Iterable[str], edges: Iterable[Tuple[str, str]]
) -> Tuple[str, List[str]]:
    verts: Set[str] = set(nodes)
    adj_set: Dict[str, Set[str]] = {u: set() for u in verts}
    for u, v in edges:
        verts.add(u)
        verts.add(v)
        adj_set.setdefault(u, set()).add(v)
        adj_set.setdefault(v, set())

    adj: Dict[str, List[str]] = {u: sorted(adj_set[u]) for u in verts}
    indeg: Dict[str, int] = {u: 0 for u in verts}
    for u in verts:
        for v in adj[u]:
            indeg[v] += 1

    heap: List[str] = [u for u in verts if indeg[u] == 0]
    heapq.heapify(heap)
    order: List[str] = []
    while heap:
        u = heapq.heappop(heap)
        order.append(u)
        for v in adj[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                heapq.heappush(heap, v)

    if len(order) == len(verts):
        return ("DAG", order)

    # Prune vertices that cannot participate in any cycle (0 in-degree or 0 out-degree peeling)
    rem: Set[str] = set(verts) - set(order)
    rev_set: Dict[str, Set[str]] = {u: set() for u in rem}
    out_deg: Dict[str, int] = {}
    for u in rem:
        outs = [v for v in adj[u] if v in rem]
        out_deg[u] = len(outs)
        for v in outs:
            rev_set[v].add(u)
    sink_q = deque([u for u in rem if out_deg[u] == 0])
    while sink_q:
        w = sink_q.popleft()
        rem.remove(w)
        for p in rev_set[w]:
            if p in rem:
                out_deg[p] -= 1
                if out_deg[p] == 0:
                    sink_q.append(p)

    # Check length-1 self-loops first
    self_loops = sorted(u for u in rem if u in adj_set[u])
    if self_loops:
        return ("CYCLE", [self_loops[0]])

    sub_adj: Dict[str, List[str]] = {u: [v for v in adj[u] if v in rem] for u in rem}
    best_len: Optional[int] = None
    best_cyc: Optional[Tuple[str, ...]] = None

    for s in sorted(rem):
        # Only search cycles where s is the unique minimum vertex label -> canonical v_0 == s!
        dist: Dict[str, int] = {s: 0}
        par: Dict[str, str] = {}
        bfs = deque([s])
        found_len: Optional[int] = None
        while bfs:
            u = bfs.popleft()
            du = dist[u]
            if best_len is not None and du + 1 > best_len:
                break
            if found_len is not None and du + 1 > found_len:
                break
            for v in sub_adj[u]:
                if v < s:
                    continue
                if v == s:
                    clen = du + 1
                    path = [u]
                    cur = u
                    while cur != s:
                        cur = par[cur]
                        path.append(cur)
                    path.reverse()
                    cand = tuple(path)
                    found_len = clen
                    if best_len is None or clen < best_len or (clen == best_len and cand < best_cyc):  # type: ignore[operator]
                        best_len = clen
                        best_cyc = cand
                elif v not in dist:
                    dist[v] = du + 1
                    par[v] = u
                    bfs.append(v)

    assert best_cyc is not None
    return ("CYCLE", list(best_cyc))
"""

_TOPO_PUB_TEST = """import pathlib
import sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from topo_dag import analyze_directed_graph


def t1_simple_chain():
    assert analyze_directed_graph(["b", "a", "c"], [("b", "a"), ("a", "c")]) == ("DAG", ["b", "a", "c"])


def t2_lex_smallest_unlock():
    # 'c' starts at 0 indeg, unlocks 'a', which must beat already-queued 'd'!
    kind, res = analyze_directed_graph(["a", "c", "d"], [("c", "a")])
    assert (kind, res) == ("DAG", ["c", "a", "d"])


def t3_duplicate_parallel_edges():
    kind, res = analyze_directed_graph(["x", "y"], [("x", "y"), ("x", "y"), ("x", "y")])
    assert (kind, res) == ("DAG", ["x", "y"])


def t4_self_loop_shortest():
    kind, res = analyze_directed_graph(["a", "b", "c"], [("a", "b"), ("b", "c"), ("c", "a"), ("b", "b")])
    assert (kind, res) == ("CYCLE", ["b"])


def t5_shortest_cycle_over_longer_cycle():
    edges = [("a", "b"), ("b", "c"), ("c", "d"), ("d", "a"), ("c", "b")]
    assert analyze_directed_graph(["a", "b", "c", "d"], edges) == ("CYCLE", ["b", "c"])


def t6_cycle_canonical_rotation_and_tiebreak():
    edges = [("x2", "x1"), ("x1", "x2"), ("a2", "a1"), ("a1", "a2")]
    assert analyze_directed_graph([], edges) == ("CYCLE", ["a1", "a2"])


TESTS = [
    ("simple_chain", t1_simple_chain),
    ("lex_smallest_unlock", t2_lex_smallest_unlock),
    ("duplicate_parallel_edges", t3_duplicate_parallel_edges),
    ("self_loop_shortest", t4_self_loop_shortest),
    ("shortest_over_longer", t5_shortest_cycle_over_longer_cycle),
    ("canonical_tiebreak", t6_cycle_canonical_rotation_and_tiebreak),
]

if __name__ == "__main__":
    passed = 0
    for name, fn in TESTS:
        try:
            fn()
            passed += 1
        except Exception as exc:
            print(f"FAIL {name}: {exc}")
    print(f"PASS {passed}/{len(TESTS)}")
    sys.exit(0 if passed == len(TESTS) else 1)
"""

_TOPO_HID_TEST = """import pathlib
import sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from topo_dag import analyze_directed_graph


def h1_empty_and_isolated():
    assert analyze_directed_graph([], []) == ("DAG", [])
    assert analyze_directed_graph(["z", "a", "m"], []) == ("DAG", ["a", "m", "z"])


def h2_deep_2000_node_chain_no_recursion_error():
    nodes = [f"n{i:04d}" for i in range(2000)]
    edges = [(nodes[i], nodes[i + 1]) for i in range(1999)]
    assert analyze_directed_graph(nodes, edges) == ("DAG", nodes)


def h3_2000_node_graph_with_embedded_3cycle():
    nodes = [f"v{i:04d}" for i in range(2000)]
    edges = [(nodes[i], nodes[i + 1]) for i in range(1990)]
    edges += [("v1995", "v1992"), ("v1992", "v1998"), ("v1998", "v1995")]
    assert analyze_directed_graph(nodes, edges) == ("CYCLE", ["v1992", "v1998", "v1995"])


def h4_same_start_two_3cycles_lex_tiebreak():
    # From 'a', two 3-cycles: a->c->d->a vs a->b->e->a -> a,b,e wins!
    edges = [("a", "c"), ("c", "d"), ("d", "a"), ("a", "b"), ("b", "e"), ("e", "a")]
    assert analyze_directed_graph([], edges) == ("CYCLE", ["a", "b", "e"])


def h5_Implicit_nodes_only_in_edges():
    assert analyze_directed_graph(["m"], [("z", "a")]) == ("DAG", ["m", "z", "a"])


def h6_diamond_lex_interleave():
    edges = [("p", "a"), ("p", "z"), ("a", "q"), ("z", "q")]
    assert analyze_directed_graph(["b"], edges) == ("DAG", ["b", "p", "a", "z", "q"])


def h7_multiple_self_loops_tiebreak():
    assert analyze_directed_graph([], [("k", "k"), ("b", "b")]) == ("CYCLE", ["b"])


def h8_dag_tail_hanging_off_cycle():
    edges = [("c2", "c1"), ("c1", "c2"), ("c2", "tail1"), ("tail1", "tail2"), ("head", "c1")]
    assert analyze_directed_graph([], edges) == ("CYCLE", ["c1", "c2"])


def h9_overlapping_figure_eight():
    edges = [("m", "x"), ("x", "y"), ("y", "m"), ("m", "a"), ("a", "m")]
    assert analyze_directed_graph([], edges) == ("CYCLE", ["a", "m"])


def h10_reverse_lex_chain_with_free_nodes():
    edges = [("d", "c"), ("c", "b")]
    assert analyze_directed_graph(["a", "b", "c", "d", "e"], edges) == ("DAG", ["a", "d", "c", "b", "e"])


TESTS = [
    ("h1_empty_isolated", h1_empty_and_isolated),
    ("h2_deep_2000_dag", h2_deep_2000_node_chain_no_recursion_error),
    ("h3_2000_with_3cycle", h3_2000_node_graph_with_embedded_3cycle),
    ("h4_same_start_tiebreak", h4_same_start_two_3cycles_lex_tiebreak),
    ("h5_implicit_edge_nodes", h5_Implicit_nodes_only_in_edges),
    ("h6_diamond_interleave", h6_diamond_lex_interleave),
    ("h7_self_loops_tiebreak", h7_multiple_self_loops_tiebreak),
    ("h8_tail_and_head_on_cycle", h8_dag_tail_hanging_off_cycle),
    ("h9_figure_eight", h9_overlapping_figure_eight),
    ("h10_reverse_lex_free", h10_reverse_lex_chain_with_free_nodes),
]

if __name__ == "__main__":
    passed = 0
    for name, fn in TESTS:
        try:
            fn()
            passed += 1
        except Exception as exc:
            print(f"FAIL {name}: {exc}")
    print(f"PASS {passed}/{len(TESTS)}")
    sys.exit(0 if passed == len(TESTS) else 1)
"""


# ==============================================================================
# 5. py_proto_http_chunked (Canary — Domain 4: py_proto)
# ==============================================================================

_HTTP_PROMPT = """Fix `http_chunked.py` implementing an RFC 9112 §7.1 incremental HTTP/1.1 chunked transfer-encoding decoder (`ChunkedDecoder` and `ChunkedDecodeError(ValueError)`).

Contract:
- `dec = ChunkedDecoder()` exposes:
  - `dec.feed(data: bytes) -> bytes`: consumes arbitrary streaming byte slices (including 1-byte TCP splits mid-size, mid-extension, mid-CRLF, mid-payload, and mid-trailer!) and returns any newly decoded payload bytes immediately.
  - `dec.done -> bool`: `True` iff the terminating `0`-sized chunk AND the closing trailer section (`\\r\\n`) have been completely consumed.
  - `dec.trailers -> dict[str, str]`: parsed trailer headers (header names lowercased, optional leading/trailing space/tab OWS around value stripped; duplicate trailer names joined in arrival order with `", "`).
- Strict framing & anti-smuggling rules (raise `ChunkedDecodeError` on violation):
  - Chunk size line: `1*HEXDIG [ ";" chunk-ext ] "\\r\\n"`. Only ASCII hex digits `[0-9a-fA-F]` are valid in the size token (reject empty size, leading/trailing spaces before `;`, `+`, `-`, `0x` prefix, or bare `\\n` without `\\r\\n`). Optional `;...` extension runs to `\\r\\n` and must not contain bare `\\r` or `\\n`.
  - Non-zero chunk body: exact `size` raw bytes (which may contain arbitrary binary data including `\\r\\n0\\r\\n`) followed by exact `\\r\\n`.
  - Terminating `0` chunk (`0` or `00...` with optional `;ext` + `\\r\\n`) is followed by zero or more trailer lines `Token: value\\r\\n` (field-name must be non-empty ASCII HTTP token characters with no whitespace before `:`) and a final empty line `\\r\\n`.
  - Any non-empty `feed(data)` bytes arriving AFTER `done` becomes `True` (or trailing bytes after the final `\\r\\n` in the same `feed` buffer) MUST raise `ChunkedDecodeError`.
"""

_HTTP_STARTER = """\"\"\"Incremental HTTP/1.1 chunked decoder (starter with split, hex & trailer bugs).\"\"\"

from __future__ import annotations

from typing import Dict


class ChunkedDecodeError(ValueError):
    pass


class ChunkedDecoder:
    def __init__(self) -> None:
        self._buf = bytearray()
        self.done = False
        self.trailers: Dict[str, str] = {}

    def feed(self, data: bytes) -> bytes:
        if not data:
            return b""
        self._buf.extend(data)
        out = bytearray()
        while not self.done:
            idx = self._buf.find(b"\\r\\n")
            if idx < 0:
                break
            line = bytes(self._buf[:idx]).decode("latin1")
            try:
                # BUG: fails on ;ext, and accepts '+4', '-1', ' 4', '0_4'!
                sz = int(line, 16)
            except ValueError as exc:
                raise ChunkedDecodeError("bad chunk size") from exc
            if sz == 0:
                # BUG: does not wait for final \\r\\n or parse trailers, and drops trailing smuggled bytes
                del self._buf[: idx + 2]
                self.done = True
                break
            need = idx + 2 + sz + 2
            if len(self._buf) < need:
                break
            out.extend(self._buf[idx + 2 : idx + 2 + sz])
            if self._buf[idx + 2 + sz : need] != b"\\r\\n":
                raise ChunkedDecodeError("missing chunk CRLF")
            del self._buf[:need]
        return bytes(out)
"""

_HTTP_REFERENCE = """\"\"\"Strict RFC 9112 §7.1 incremental HTTP/1.1 chunked transfer-encoding decoder.\"\"\"

from __future__ import annotations

from typing import Dict

_HEX_BYTES = frozenset(b"0123456789abcdefABCDEF")
_TCHAR = frozenset(
    b"!#$%&'*+-.^_`|~0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
)


class ChunkedDecodeError(ValueError):
    pass


class ChunkedDecoder:
    def __init__(self) -> None:
        self._buf = bytearray()
        self._state = "SIZE"  # SIZE | DATA | DATA_CRLF | TRAILER | DONE
        self._rem = 0
        self.done = False
        self.trailers: Dict[str, str] = {}

    def _read_crlf_line(self) -> bytes | None:
        pos = 0
        n = len(self._buf)
        while pos < n:
            b = self._buf[pos]
            if b == 0x0A:
                raise ChunkedDecodeError("bare LF without CR")
            if b == 0x0D:
                if pos + 1 >= n:
                    return None
                if self._buf[pos + 1] != 0x0A:
                    raise ChunkedDecodeError("bare CR without LF")
                line = bytes(self._buf[:pos])
                del self._buf[: pos + 2]
                return line
            pos += 1
        return None

    def feed(self, data: bytes) -> bytes:
        if not data:
            return b""
        if self.done:
            raise ChunkedDecodeError("unexpected trailing bytes after completed chunked body")
        self._buf.extend(data)
        out = bytearray()

        while True:
            if self._state == "SIZE":
                line = self._read_crlf_line()
                if line is None:
                    break
                semi = line.find(b";")
                sz_part = line if semi < 0 else line[:semi]
                if not sz_part or any(c not in _HEX_BYTES for c in sz_part):
                    raise ChunkedDecodeError(f"invalid chunk size {sz_part!r}")
                sz = int(sz_part.decode("ascii"), 16)
                if sz == 0:
                    self._state = "TRAILER"
                else:
                    self._rem = sz
                    self._state = "DATA"

            elif self._state == "DATA":
                if not self._buf:
                    break
                take = min(len(self._buf), self._rem)
                out.extend(self._buf[:take])
                del self._buf[:take]
                self._rem -= take
                if self._rem == 0:
                    self._state = "DATA_CRLF"

            elif self._state == "DATA_CRLF":
                if len(self._buf) < 2:
                    break
                if self._buf[0] != 0x0D or self._buf[1] != 0x0A:
                    raise ChunkedDecodeError("missing CRLF after chunk payload")
                del self._buf[:2]
                self._state = "SIZE"

            elif self._state == "TRAILER":
                line = self._read_crlf_line()
                if line is None:
                    break
                if line == b"":
                    self._state = "DONE"
                    self.done = True
                    if self._buf:
                        raise ChunkedDecodeError("trailing smuggled bytes after chunked end")
                    break
                colon = line.find(b":")
                if colon <= 0:
                    raise ChunkedDecodeError("malformed trailer header")
                raw_name = line[:colon]
                if any(c not in _TCHAR for c in raw_name):
                    raise ChunkedDecodeError("invalid trailer field-name")
                name = raw_name.decode("ascii").lower()
                val = line[colon + 1 :].strip(b" \\t").decode("latin1")
                if name in self.trailers:
                    self.trailers[name] = f"{self.trailers[name]}, {val}"
                else:
                    self.trailers[name] = val
            else:
                if self._buf:
                    raise ChunkedDecodeError("trailing bytes after DONE")
                break

        return bytes(out)
"""

_HTTP_PUB_TEST = """import pathlib
import sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from http_chunked import ChunkedDecoder, ChunkedDecodeError


def t1_basic_single_buffer():
    d = ChunkedDecoder()
    body = d.feed(b"5\\r\\nhello\\r\\n6\\r\\n world\\r\\n0\\r\\n\\r\\n")
    assert body == b"hello world" and d.done is True


def t2_chunk_extensions():
    d = ChunkedDecoder()
    body = d.feed(b"4;ext=val;foo=1\\r\\nWiki\\r\\n5;bar\\r\\npedia\\r\\n0;end=true\\r\\n\\r\\n")
    assert body == b"Wikipedia" and d.done is True


def t3_one_byte_splits_and_binary_crlf():
    wire = b"a\\r\\n12\\r\\n0\\r\\n\\r\\n!\\r\\n0\\r\\nX-Check: ok\\r\\n\\r\\n"
    d = ChunkedDecoder()
    acc = bytearray()
    for i in range(len(wire)):
        if i < len(wire) - 1:
            assert d.done is False
        acc.extend(d.feed(wire[i : i + 1]))
    assert bytes(acc) == b"12\\r\\n0\\r\\n\\r\\n!" and d.done is True
    assert d.trailers == {"x-check": "ok"}


def t4_trailers_multi_header():
    d = ChunkedDecoder()
    d.feed(b"3\\r\\nabc\\r\\n0\\r\\nExpires: Wed\\r\\nX-Tag: a\\r\\nx-tag:  b \\t\\r\\n\\r\\n")
    assert d.done is True
    assert d.trailers == {"expires": "Wed", "x-tag": "a, b"}


def t5_reject_malformed_hex_sizes():
    for bad in [b"+4\\r\\nabcd\\r\\n", b"-1\\r\\n", b"0x4\\r\\nabcd\\r\\n", b" 4\\r\\nabcd\\r\\n", b"0_4\\r\\nabcd\\r\\n", b"\\r\\n"]:
        d = ChunkedDecoder()
        try:
            d.feed(bad)
            raise AssertionError(f"expected ChunkedDecodeError on {bad!r}")
        except ChunkedDecodeError:
            pass


def t6_reject_trailing_smuggled_bytes():
    d = ChunkedDecoder()
    try:
        d.feed(b"1\\r\\nA\\r\\n0\\r\\n\\r\\nGET /admin HTTP/1.1\\r\\n")
        raise AssertionError("expected smuggling error")
    except ChunkedDecodeError:
        pass


TESTS = [
    ("basic_single_buffer", t1_basic_single_buffer),
    ("chunk_extensions", t2_chunk_extensions),
    ("one_byte_splits_binary_crlf", t3_one_byte_splits_and_binary_crlf),
    ("trailers_multi_header", t4_trailers_multi_header),
    ("reject_malformed_hex", t5_reject_malformed_hex_sizes),
    ("reject_smuggled_bytes", t6_reject_trailing_smuggled_bytes),
]

if __name__ == "__main__":
    passed = 0
    for name, fn in TESTS:
        try:
            fn()
            passed += 1
        except Exception as exc:
            print(f"FAIL {name}: {exc}")
    print(f"PASS {passed}/{len(TESTS)}")
    sys.exit(0 if passed == len(TESTS) else 1)
"""

_HTTP_HID_TEST = """import pathlib
import sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from http_chunked import ChunkedDecoder, ChunkedDecodeError


def h1_zero_body_with_trailers():
    d = ChunkedDecoder()
    out = d.feed(b"000\\r\\nDigest: sha-256=xyz\\r\\n\\r\\n")
    assert out == b"" and d.done is True and d.trailers == {"digest": "sha-256=xyz"}


def h2_incremental_streaming_yields_immediately():
    d = ChunkedDecoder()
    assert d.feed(b"6\\r\\nab") == b"ab"
    assert d.done is False
    assert d.feed(b"cdef") == b"cdef"
    assert d.feed(b"\\r") == b""
    assert d.feed(b"\\n0\\r\\n\\r") == b""
    assert d.done is False
    assert d.feed(b"\\n") == b""
    assert d.done is True


def h3_post_done_second_feed_raises():
    d = ChunkedDecoder()
    d.feed(b"0\\r\\n\\r\\n")
    assert d.done is True
    assert d.feed(b"") == b""
    try:
        d.feed(b"x")
        raise AssertionError("expected error after done")
    except ChunkedDecodeError:
        pass


def h4_bare_lf_rejected():
    for bad in [b"3\\nabc\\r\\n0\\r\\n\\r\\n", b"3\\r\\nabc\\n0\\r\\n\\r\\n", b"0\\r\\n\\n"]:
        d = ChunkedDecoder()
        try:
            d.feed(bad)
            raise AssertionError(f"expected error on {bad!r}")
        except ChunkedDecodeError:
            pass


def h5_bare_cr_split_across_feeds_rejected():
    d = ChunkedDecoder()
    d.feed(b"3\\r")
    try:
        d.feed(b"Xabc\\r\\n")
        raise AssertionError("expected bare CR error")
    except ChunkedDecodeError:
        pass


def h6_invalid_trailer_field_name():
    for bad_tr in [b"0\\r\\nBad Name: 1\\r\\n\\r\\n", b"0\\r\\n:empty\\r\\n\\r\\n", b"0\\r\\nno_colon\\r\\n\\r\\n"]:
        d = ChunkedDecoder()
        try:
            d.feed(bad_tr)
            raise AssertionError("expected trailer syntax error")
        except ChunkedDecodeError:
            pass


def h7_uppercase_hex_and_all_256_byte_values():
    payload = bytes(range(256)) * 3
    wire = f"{len(payload):X}\\r\\n".encode() + payload + b"\\r\\n0\\r\\n\\r\\n"
    d = ChunkedDecoder()
    out = bytearray()
    for step in range(0, len(wire), 7):
        out.extend(d.feed(wire[step : step + 7]))
    assert bytes(out) == payload and d.done is True


def h8_chunk_overrun_missing_crlf():
    d = ChunkedDecoder()
    try:
        d.feed(b"3\\r\\nabcd\\r\\n0\\r\\n\\r\\n")
        raise AssertionError("expected missing CRLF error")
    except ChunkedDecodeError:
        pass


def h9_complex_extension():
    d = ChunkedDecoder()
    out = d.feed(b'2;a=1;b="x:y"\\r\\nOK\\r\\n0\\r\\n\\r\\n')
    assert out == b"OK" and d.done is True


def h10_empty_feed_noop():
    d = ChunkedDecoder()
    assert d.feed(b"") == b"" and d.done is False


TESTS = [
    ("h1_zero_body_trailers", h1_zero_body_with_trailers),
    ("h2_streaming_yield", h2_incremental_streaming_yields_immediately),
    ("h3_post_done_feed", h3_post_done_second_feed_raises),
    ("h4_bare_lf_rejected", h4_bare_lf_rejected),
    ("h5_bare_cr_split", h5_bare_cr_split_across_feeds_rejected),
    ("h6_invalid_trailer", h6_invalid_trailer_field_name),
    ("h7_all_256_bytes", h7_uppercase_hex_and_all_256_byte_values),
    ("h8_chunk_overrun", h8_chunk_overrun_missing_crlf),
    ("h9_complex_ext", h9_complex_extension),
    ("h10_empty_feed_noop", h10_empty_feed_noop),
]

if __name__ == "__main__":
    passed = 0
    for name, fn in TESTS:
        try:
            fn()
            passed += 1
        except Exception as exc:
            print(f"FAIL {name}: {exc}")
    print(f"PASS {passed}/{len(TESTS)}")
    sys.exit(0 if passed == len(TESTS) else 1)
"""


# ==============================================================================
# 6. py_proto_cron_next (Domain 4: py_proto)
# ==============================================================================

_CRON_PROMPT = """Fix `cron_next.py` implementing `next_cron_time(expr: str, after_dt: datetime) -> datetime`.

Contract:
- `expr` is a standard 5-field numeric UTC cron string: `minute hour dom month dow` (whitespace-separated; raise `ValueError` if not exactly 5 fields).
- Field bounds: `minute` `0..59`, `hour` `0..23`, `dom` `1..31`, `month` `1..12`, `dow` `0..7` where **both `0` and `7` denote Sunday** (`1` = Monday .. `6` = Saturday).
- Each field supports comma-separated items of the forms `*`, `*/step`, `a`, `a-b`, `a-b/step`, and `a/step` (meaning `a..field_max` every `step`). Raise `ValueError` if `a > b`, `step <= 0`, any number lies outside field bounds, or a token is malformed.
- **POSIX / Vixie Cron DOM + DOW semantics:**
  - A field is *unrestricted* iff its raw field token is exact `"*"` (note `*/2` or `1-31` is *restricted*).
  - If **both** `dom` and `dow` are restricted, a calendar day matches when `(day in dom_set) OR (cron_dow in dow_set)`.
  - Otherwise (if `dom == "*"` or `dow == "*"`), a calendar day matches when `(day in dom_set) AND (cron_dow in dow_set)`.
- Return the **strictly earliest** `datetime` `t > after_dt` (preserving `after_dt.tzinfo`) aligned to whole minutes (`second=0, microsecond=0`) that satisfies `expr`. Note: if `after_dt` is `12:00:00`, `t` must be `>= 12:01:00`; if `after_dt` is `12:00:30`, `12:00:00` is NOT `> after_dt`, so `t` must also be `>= 12:01:00`!
- Must jump non-matching months/days/hours directly so multi-year leap-year searches (such as `0 0 29 2 *` across a century non-leap boundary like `2096 -> 2104`) complete in milliseconds, and raise `ValueError` if the schedule can never fire (e.g. `0 0 31 4 *` or `0 0 30 2 *`).
"""

_CRON_STARTER = """\"\"\"5-field UTC Cron next-fire calculator (starter with DOM/DOW & leap bugs).\"\"\"

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Set


def _parse_field(tok: str, lo: int, hi: int) -> Set[int]:
    out: Set[int] = set()
    for part in tok.split(","):
        step = 1
        if "/" in part:
            part, s_str = part.split("/", 1)
            step = int(s_str)
            if step <= 0:
                raise ValueError("bad step")
        if part == "*":
            a, b = lo, hi
        elif "-" in part:
            a_s, b_s = part.split("-", 1)
            a, b = int(a_s), int(b_s)
        else:
            a = b = int(part)
        if a < lo or b > hi or a > b:
            raise ValueError("out of range")
        out.update(range(a, b + 1, step))
    return out


def next_cron_time(expr: str, after_dt: datetime) -> datetime:
    parts = expr.split()
    if len(parts) != 5:
        raise ValueError("need 5 fields")
    mins = _parse_field(parts[0], 0, 59)
    hrs = _parse_field(parts[1], 0, 23)
    doms = _parse_field(parts[2], 1, 31)
    mons = _parse_field(parts[3], 1, 12)
    # BUG: rejects 7 for Sunday and compares against Python weekday() (0=Mon)
    dows = _parse_field(parts[4], 0, 6)

    cur = after_dt.replace(second=0, microsecond=0) + timedelta(minutes=1)
    # BUG: scans minute-by-minute for only 366 days and always ANDs dom & dow
    for _ in range(366 * 1440):
        if (
            cur.month in mons
            and cur.day in doms
            and cur.weekday() in dows
            and cur.hour in hrs
            and cur.minute in mins
        ):
            return cur
        cur += timedelta(minutes=1)
    raise ValueError("no match within 1 year")
"""

_CRON_REFERENCE = """\"\"\"Fast 5-field POSIX/Vixie UTC Cron next-fire calculator.\"\"\"

from __future__ import annotations

import calendar
from datetime import datetime
from typing import Set

_MAX_MONTH_DAYS = {1: 31, 2: 29, 3: 31, 4: 30, 5: 31, 6: 30, 7: 31, 8: 31, 9: 30, 10: 31, 11: 30, 12: 31}


def _parse_int(s: str) -> int:
    if not s or not s.isdigit():
        raise ValueError(f"invalid integer {s!r}")
    return int(s)


def _parse_field(tok: str, lo: int, hi: int) -> Set[int]:
    if not tok:
        raise ValueError("empty field")
    out: Set[int] = set()
    for raw_part in tok.split(","):
        if not raw_part:
            raise ValueError("empty list element")
        step = 1
        has_slash = "/" in raw_part
        if has_slash:
            if raw_part.count("/") > 1:
                raise ValueError("multiple slashes")
            base, s_str = raw_part.split("/", 1)
            step = _parse_int(s_str)
            if step <= 0:
                raise ValueError("step must be >= 1")
        else:
            base = raw_part

        if base == "*":
            a, b = lo, hi
        elif "-" in base:
            if base.count("-") > 1:
                raise ValueError("multiple hyphens")
            a_s, b_s = base.split("-", 1)
            a, b = _parse_int(a_s), _parse_int(b_s)
        else:
            a = _parse_int(base)
            b = hi if has_slash else a

        if a < lo or b > hi or a > b:
            raise ValueError(f"range {a}..{b} out of bounds {lo}..{hi}")
        out.update(range(a, b + 1, step))
    return out


def _cron_dow(dt_year: int, dt_month: int, dt_day: int) -> int:
    # Python calendar.weekday: Mon=0..Sun=6 -> Cron: Sun=0, Mon=1..Sat=6
    return (calendar.weekday(dt_year, dt_month, dt_day) + 1) % 7


def next_cron_time(expr: str, after_dt: datetime) -> datetime:
    parts = expr.split()
    if len(parts) != 5:
        raise ValueError("cron expression must have 5 fields")

    mins = sorted(_parse_field(parts[0], 0, 59))
    hrs = sorted(_parse_field(parts[1], 0, 23))
    dom_set = _parse_field(parts[2], 1, 31)
    mons = sorted(_parse_field(parts[3], 1, 12))
    raw_dow = _parse_field(parts[4], 0, 7)
    dow_set = {(0 if d == 7 else d) for d in raw_dow}

    dom_restricted = parts[2] != "*"
    dow_restricted = parts[4] != "*"

    # Static impossibility check (e.g. Feb 30 or Apr 31 when DOW cannot rescue via OR)
    if not (dom_restricted and dow_restricted):
        if not any(any(d <= _MAX_MONTH_DAYS[m] for d in dom_set) for m in mons):
            raise ValueError("impossible calendar date in cron expression")

    tz = after_dt.tzinfo
    # Earliest candidate minute strictly > after_dt
    base = after_dt.replace(second=0, microsecond=0)
    # Advance by 1 minute cleanly across month/year rolls via ordinal/timestamp free math
    y, mo, dy, hr, mi = base.year, base.month, base.day, base.hour, base.minute + 1
    if mi >= 60:
        mi = 0
        hr += 1
    if hr >= 24:
        hr = 0
        dy += 1
    dim = calendar.monthrange(y, mo)[1]
    if dy > dim:
        dy = 1
        mo += 1
        if mo > 12:
            mo = 1
            y += 1

    max_year = after_dt.year + 12  # Covers 8-year century non-leap spans (e.g. 2096 -> 2104)
    while y <= max_year:
        if mo not in mons:
            nxt_mons = [m for m in mons if m > mo]
            if nxt_mons:
                mo = nxt_mons[0]
            else:
                y += 1
                mo = mons[0]
            dy, hr, mi = 1, 0, 0
            continue

        dim = calendar.monthrange(y, mo)[1]
        if dy > dim:
            mo += 1
            if mo > 12:
                mo = 1
                y += 1
            dy, hr, mi = 1, 0, 0
            continue

        cdow = _cron_dow(y, mo, dy)
        if dom_restricted and dow_restricted:
            day_ok = (dy in dom_set) or (cdow in dow_set)
        else:
            day_ok = (dy in dom_set) and (cdow in dow_set)

        if not day_ok:
            dy += 1
            hr, mi = 0, 0
            continue

        if hr not in hrs:
            nxt_hrs = [h for h in hrs if h > hr]
            if nxt_hrs:
                hr = nxt_hrs[0]
                mi = 0
            else:
                dy += 1
                hr, mi = 0, 0
            continue

        nxt_mins = [m for m in mins if m >= mi]
        if not nxt_mins:
            hr += 1
            mi = 0
            if hr >= 24:
                hr = 0
                dy += 1
            continue

        return datetime(y, mo, dy, hr, nxt_mins[0], 0, 0, tzinfo=tz)

    raise ValueError("cron schedule has no occurrence within search horizon")
"""

_CRON_PUB_TEST = """from datetime import datetime, timezone
import pathlib
import sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from cron_next import next_cron_time


def t1_every_15_min():
    dt = datetime(2026, 5, 10, 14, 15, 0, tzinfo=timezone.utc)
    assert next_cron_time("*/15 * * * *", dt) == datetime(2026, 5, 10, 14, 30, 0, tzinfo=timezone.utc)


def t2_subminute_seconds_advance():
    dt = datetime(2026, 5, 10, 14, 15, 1, tzinfo=timezone.utc)
    assert next_cron_time("15 14 * * *", dt) == datetime(2026, 5, 11, 14, 15, 0, tzinfo=timezone.utc)


def t3_sunday_0_and_7_and_monday_1():
    # 2026-12-26 is Saturday (cron dow=6); 2026-12-27 is Sunday (0 or 7); 2026-12-28 is Monday (1)
    sat = datetime(2026, 12, 26, 12, 0, tzinfo=timezone.utc)
    assert next_cron_time("0 9 * * 7", sat) == datetime(2026, 12, 27, 9, 0, tzinfo=timezone.utc)
    assert next_cron_time("0 9 * * 1", sat) == datetime(2026, 12, 28, 9, 0, tzinfo=timezone.utc)


def t4_posix_dom_or_dow_semantics():
    # Both restricted: 15th of month OR Monday -> from Sat 2026-12-26 hits Mon 2026-12-28!
    sat = datetime(2026, 12, 26, 12, 0, tzinfo=timezone.utc)
    assert next_cron_time("0 0 15 * 1", sat) == datetime(2026, 12, 28, 0, 0, tzinfo=timezone.utc)


def t5_leap_year_feb_29():
    dt = datetime(2026, 3, 1, 0, 0, tzinfo=timezone.utc)
    assert next_cron_time("30 6 29 2 *", dt) == datetime(2028, 2, 29, 6, 30, tzinfo=timezone.utc)


def t6_offset_slash_and_impossible_date():
    dt = datetime(2026, 1, 1, 0, 10, tzinfo=timezone.utc)
    assert next_cron_time("5/20 * * * *", dt) == datetime(2026, 1, 1, 0, 25, tzinfo=timezone.utc)
    try:
        next_cron_time("0 0 31 4 *", dt)
        raise AssertionError("expected ValueError on April 31")
    except ValueError:
        pass


TESTS = [
    ("every_15_min", t1_every_15_min),
    ("subminute_seconds", t2_subminute_seconds_advance),
    ("sunday_7_monday_1", t3_sunday_0_and_7_and_monday_1),
    ("posix_dom_or_dow", t4_posix_dom_or_dow_semantics),
    ("leap_year_feb_29", t5_leap_year_feb_29),
    ("offset_slash_and_impossible", t6_offset_slash_and_impossible_date),
]

if __name__ == "__main__":
    passed = 0
    for name, fn in TESTS:
        try:
            fn()
            passed += 1
        except Exception as exc:
            print(f"FAIL {name}: {exc}")
    print(f"PASS {passed}/{len(TESTS)}")
    sys.exit(0 if passed == len(TESTS) else 1)
"""

_CRON_HID_TEST = """from datetime import datetime, timezone
import pathlib
import sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from cron_next import next_cron_time


def h1_century_non_leap_2100_skip():
    # 2100 is NOT a leap year! Next Feb 29 after 2096-03-01 is 2104-02-29!
    dt = datetime(2096, 3, 1, 0, 0, tzinfo=timezone.utc)
    assert next_cron_time("0 0 29 2 *", dt) == datetime(2104, 2, 29, 0, 0, tzinfo=timezone.utc)


def h2_year_rollover_dec_31():
    dt = datetime(2026, 12, 31, 23, 59, 0, tzinfo=timezone.utc)
    assert next_cron_time("0 0 1 1 *", dt) == datetime(2027, 1, 1, 0, 0, tzinfo=timezone.utc)


def h3_star_slash_counts_as_restricted_posix():
    # dom='*/10' (1,11,21,31) and dow='0' (Sunday): OR semantics!
    # Sat 2026-05-02 -> Sun 2026-05-03 matches dow=0 even though day=3 not in dom!
    dt = datetime(2026, 5, 2, 18, 0, tzinfo=timezone.utc)
    assert next_cron_time("0 8 */10 * 0", dt) == datetime(2026, 5, 3, 8, 0, tzinfo=timezone.utc)


def h4_impossible_feb_30_with_star_dow_rejected():
    try:
        next_cron_time("0 0 30 2 *", datetime(2026, 1, 1))
        raise AssertionError("expected ValueError on Feb 30")
    except ValueError:
        pass


def h5_feb_30_rescued_by_restricted_dow_or():
    # With restricted dow=1 (Mon), OR-semantics CAN fire on Mondays in Feb!
    dt = datetime(2026, 2, 1, 0, 0)  # Sunday
    assert next_cron_time("0 0 30 2 1", dt) == datetime(2026, 2, 2, 0, 0)


def h6_comma_ranges_and_steps():
    dt = datetime(2026, 6, 1, 10, 4)
    assert next_cron_time("1-10/3,45 10-12 * * *", dt) == datetime(2026, 6, 1, 10, 7)


def h7_naive_datetime_tz_preserved():
    res = next_cron_time("5 1 * * *", datetime(2026, 6, 1, 1, 5, 0))
    assert res == datetime(2026, 6, 2, 1, 5, 0) and res.tzinfo is None


def h8_reject_out_of_bounds_fields():
    for bad in ["60 * * * *", "* 24 * * *", "* * 0 * *", "* * * 13 *", "* * * * 8", "* * * *", "*/0 * * * *"]:
        try:
            next_cron_time(bad, datetime(2026, 1, 1))
            raise AssertionError(f"expected ValueError on {bad!r}")
        except ValueError:
            pass


def h9_reject_reversed_range():
    try:
        next_cron_time("10-5 * * * *", datetime(2026, 1, 1))
        raise AssertionError("expected ValueError")
    except ValueError:
        pass


def h10_friday_13th_only_when_dom_only_Wait_and_check():
    # To require Friday AND 13th in standard cron, only works if tested via single day or check month jump:
    # Check month jump on 31st-only months (Jan 31 -> Mar 31 skipping Feb!)
    dt = datetime(2026, 1, 31, 12, 0)
    assert next_cron_time("0 12 31 * *", dt) == datetime(2026, 3, 31, 12, 0)


TESTS = [
    ("h1_century_2100", h1_century_non_leap_2100_skip),
    ("h2_year_rollover", h2_year_rollover_dec_31),
    ("h3_star_slash_restricted", h3_star_slash_counts_as_restricted_posix),
    ("h4_feb_30_rejected", h4_impossible_feb_30_with_star_dow_rejected),
    ("h5_feb_30_dow_or", h5_feb_30_rescued_by_restricted_dow_or),
    ("h6_comma_ranges_steps", h6_comma_ranges_and_steps),
    ("h7_naive_tz", h7_naive_datetime_tz_preserved),
    ("h8_out_of_bounds", h8_reject_out_of_bounds_fields),
    ("h9_reversed_range", h9_reject_reversed_range),
    ("h10_skip_short_month", h10_friday_13th_only_when_dom_only_Wait_and_check),
]

if __name__ == "__main__":
    passed = 0
    for name, fn in TESTS:
        try:
            fn()
            passed += 1
        except Exception as exc:
            print(f"FAIL {name}: {exc}")
    print(f"PASS {passed}/{len(TESTS)}")
    sys.exit(0 if passed == len(TESTS) else 1)
"""


# ==============================================================================
# 7. py_proto_semver_range (Domain 4: py_proto)
# ==============================================================================

_SEMVER_PROMPT = """Fix `semver_range.py` implementing SemVer 2.0 precedence and npm-style range resolution (`parse_semver`, `satisfies`, `max_satisfying`).

Contract:
- `parse_semver(v: str) -> SemVer` parses strict SemVer 2.0 `MAJOR.MINOR.PATCH[-prerelease][+build]` (no leading `v`, no leading zeroes on `MAJOR`/`MINOR`/`PATCH` or purely-numeric prerelease identifiers like `-01`; prerelease identifiers are dot-separated `[0-9A-Za-z-]+`, non-empty; raise `ValueError` on invalid versions).
- SemVer 2.0 ordering:
  - Compare `(major, minor, patch)` as integers.
  - A normal release has HIGHER precedence than a prerelease with the same `(major, minor, patch)` (`1.0.0 > 1.0.0-rc.1`).
  - Prerelease tuples compare left-to-right: numeric-only identifiers compare as integers (`2 < 10`), alphanumeric compare ASCII-lexicographically, numeric always has LOWER precedence than alphanumeric (`99 < alpha`), and shorter prefix loses (`1.0.0-alpha < 1.0.0-alpha.1`). Build metadata `+...` does not affect precedence.
- `satisfies(version: str, range_expr: str) -> bool`:
  - `range_expr` is `||`-separated OR-clauses; each clause is whitespace-separated AND-comparators (empty clause or `*` matches any non-prerelease version).
  - Supported comparators inside a clause:
    - Exact / relational: `1.2.3`, `=1.2.3`, `>1.2.3`, `>=1.2.3`, `<2.0.0`, `<=2.0.0` (allow optional space after operator? No, standard compact `>=1.2.3`, plus hyphen range `A - B` with spaces around `-`).
    - Wildcard X-ranges (`*`, `x`, `X`, `1`, `1.x`, `1.2.*`): `1.x` -> `>=1.0.0 <2.0.0`, `1.2.x` -> `>=1.2.0 <1.3.0`.
    - Tilde: `~1.2.3[-pre]` -> `>=1.2.3[-pre] <1.3.0`; `~1.2` -> `>=1.2.0 <1.3.0`; `~1` -> `>=1.0.0 <2.0.0`.
    - Caret (leftmost non-zero!): `^1.2.3[-pre]` -> `>=1.2.3[-pre] <2.0.0`; **`^0.2.3[-pre]` -> `>=0.2.3[-pre] <0.3.0`**; **`^0.0.3[-pre]` -> `>=0.0.3[-pre] <0.0.4`**; `^0.0` -> `>=0.0.0 <0.1.0`; `^1.x` -> `>=1.0.0 <2.0.0`.
    - Hyphen ranges: `1.2.3 - 2.3.4` -> `>=1.2.3 <=2.3.4`; partial upper `1.2.3 - 2.3` -> `>=1.2.3 <2.4.0`; partial lower `1.2 - 2.3.4` -> `>=1.2.0 <=2.3.4`.
  - **npm Prerelease Gate:** If `version` has a prerelease tag (e.g. `1.2.4-beta.1`), an AND-clause matches ONLY if all bounds pass AND at least one comparator explicitly written in that AND-clause carries a prerelease tag with the **exact same `(major, minor, patch)`** `(1, 2, 4)`! (And an upper bound like `<2.0.0` without prerelease must reject `2.0.0-alpha.1`!)
- `max_satisfying(versions: Iterable[str], range_expr: str) -> str | None`: returns the input version string with highest SemVer precedence satisfying `range_expr` (or `None` if none match).
"""

_SEMVER_STARTER = """\"\"\"SemVer 2.0 parser and range solver (starter with caret-zero & prerelease bugs).\"\"\"

from __future__ import annotations

from dataclasses import dataclass
from functools import total_ordering
from typing import Iterable, Optional, Tuple


@total_ordering
@dataclass(frozen=True)
class SemVer:
    major: int
    minor: int
    patch: int
    prerelease: Tuple[str, ...] = ()
    build: str = ""

    def __lt__(self, other: object) -> bool:
        if not isinstance(other, SemVer):
            return NotImplemented
        if (self.major, self.minor, self.patch) != (other.major, other.minor, other.patch):
            return (self.major, self.minor, self.patch) < (other.major, other.minor, other.patch)
        # BUG: empty prerelease () compares < ('rc', '1') so 1.0.0 < 1.0.0-rc.1, and strings compare "10" < "2"!
        return self.prerelease < other.prerelease


def parse_semver(v: str) -> SemVer:
    plus = v.find("+")
    build = "" if plus < 0 else v[plus + 1 :]
    core = v if plus < 0 else v[:plus]
    dash = core.find("-")
    pre = () if dash < 0 else tuple(core[dash + 1 :].split("."))
    nums = (core if dash < 0 else core[:dash]).split(".")
    if len(nums) != 3:
        raise ValueError("bad semver")
    return SemVer(int(nums[0]), int(nums[1]), int(nums[2]), pre, build)


def satisfies(version: str, range_expr: str) -> bool:
    sv = parse_semver(version)
    for clause in range_expr.split("||"):
        ok = True
        for tok in clause.strip().split():
            if tok == "*":
                continue
            if tok.startswith("^"):
                b = parse_semver(tok[1:])
                # BUG: always bumps major even for ^0.2.3 and ^0.0.3, and ignores prerelease gate
                if not (sv >= b and sv < SemVer(b.major + 1, 0, 0)):
                    ok = False
            elif tok.startswith("~"):
                b = parse_semver(tok[1:])
                if not (sv >= b and sv < SemVer(b.major, b.minor + 1, 0)):
                    ok = False
            elif tok.startswith(">="):
                if not (sv >= parse_semver(tok[2:])):
                    ok = False
            elif tok.startswith("<="):
                if not (sv <= parse_semver(tok[2:])):
                    ok = False
            elif tok.startswith(">"):
                if not (sv > parse_semver(tok[1:])):
                    ok = False
            elif tok.startswith("<"):
                if not (sv < parse_semver(tok[1:])):
                    ok = False
            else:
                if sv != parse_semver(tok.lstrip("=")):
                    ok = False
        if ok:
            return True
    return False


def max_satisfying(versions: Iterable[str], range_expr: str) -> Optional[str]:
    best_s: Optional[str] = None
    best_v: Optional[SemVer] = None
    for s in versions:
        if satisfies(s, range_expr):
            v = parse_semver(s)
            if best_v is None or v > best_v:
                best_v = v
                best_s = s
    return best_s
"""

_SEMVER_REFERENCE = """\"\"\"Strict SemVer 2.0 and npm range solver.\"\"\"

from __future__ import annotations

from dataclasses import dataclass
from functools import total_ordering
import re
from typing import Callable, Iterable, List, Optional, Set, Tuple

_IDENT_RE = re.compile(r"^[0-9A-Za-z-]+$")


def _check_num_no_leading_zero(s: str) -> int:
    if not s or not s.isdigit() or (len(s) > 1 and s[0] == "0"):
        raise ValueError(f"invalid numeric identifier {s!r}")
    return int(s)


@total_ordering
@dataclass(frozen=True)
class SemVer:
    major: int
    minor: int
    patch: int
    prerelease: Tuple[str, ...] = ()
    build: str = ""

    @property
    def mmp(self) -> Tuple[int, int, int]:
        return (self.major, self.minor, self.patch)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SemVer):
            return NotImplemented
        return self.mmp == other.mmp and self.prerelease == other.prerelease

    def __lt__(self, other: object) -> bool:
        if not isinstance(other, SemVer):
            return NotImplemented
        if self.mmp != other.mmp:
            return self.mmp < other.mmp
        if not self.prerelease and not other.prerelease:
            return False
        if not self.prerelease:
            return False  # normal > prerelease
        if not other.prerelease:
            return True
        for a, b in zip(self.prerelease, other.prerelease):
            if a == b:
                continue
            ad, bd = a.isdigit(), b.isdigit()
            if ad and bd:
                return int(a) < int(b)
            if ad != bd:
                return ad  # numeric < alphanumeric
            return a < b
        return len(self.prerelease) < len(other.prerelease)


def parse_semver(v: str) -> SemVer:
    if not v or v != v.strip():
        raise ValueError(f"invalid semver {v!r}")
    plus = v.find("+")
    build = ""
    core = v
    if plus >= 0:
        build = v[plus + 1 :]
        core = v[:plus]
        if not build or any(not p or not _IDENT_RE.match(p) for p in build.split(".")):
            raise ValueError(f"invalid build metadata in {v!r}")
    dash = core.find("-")
    pre: Tuple[str, ...] = ()
    if dash >= 0:
        pre_str = core[dash + 1 :]
        core = core[:dash]
        if not pre_str:
            raise ValueError(f"empty prerelease in {v!r}")
        pts = pre_str.split(".")
        for p in pts:
            if not p or not _IDENT_RE.match(p):
                raise ValueError(f"invalid prerelease id {p!r}")
            if p.isdigit() and len(p) > 1 and p[0] == "0":
                raise ValueError(f"leading zero in numeric prerelease {p!r}")
        pre = tuple(pts)
    nums = core.split(".")
    if len(nums) != 3:
        raise ValueError(f"expected MAJOR.MINOR.PATCH in {v!r}")
    return SemVer(
        _check_num_no_leading_zero(nums[0]),
        _check_num_no_leading_zero(nums[1]),
        _check_num_no_leading_zero(nums[2]),
        pre,
        build,
    )


# Lowest possible prerelease sentinel `< X.Y.Z-0` excludes all X.Y.Z-* prereleases!
def _zero_pre(maj: int, mino: int, pat: int) -> SemVer:
    return SemVer(maj, mino, pat, ("0",))


def _parse_partial(s: str) -> Tuple[Optional[int], Optional[int], Optional[int], Tuple[str, ...]]:
    if not s:
        raise ValueError("empty version token")
    plus = s.find("+")
    core = s if plus < 0 else s[:plus]
    dash = core.find("-")
    pre: Tuple[str, ...] = ()
    if dash >= 0:
        pre_str = core[dash + 1 :]
        core = core[:dash]
        if not pre_str:
            raise ValueError("empty prerelease")
        pts = pre_str.split(".")
        for p in pts:
            if not p or not _IDENT_RE.match(p) or (p.isdigit() and len(p) > 1 and p[0] == "0"):
                raise ValueError(f"bad prerelease {p!r}")
        pre = tuple(pts)
    parts = core.split(".")
    if len(parts) > 3:
        raise ValueError(f"too many version parts in {s!r}")

    def p_comp(idx: int) -> Optional[int]:
        if idx >= len(parts) or parts[idx] in ("*", "x", "X"):
            return None
        return _check_num_no_leading_zero(parts[idx])

    maj = p_comp(0)
    mino = p_comp(1) if maj is not None else None
    pat = p_comp(2) if mino is not None else None
    if maj is None and any(idx < len(parts) and parts[idx] not in ("*", "x", "X") for idx in (1, 2)):
        raise ValueError(f"bad wildcard {s!r}")
    if mino is None and len(parts) == 3 and parts[2] not in ("*", "x", "X"):
        raise ValueError(f"bad wildcard {s!r}")
    if pre and pat is None:
        raise ValueError("prerelease on wildcard")
    return maj, mino, pat, pre


def _compile_clause(clause: str) -> Tuple[List[Callable[[SemVer], bool]], Set[Tuple[int, int, int]]]:
    tokens = clause.strip().split()
    preds: List[Callable[[SemVer], bool]] = []
    allowed_pre_mmp: Set[Tuple[int, int, int]] = set()
    if not tokens:
        return preds, allowed_pre_mmp

    i = 0
    while i < len(tokens):
        if i + 2 < len(tokens) and tokens[i + 1] == "-":
            lo_s, hi_s = tokens[i], tokens[i + 2]
            i += 3
            lm, lmi, lp, lpre = _parse_partial(lo_s)
            lo_v = SemVer(lm or 0, lmi or 0, lp or 0, lpre)
            if lpre:
                allowed_pre_mmp.add(lo_v.mmp)
            preds.append(lambda v, b=lo_v: v >= b)

            hm, hmi, hp, hpre = _parse_partial(hi_s)
            if hm is None:
                pass
            elif hmi is None:
                preds.append(lambda v, u=_zero_pre(hm + 1, 0, 0): v < u)
            elif hp is None:
                preds.append(lambda v, u=_zero_pre(hm, hmi + 1, 0): v < u)
            else:
                hi_v = SemVer(hm, hmi, hp, hpre)
                if hpre:
                    allowed_pre_mmp.add(hi_v.mmp)
                preds.append(lambda v, b=hi_v: v <= b)
            continue

        tok = tokens[i]
        i += 1
        if tok.startswith("~"):
            maj, mino, pat, pre = _parse_partial(tok[1:])
            if maj is None:
                continue
            lo_v = SemVer(maj, mino or 0, pat or 0, pre)
            if pre:
                allowed_pre_mmp.add(lo_v.mmp)
            hi_v = _zero_pre(maj + 1, 0, 0) if mino is None else _zero_pre(maj, mino + 1, 0)
            preds.append(lambda v, lo=lo_v, hi=hi_v: lo <= v < hi)
        elif tok.startswith("^"):
            maj, mino, pat, pre = _parse_partial(tok[1:])
            if maj is None:
                continue
            lo_v = SemVer(maj, mino or 0, pat or 0, pre)
            if pre:
                allowed_pre_mmp.add(lo_v.mmp)
            if maj > 0 or mino is None:
                hi_v = _zero_pre(maj + 1, 0, 0)
            elif mino > 0 or pat is None:
                hi_v = _zero_pre(0, mino + 1, 0)
            else:
                hi_v = _zero_pre(0, 0, pat + 1)
            preds.append(lambda v, lo=lo_v, hi=hi_v: lo <= v < hi)
        elif tok.startswith((">=", "<=", ">", "<", "=")):
            op = tok[:2] if tok[:2] in (">=", "<=") else tok[:1]
            maj, mino, pat, pre = _parse_partial(tok[len(op) :])
            if maj is None:
                if op in (">", "<"):
                    preds.append(lambda _v: False)
                continue
            if pat is not None:
                bv = SemVer(maj, mino, pat, pre)  # type: ignore[arg-type]
                if pre:
                    allowed_pre_mmp.add(bv.mmp)
                if op == "=":
                    preds.append(lambda v, b=bv: v == b)
                elif op == ">=":
                    preds.append(lambda v, b=bv: v >= b)
                elif op == "<=":
                    preds.append(lambda v, b=bv: v <= b)
                elif op == ">":
                    preds.append(lambda v, b=bv: v > b)
                else:
                    ub = bv if pre else _zero_pre(maj, mino, pat)  # type: ignore[arg-type]
                    preds.append(lambda v, b=ub: v < b)
            else:
                lo_v = SemVer(maj, mino or 0, 0)
                hi_v = _zero_pre(maj + 1, 0, 0) if mino is None else _zero_pre(maj, mino + 1, 0)
                if op == "=":
                    preds.append(lambda v, lo=lo_v, hi=hi_v: lo <= v < hi)
                elif op == ">=":
                    preds.append(lambda v, lo=lo_v: v >= lo)
                elif op == ">":
                    preds.append(lambda v, hi=hi_v: v >= hi)
                elif op == "<":
                    preds.append(lambda v, lo=_zero_pre(maj, mino or 0, 0): v < lo)
                else:
                    preds.append(lambda v, hi=hi_v: v < hi)
        else:
            maj, mino, pat, pre = _parse_partial(tok)
            if maj is None:
                continue
            if pat is not None:
                bv = SemVer(maj, mino, pat, pre)  # type: ignore[arg-type]
                if pre:
                    allowed_pre_mmp.add(bv.mmp)
                preds.append(lambda v, b=bv: v == b)
            else:
                lo_v = SemVer(maj, mino or 0, 0)
                hi_v = _zero_pre(maj + 1, 0, 0) if mino is None else _zero_pre(maj, mino + 1, 0)
                preds.append(lambda v, lo=lo_v, hi=hi_v: lo <= v < hi)

    return preds, allowed_pre_mmp


def satisfies(version: str, range_expr: str) -> bool:
    sv = parse_semver(version)
    clauses = range_expr.split("||")
    compiled = [_compile_clause(c) for c in clauses]
    for preds, allowed_pre in compiled:
        if sv.prerelease and sv.mmp not in allowed_pre:
            continue
        if all(p(sv) for p in preds):
            return True
    return False


def max_satisfying(versions: Iterable[str], range_expr: str) -> Optional[str]:
    best_s: Optional[str] = None
    best_v: Optional[SemVer] = None
    for s in versions:
        if satisfies(s, range_expr):
            v = parse_semver(s)
            if best_v is None or v > best_v:
                best_v = v
                best_s = s
    return best_s
"""

_SEMVER_PUB_TEST = """import pathlib
import sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from semver_range import max_satisfying, parse_semver, satisfies


def t1_normal_vs_prerelease_precedence():
    assert parse_semver("1.0.0-alpha.2") < parse_semver("1.0.0-alpha.10")
    assert parse_semver("1.0.0-rc.1") < parse_semver("1.0.0")


def t2_caret_zero_major_and_minor():
    assert satisfies("0.2.9", "^0.2.3") is True
    assert satisfies("0.3.0", "^0.2.3") is False
    assert satisfies("0.0.3", "^0.0.3") is True
    assert satisfies("0.0.4", "^0.0.3") is False


def t3_npm_prerelease_gate():
    assert satisfies("1.2.4-alpha.1", "^1.2.3") is False
    assert satisfies("1.2.3-alpha.3", "^1.2.3-alpha.1") is True
    assert satisfies("1.2.4-alpha.1", "^1.2.3-alpha.1") is False
    assert satisfies("1.2.4", "^1.2.3-alpha.1") is True


def t4_tilde_wildcards_and_hyphens():
    assert satisfies("1.2.9", "~1.2.3") is True and satisfies("1.3.0", "~1.2.3") is False
    assert satisfies("1.9.4", "1.x") is True and satisfies("2.0.0", "1.x") is False
    assert satisfies("2.3.9", "1.2.3 - 2.3") is True and satisfies("2.4.0", "1.2.3 - 2.3") is False


def t5_or_union_and_max_satisfying():
    pool = ["0.9.0", "1.0.0-rc.1", "1.2.0", "1.5.2", "2.0.0", "2.1.0"]
    assert max_satisfying(pool, "^1.0.0 || >=2.1.0") == "2.1.0"
    assert max_satisfying(pool, ">=1.0.0 <2.0.0") == "1.5.2"


def t6_reject_leading_zeros():
    for bad in ["01.2.3", "1.02.3", "1.2.03", "1.2.3-01", "v1.2.3"]:
        try:
            parse_semver(bad)
            raise AssertionError(f"expected ValueError on {bad!r}")
        except ValueError:
            pass


TESTS = [
    ("prerelease_precedence", t1_normal_vs_prerelease_precedence),
    ("caret_zero", t2_caret_zero_major_and_minor),
    ("prerelease_gate", t3_npm_prerelease_gate),
    ("tilde_wildcard_hyphen", t4_tilde_wildcards_and_hyphens),
    ("or_and_max_satisfying", t5_or_union_and_max_satisfying),
    ("reject_leading_zeros", t6_reject_leading_zeros),
]

if __name__ == "__main__":
    passed = 0
    for name, fn in TESTS:
        try:
            fn()
            passed += 1
        except Exception as exc:
            print(f"FAIL {name}: {exc}")
    print(f"PASS {passed}/{len(TESTS)}")
    sys.exit(0 if passed == len(TESTS) else 1)
"""

_SEMVER_HID_TEST = """import pathlib
import sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from semver_range import max_satisfying, parse_semver, satisfies


def h1_full_semver_spec_chain():
    chain = [
        "1.0.0-alpha",
        "1.0.0-alpha.1",
        "1.0.0-alpha.beta",
        "1.0.0-beta",
        "1.0.0-beta.2",
        "1.0.0-beta.11",
        "1.0.0-rc.1",
        "1.0.0",
    ]
    parsed = [parse_semver(x) for x in chain]
    for i in range(len(parsed) - 1):
        assert parsed[i] < parsed[i + 1], f"{chain[i]} not < {chain[i+1]}"


def h2_build_metadata_equality():
    assert parse_semver("1.2.3+20130313") == parse_semver("1.2.3+exp.sha.5114f85")
    assert satisfies("1.2.3+build.99", "=1.2.3") is True


def h3_upper_bound_excludes_boundary_prerelease():
    # <2.0.0 MUST reject 2.0.0-alpha.1 even if another comparator allows prereleases on 2.0.0?
    # Without 2.0.0 prerelease in clause, 2.0.0-alpha.1 is rejected by both gate AND _zero_pre!
    assert satisfies("2.0.0-alpha.1", ">=1.0.0 <2.0.0") is False


def h4_caret_partial_zero():
    assert satisfies("0.0.9", "^0.0") is True
    assert satisfies("0.1.0", "^0.0") is False
    assert satisfies("0.9.9", "^0.x") is True
    assert satisfies("1.0.0", "^0.x") is False


def h5_star_excludes_prerelease():
    assert satisfies("1.2.3", "*") is True
    assert satisfies("1.2.3-alpha.1", "*") is False


def h6_max_satisfying_none():
    assert max_satisfying(["1.0.0", "2.0.0"], "^3.0.0") is None


def h7_hyphen_exact_upper_inclusive():
    assert satisfies("2.3.4", "1.2.3 - 2.3.4") is True
    assert satisfies("2.3.5", "1.2.3 - 2.3.4") is False


def h8_numeric_smaller_than_alphanumeric_pre():
    assert parse_semver("1.0.0-99") < parse_semver("1.0.0-0a")


def h9_tilde_partial_major_only():
    assert satisfies("1.8.2", "~1") is True
    assert satisfies("2.0.0", "~1") is False


def h10_invalid_build_or_empty_pre():
    for bad in ["1.2.3-", "1.2.3+", "1.2.3-a..b", "1.2.3+a_b"]:
        try:
            parse_semver(bad)
            raise AssertionError(f"expected ValueError on {bad!r}")
        except ValueError:
            pass


TESTS = [
    ("h1_semver_spec_chain", h1_full_semver_spec_chain),
    ("h2_build_metadata", h2_build_metadata_equality),
    ("h3_upper_bound_pre", h3_upper_bound_excludes_boundary_prerelease),
    ("h4_caret_partial_zero", h4_caret_partial_zero),
    ("h5_star_no_pre", h5_star_excludes_prerelease),
    ("h6_max_none", h6_max_satisfying_none),
    ("h7_hyphen_exact", h7_hyphen_exact_upper_inclusive),
    ("h8_num_lt_alnum", h8_numeric_smaller_than_alphanumeric_pre),
    ("h9_tilde_major", h9_tilde_partial_major_only),
    ("h10_invalid_meta", h10_invalid_build_or_empty_pre),
]

if __name__ == "__main__":
    passed = 0
    for name, fn in TESTS:
        try:
            fn()
            passed += 1
        except Exception as exc:
            print(f"FAIL {name}: {exc}")
    print(f"PASS {passed}/{len(TESTS)}")
    sys.exit(0 if passed == len(TESTS) else 1)
"""


# ==============================================================================
# 8. py_proto_csv_stream (Domain 4: py_proto)
# ==============================================================================

_CSV_PROMPT = """Fix `csv_stream.py` implementing an RFC 4180 incremental streaming CSV parser (`StreamingCsvParser` and `CsvFormatError(ValueError)`) without importing Python's `csv` module (enforced by the test harness).

Contract:
- `p = StreamingCsvParser(delimiter: str = ",")` (single-character delimiter not in `('"', '\\r', '\\n')`, else `ValueError`).
- `p.feed(chunk: str) -> list[list[str]]` consumes arbitrary streaming string chunks (including 1-character splits mid-quote, between `"` and `"` of an escaped `""`, and between `\\r` and `\\n`) and returns all completed rows so far:
  - Both unquoted `\\r\\n` and unquoted `\\n` are valid record terminators. Inside quotes, `\\r\\n`, `\\n`, and `\\r` are preserved verbatim as field text.
  - Bare unquoted `\\r` not immediately followed by `\\n` (including a trailing unquoted `\\r` at `finish()`) raises `CsvFormatError`; if a chunk ends right after an unquoted `\\r`, buffer until the next `feed()` or `finish()` before emitting or rejecting.
- Quoting rules (strict RFC 4180):
  - A quoted field begins with `"` only at the exact start of a field. Inside quotes, `""` decodes to a single `"`, and everything else (including delimiters, `\\n`, `\\r`) is literal field text.
  - After the closing `"` of a quoted field, the very next character MUST be `delimiter`, `\\n`, `\\r\\n`, or EOF at `finish()` — any trailing characters (even spaces!) raise `CsvFormatError`.
  - Any `"` appearing inside an unquoted field (`a"b,c`) raises `CsvFormatError`.
- Record / EOF rules:
  - In `feed()`, each unquoted `\\n` or `\\r\\n` emits the current row (`a,b\\r\\n\\r\\nc,d` emits `["a", "b"]`, `[""]`, `["c", "d"]`, whereas a clean trailing newline at EOF `a,b\\n` leaves no pending row so `finish()` returns `[]`).
  - At `finish() -> list[list[str]]`: if inside an unclosed quoted field or pending unquoted `\\r`, raise `CsvFormatError`; if any field or delimiter has been started on the final unterminated line (e.g. `a,b` -> `["a", "b"]`, `a,` -> `["a", ""]`, `""` -> `[""]`), return `[row]`; if at clean start-of-row, return `[]`. Calling `feed()` or `finish()` after `finish()` raises `CsvFormatError`.
"""

_CSV_STARTER = """\"\"\"Streaming RFC 4180 CSV parser (starter with split, embedded-newline & quote bugs).\"\"\"

from __future__ import annotations

from typing import List


class CsvFormatError(ValueError):
    pass


class StreamingCsvParser:
    def __init__(self, delimiter: str = ",") -> None:
        if len(delimiter) != 1 or delimiter in ('"', "\\r", "\\n"):
            raise ValueError("bad delimiter")
        self.delimiter = delimiter
        self._buf = ""

    def _parse_line(self, line: str) -> List[str]:
        # BUG: assumes a record never spans '\\n' and accepts unclosed/stray quotes
        fields: List[str] = []
        cur: List[str] = []
        in_q = False
        i = 0
        while i < len(line):
            ch = line[i]
            if ch == '"':
                if in_q and i + 1 < len(line) and line[i + 1] == '"':
                    cur.append('"')
                    i += 2
                    continue
                in_q = not in_q
            elif ch == self.delimiter and not in_q:
                fields.append("".join(cur))
                cur = []
            else:
                cur.append(ch)
            i += 1
        fields.append("".join(cur))
        return fields

    def feed(self, chunk: str) -> List[List[str]]:
        self._buf += chunk
        rows: List[List[str]] = []
        while "\\n" in self._buf:
            ln, self._buf = self._buf.split("\\n", 1)
            rows.append(self._parse_line(ln.rstrip("\\r")))
        return rows

    def finish(self) -> List[List[str]]:
        if not self._buf:
            return []
        row = self._parse_line(self._buf.rstrip("\\r"))
        self._buf = ""
        return [row]
"""

_CSV_REFERENCE = """\"\"\"Strict RFC 4180 incremental streaming CSV state-machine parser.\"\"\"

from __future__ import annotations

from typing import List


class CsvFormatError(ValueError):
    pass


class StreamingCsvParser:
    # States: START_ROW, START_FIELD, UNQUOTED, IN_QUOTE, QUOTE_SEEN, CR_SEEN, FINISHED
    def __init__(self, delimiter: str = ",") -> None:
        if len(delimiter) != 1 or delimiter in ('"', "\\r", "\\n"):
            raise ValueError("invalid delimiter")
        self.delimiter = delimiter
        self._state = "START_ROW"
        self._row: List[str] = []
        self._field: List[str] = []

    def feed(self, chunk: str) -> List[List[str]]:
        if self._state == "FINISHED":
            raise CsvFormatError("parser already finished")
        out: List[List[str]] = []
        d = self.delimiter

        for ch in chunk:
            st = self._state
            if st == "CR_SEEN":
                if ch != "\\n":
                    raise CsvFormatError("bare CR without LF outside quotes")
                out.append(self._row)
                self._row = []
                self._state = "START_ROW"
                continue

            if st == "START_ROW":
                if ch == '"':
                    self._state = "IN_QUOTE"
                elif ch == d:
                    self._row.append("")
                    self._state = "START_FIELD"
                elif ch == "\\n":
                    out.append([""])
                elif ch == "\\r":
                    self._row = [""]
                    self._state = "CR_SEEN"
                else:
                    self._field.append(ch)
                    self._state = "UNQUOTED"

            elif st == "START_FIELD":
                if ch == '"':
                    self._state = "IN_QUOTE"
                elif ch == d:
                    self._row.append("")
                elif ch == "\\n":
                    self._row.append("")
                    out.append(self._row)
                    self._row = []
                    self._state = "START_ROW"
                elif ch == "\\r":
                    self._row.append("")
                    self._state = "CR_SEEN"
                else:
                    self._field.append(ch)
                    self._state = "UNQUOTED"

            elif st == "UNQUOTED":
                if ch == '"':
                    raise CsvFormatError("unexpected quote inside unquoted field")
                elif ch == d:
                    self._row.append("".join(self._field))
                    self._field = []
                    self._state = "START_FIELD"
                elif ch == "\\n":
                    self._row.append("".join(self._field))
                    self._field = []
                    out.append(self._row)
                    self._row = []
                    self._state = "START_ROW"
                elif ch == "\\r":
                    self._row.append("".join(self._field))
                    self._field = []
                    self._state = "CR_SEEN"
                else:
                    self._field.append(ch)

            elif st == "IN_QUOTE":
                if ch == '"':
                    self._state = "QUOTE_SEEN"
                else:
                    self._field.append(ch)

            elif st == "QUOTE_SEEN":
                if ch == '"':
                    self._field.append('"')
                    self._state = "IN_QUOTE"
                elif ch == d:
                    self._row.append("".join(self._field))
                    self._field = []
                    self._state = "START_FIELD"
                elif ch == "\\n":
                    self._row.append("".join(self._field))
                    self._field = []
                    out.append(self._row)
                    self._row = []
                    self._state = "START_ROW"
                elif ch == "\\r":
                    self._row.append("".join(self._field))
                    self._field = []
                    self._state = "CR_SEEN"
                else:
                    raise CsvFormatError(f"unexpected character {ch!r} after closing quote")

        return out

    def finish(self) -> List[List[str]]:
        st = self._state
        if st == "FINISHED":
            raise CsvFormatError("finish() called twice")
        self._state = "FINISHED"
        if st in ("IN_QUOTE", "CR_SEEN"):
            raise CsvFormatError(f"unterminated CSV state {st} at EOF")
        if st == "START_ROW":
            return []
        self._row.append("".join(self._field))
        self._field = []
        row = self._row
        self._row = []
        return [row]
"""

_CSV_PUB_TEST = """import ast
import pathlib
import sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import csv_stream
from csv_stream import CsvFormatError, StreamingCsvParser


def _forbid_csv_import():
    tree = ast.parse(pathlib.Path(csv_stream.__file__).read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.Import) and any(a.name == "csv" for a in node.names):
            raise AssertionError("importing stdlib csv is forbidden")
        if isinstance(node, ast.ImportFrom) and node.module == "csv":
            raise AssertionError("importing from stdlib csv is forbidden")


def t1_basic_rows_and_trailing_newline():
    _forbid_csv_import()
    p = StreamingCsvParser()
    assert p.feed("a,b,c\\n1,2,3\\r\\n") == [["a", "b", "c"], ["1", "2", "3"]]
    assert p.finish() == []


def t2_embedded_newlines_and_delimiters():
    p = StreamingCsvParser()
    rows = p.feed('id,"line1\\nline2,still_col2",ok\\r\\n') + p.finish()
    assert rows == [["id", "line1\\nline2,still_col2", "ok"]]


def t3_one_char_streaming_splits_on_escaped_quotes_and_crlf():
    text = '"a""b","c\\r\\nd"\\r\\nx,"",z'
    p = StreamingCsvParser()
    rows = []
    for ch in text:
        rows.extend(p.feed(ch))
    rows.extend(p.finish())
    assert rows == [['a"b', "c\\r\\nd"], ["x", "", "z"]]


def t4_unclosed_quote_at_eof():
    p = StreamingCsvParser()
    p.feed('a,"unclosed\\nstill')
    try:
        p.finish()
        raise AssertionError("expected CsvFormatError")
    except CsvFormatError:
        pass


def t5_stray_quote_and_trailing_garbage():
    for bad in ['a"b,c\\n', '"abc"d,e\\n', '"abc" ,e\\n']:
        p = StreamingCsvParser()
        try:
            p.feed(bad)
            p.finish()
            raise AssertionError(f"expected CsvFormatError on {bad!r}")
        except CsvFormatError:
            pass


def t6_trailing_delimiter_and_empty_quoted_row():
    p = StreamingCsvParser()
    rows = p.feed('""\\na,') + p.finish()
    assert rows == [[""], ["a", ""]]


TESTS = [
    ("basic_and_trailing_nl", t1_basic_rows_and_trailing_newline),
    ("embedded_newlines", t2_embedded_newlines_and_delimiters),
    ("one_char_splits", t3_one_char_streaming_splits_on_escaped_quotes_and_crlf),
    ("unclosed_quote_eof", t4_unclosed_quote_at_eof),
    ("stray_quote_garbage", t5_stray_quote_and_trailing_garbage),
    ("trailing_delim_empty_quote", t6_trailing_delimiter_and_empty_quoted_row),
]

if __name__ == "__main__":
    passed = 0
    for name, fn in TESTS:
        try:
            fn()
            passed += 1
        except Exception as exc:
            print(f"FAIL {name}: {exc}")
    print(f"PASS {passed}/{len(TESTS)}")
    sys.exit(0 if passed == len(TESTS) else 1)
"""

_CSV_HID_TEST = """import pathlib
import sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from csv_stream import CsvFormatError, StreamingCsvParser


def h1_empty_stream():
    p = StreamingCsvParser()
    assert p.feed("") == [] and p.finish() == []


def h2_custom_tab_delimiter():
    p = StreamingCsvParser(delimiter="\\t")
    rows = p.feed('a\\t"b\\tc"\\td\\n') + p.finish()
    assert rows == [["a", "b\\tc", "d"]]


def h3_invalid_delimiter_rejected():
    for bad_d in ["", ",,", '"', "\\n", "\\r"]:
        try:
            StreamingCsvParser(delimiter=bad_d)
            raise AssertionError("expected ValueError")
        except ValueError:
            pass


def h4_bare_cr_outside_quotes_rejected():
    p = StreamingCsvParser()
    try:
        p.feed("a,b\\rc,d\\n")
        raise AssertionError("expected CsvFormatError on bare CR")
    except CsvFormatError:
        pass


def h5_trailing_cr_at_eof_rejected():
    p = StreamingCsvParser()
    p.feed("a,b\\r")
    try:
        p.finish()
        raise AssertionError("expected CsvFormatError on trailing CR")
    except CsvFormatError:
        pass


def h6_bare_cr_inside_quotes_allowed():
    p = StreamingCsvParser()
    assert p.feed('"a\\rb",c\\n') + p.finish() == [["a\\rb", "c"]]


def h7_interior_blank_line():
    p = StreamingCsvParser()
    assert p.feed("a,b\\r\\n\\r\\nc,d\\r\\n") + p.finish() == [["a", "b"], [""], ["c", "d"]]


def h8_quadruple_quotes():
    p = StreamingCsvParser()
    assert p.feed('"' * 6) + p.finish() == [['""']]


def h9_feed_after_finish_raises():
    p = StreamingCsvParser()
    p.finish()
    try:
        p.feed("a")
        raise AssertionError("expected error after finish")
    except CsvFormatError:
        pass


def h10_chunk_boundary_every_2_chars():
    data = '1,"two,""2\""",3\\r\\n"4\\nfour",,6'
    p = StreamingCsvParser()
    out = []
    for i in range(0, len(data), 2):
        out.extend(p.feed(data[i : i + 2]))
    out.extend(p.finish())
    assert out == [["1", 'two,"2"', "3"], ["4\\nfour", "", "6"]]


TESTS = [
    ("h1_empty_stream", h1_empty_stream),
    ("h2_tab_delimiter", h2_custom_tab_delimiter),
    ("h3_invalid_delimiter", h3_invalid_delimiter_rejected),
    ("h4_bare_cr_unquoted", h4_bare_cr_outside_quotes_rejected),
    ("h5_trailing_cr_eof", h5_trailing_cr_at_eof_rejected),
    ("h6_bare_cr_quoted", h6_bare_cr_inside_quotes_allowed),
    ("h7_interior_blank_line", h7_interior_blank_line),
    ("h8_quadruple_quotes", h8_quadruple_quotes),
    ("h9_feed_after_finish", h9_feed_after_finish_raises),
    ("h10_two_char_chunks", h10_chunk_boundary_every_2_chars),
]

if __name__ == "__main__":
    passed = 0
    for name, fn in TESTS:
        try:
            fn()
            passed += 1
        except Exception as exc:
            print(f"FAIL {name}: {exc}")
    print(f"PASS {passed}/{len(TESTS)}")
    sys.exit(0 if passed == len(TESTS) else 1)
"""


def get_py_tasks() -> List[CodeTask]:
    """Return the 8 Domain 3 (`py_algo`) and Domain 4 (`py_proto`) Python tasks."""
    return [
        CodeTask(
            task_id="py_algo_regex_nfa",
            domain="py_algo",
            language="python",
            is_canary=True,
            title="Thompson NFA Regex Matcher Without Backtracking",
            prompt_spec=_REGEX_PROMPT,
            starter_files={"regex_nfa.py": _REGEX_STARTER},
            reference_files={"regex_nfa.py": _REGEX_REFERENCE},
            public_test_files={"test_public.py": _REGEX_PUB_TEST},
            hidden_test_files={"test_hidden.py": _REGEX_HID_TEST},
            public_test_count=6,
            hidden_test_count=10,
            reference_notes="Replaces exponential backtracking with active NFA state-set simulation; fixes negated classes, escapes, dot-vs-newline, grouping/alternation, and search anchors.",
        ),
        CodeTask(
            task_id="py_algo_interval_set",
            domain="py_algo",
            language="python",
            is_canary=False,
            title="Canonical Mixed Open/Closed Interval Set Algebra",
            prompt_spec=_INTERVAL_PROMPT,
            starter_files={"interval_set.py": _INTERVAL_STARTER},
            reference_files={"interval_set.py": _INTERVAL_REFERENCE},
            public_test_files={"test_public.py": _INTERVAL_PUB_TEST},
            hidden_test_files={"test_hidden.py": _INTERVAL_HID_TEST},
            public_test_count=6,
            hidden_test_count=10,
            reference_notes="Preserves closed singleton [x,x], coalesces touching endpoints iff at least one side is closed, and flips boundary openness on set subtraction.",
        ),
        CodeTask(
            task_id="py_algo_expr_eval",
            domain="py_algo",
            language="python",
            is_canary=False,
            title="Exact Fraction Expression Parser & Right-Associative Evaluator",
            prompt_spec=_EXPR_PROMPT,
            starter_files={"expr_eval.py": _EXPR_STARTER},
            reference_files={"expr_eval.py": _EXPR_REFERENCE},
            public_test_files={"test_public.py": _EXPR_PUB_TEST},
            hidden_test_files={"test_hidden.py": _EXPR_HID_TEST},
            public_test_count=6,
            hidden_test_count=10,
            reference_notes="Fixes right-associative ** tighter than prefix unary - while allowing unary +/- in exponent, floored rational // and %, and trailing-token rejection.",
        ),
        CodeTask(
            task_id="py_algo_topo_dag",
            domain="py_algo",
            language="python",
            is_canary=False,
            title="Lexicographically Smallest Topological Sort & Shortest Cycle",
            prompt_spec=_TOPO_PROMPT,
            starter_files={"topo_dag.py": _TOPO_STARTER},
            reference_files={"topo_dag.py": _TOPO_REFERENCE},
            public_test_files={"test_public.py": _TOPO_PUB_TEST},
            hidden_test_files={"test_hidden.py": _TOPO_HID_TEST},
            public_test_count=6,
            hidden_test_count=10,
            reference_notes="Uses min-heap Kahn ordering with deduplicated parallel edges and iterative BFS from min-label roots to extract the shortest lexicographically smallest directed cycle.",
        ),
        CodeTask(
            task_id="py_proto_http_chunked",
            domain="py_proto",
            language="python",
            is_canary=True,
            title="Incremental RFC 9112 HTTP/1.1 Chunked Transfer Decoder",
            prompt_spec=_HTTP_PROMPT,
            starter_files={"http_chunked.py": _HTTP_STARTER},
            reference_files={"http_chunked.py": _HTTP_REFERENCE},
            public_test_files={"test_public.py": _HTTP_PUB_TEST},
            hidden_test_files={"test_hidden.py": _HTTP_HID_TEST},
            public_test_count=6,
            hidden_test_count=10,
            reference_notes="Explicit byte state machine surviving 1-byte TCP splits across CRLF/extensions/binary payload/trailers and rejecting smuggled bytes after 0-chunk completion.",
        ),
        CodeTask(
            task_id="py_proto_cron_next",
            domain="py_proto",
            language="python",
            is_canary=False,
            title="POSIX 5-Field UTC Cron Next-Fire Calculator",
            prompt_spec=_CRON_PROMPT,
            starter_files={"cron_next.py": _CRON_STARTER},
            reference_files={"cron_next.py": _CRON_REFERENCE},
            public_test_files={"test_public.py": _CRON_PUB_TEST},
            hidden_test_files={"test_hidden.py": _CRON_HID_TEST},
            public_test_count=6,
            hidden_test_count=10,
            reference_notes="Implements POSIX DOM-OR-DOW semantics, Sunday=0/7 mapping, a/step ranges, static impossible-date detection, and direct month/year jumping across century non-leap years.",
        ),
        CodeTask(
            task_id="py_proto_semver_range",
            domain="py_proto",
            language="python",
            is_canary=False,
            title="SemVer 2.0 Precedence & npm Caret/Prerelease Range Solver",
            prompt_spec=_SEMVER_PROMPT,
            starter_files={"semver_range.py": _SEMVER_STARTER},
            reference_files={"semver_range.py": _SEMVER_REFERENCE},
            public_test_files={"test_public.py": _SEMVER_PUB_TEST},
            hidden_test_files={"test_hidden.py": _SEMVER_HID_TEST},
            public_test_count=6,
            hidden_test_count=10,
            reference_notes="Fixes SemVer 2.0 numeric-vs-alphanumeric prerelease ordering, ^0.y.z / ^0.0.z leftmost-nonzero bounds, hyphen/X-ranges, and npm's same-tuple prerelease admission gate.",
        ),
        CodeTask(
            task_id="py_proto_csv_stream",
            domain="py_proto",
            language="python",
            is_canary=False,
            title="Incremental RFC 4180 Streaming CSV State-Machine Parser",
            prompt_spec=_CSV_PROMPT,
            starter_files={"csv_stream.py": _CSV_STARTER},
            reference_files={"csv_stream.py": _CSV_REFERENCE},
            public_test_files={"test_public.py": _CSV_PUB_TEST},
            hidden_test_files={"test_hidden.py": _CSV_HID_TEST},
            public_test_count=6,
            hidden_test_count=10,
            reference_notes="Character-level state machine handling 1-char splits across escaped quotes, CRLF, and multi-line quoted fields while rejecting stray/unclosed quotes.",
        ),
    ]


def build_py_tasks() -> Tuple[CodeTask, ...]:
    """Return tuple of the 8 Domain 3 & Domain 4 Python tasks (for `tasks_all.py`)."""
    return tuple(get_py_tasks())
