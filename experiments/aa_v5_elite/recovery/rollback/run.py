"""Build under /tmp. Only --run starts the CUDA-linked binary."""

import argparse
from contextlib import ExitStack, contextmanager
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import median
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
LLAMA = Path.home() / "llama-d1-src"
LIB = LLAMA / "build/bin"
CACHE = Path.home() / ".cache/omm-aa-dec18"
BASE = CACHE / "Qwen3.5-9B-Q8_0.gguf"
V3 = CACHE / "gguf/E_exec_recover_v3.f32.gguf"
PINNED = {
    BASE: "809626574d0cb43d4becfa56169980da2bb448f2299270f7be443cb89d0a6ae4",
    V3: "806ba2c1e94b7658eb56d0fdd8de53af8943e5f979d3431300afca6b2f8bbb75",
}
BUDGET = 1e-4


def check(ok, issue):
    if not ok:
        raise ValueError(issue)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def build(tmp, mock=False):
    target = tmp / ("mock" if mock else "probe")
    cmd = ["g++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror", "-pedantic",
           "-I" + str(LLAMA / "include"), "-I" + str(LLAMA / "ggml/include"), str(HERE / "probe.cpp")]
    if mock:
        cmd += [str(HERE / "mock.cpp")]
    else:
        cmd += ["-L" + str(LIB), "-Wl,-rpath," + str(LIB), "-lllama", "-lggml", "-lggml-base"]
    subprocess.run(cmd + ["-o", str(target)], cwd=tmp, check=True, env={**os.environ, "TMPDIR": str(tmp)})
    return target


def summarize(rows):
    expected = [(depth, i, "AB" if i % 2 == 0 else "BA") for depth in (256, 2048) for i in range(4)]
    check([(r["depth"], r["rep"], r["order"]) for r in rows] == expected, "incomplete paired rows")
    check(len({r["vocabulary"] for r in rows}) == 1, "vocabulary changed")
    pairs, flips = [], []
    for r in rows:
        check(r["parent_pos"] == r["restored_pos"] == r["depth"] - 1
              and r["scratch_pos"] == r["parent_pos"] + 256, "position mismatch")
        check(0 < r["partial_bytes"] < r["full_bytes"] < r["scratch_full_bytes"]
              and r["recurrent_bytes_equal"] is True, "state mismatch")
        check(len(r["comparisons"]) == 8, "missing comparison")
        for pos, c in enumerate(r["comparisons"]):
            check(all(math.isfinite(c[k]) and c[k] >= 0 for k in
                      ("paired_max_abs", "fresh_max_abs", "fresh_margin", "restore_margin")),
                  "invalid comparison")
            if not c["match"]:
                flips.append({"depth": r["depth"], "rep": r["rep"], "step": pos,
                              "fresh_margin": c["fresh_margin"], "restore_margin": c["restore_margin"]})
            pairs.append(c)
    paired = max(p["paired_max_abs"] for p in pairs)
    fresh = max(p["fresh_max_abs"] for p in pairs)
    verdict = "PASS"
    if fresh > BUDGET:
        verdict = "INCONCLUSIVE_CONTROL"
    elif paired > BUDGET:
        verdict = "FAIL_DRIFT"
    elif flips:
        verdict = "INCONCLUSIVE_FLIP"
    by_depth = {}
    for depth in (256, 2048):
        group = [r for r in rows if r["depth"] == depth]
        times = {k: median(r[k] for r in group) for k in ("push_ms", "restore_ms", "reprefill_ms")}
        times["push_plus_restore_ms"] = median(r["push_ms"] + r["restore_ms"] for r in group)
        by_depth[depth] = times
    return {"decision": verdict, "comparisons": len(pairs), "matches": len(pairs) - len(flips),
            "flips": flips, "max_abs": paired, "fresh_max_abs": fresh, "median_ms": by_depth}


def cpu_test(tmp):
    binary = build(tmp, mock=True)
    needed = subprocess.check_output(["readelf", "-d", str(binary)], text=True)
    check(all(name not in needed for name in ("llama", "ggml", "cuda")), "mock linked a model backend")
    for adapter, mode, decision in (("-", "", "PASS"), ("v3", "", "PASS"),
                                    ("v3", "tie", "INCONCLUSIVE_FLIP"), ("-", "drift", "FAIL_DRIFT"),
                                    ("v3", "short", None), ("-", "skip_trim", None),
                                    ("v3", "corrupt", None), ("v3", "attach", None)):
        res = subprocess.run([str(binary), "stub", adapter], cwd=tmp, text=True,
                             capture_output=True, env={"PROBE_FAULT": mode}, timeout=10)
        if decision:
            check(res.returncode == 0, res.stderr)
            rows = list(map(json.loads, res.stdout.splitlines()))
            check(summarize(rows)["decision"] == decision, "wrong mock decision")
            if not mode:
                rows[0]["comparisons"][0]["fresh_max_abs"] = 1.0
                check(summarize(rows)["decision"] == "INCONCLUSIVE_CONTROL", "missed broken control")
        else:
            check(res.returncode == 1 and "rollback probe:" in res.stderr, "fault was accepted")
        print("CPU double", adapter, mode or "clean", decision or "rejected", "OK")


@contextmanager
def locks():
    with ExitStack() as stack:
        descriptors = []
        for name in ("/tmp/bend-bench.lock", "/tmp/llb-gpu-bench.lock"):
            fd = os.open(name, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
            stack.callback(os.close, fd)
            subprocess.run(["/usr/bin/flock", "-x", "-w", "30", str(fd)],
                           pass_fds=(fd,), check=True, timeout=35)
            descriptors.append(fd)
        yield tuple(descriptors)


def save(path, data):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False, mode="w") as out:
        json.dump(data, out, indent=2, allow_nan=False)
        out.write("\n")
    os.replace(out.name, path)


def gpu_run(binary, output, arms):
    files = [BASE] + ([V3] if "v3" in arms else [])
    for path in files:
        check(sha(path) == PINNED[path], "unexpected weights " + path.name)
    output.mkdir(parents=True, exist_ok=False)
    env = {"HOME": str(Path.home()), "PATH": os.environ["PATH"], "LD_LIBRARY_PATH": str(LIB)}
    for key in ("CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER"):
        if key in os.environ:
            env[key] = os.environ[key]
    manifest = {
        "utc": datetime.now(timezone.utc).isoformat(), "arms": arms, "budget": BUDGET,
        "weights": {p.name: PINNED[p] for p in files}, "probe_sha256": sha(binary),
        "prereg_sha256": sha(HERE / "PREREG.md"), "code_manifest_sha256": sha(HERE / "CODE.sha256"),
        "libraries": {p.name: sha(p) for p in sorted(LIB.glob("lib*.so"))},
        "compiler": subprocess.check_output(["g++", "--version"], text=True).splitlines()[0],
    }
    save(output / "environment.json", manifest)
    success = True
    with locks() as fds:
        for arm in arms:
            cmd = ["/usr/bin/setpriv", "--pdeathsig=TERM", str(binary), str(BASE),
                   str(V3) if arm == "v3" else "-"]
            with (output / (arm + ".stderr")).open("xb") as err:
                res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=err, cwd=binary.parent,
                                     env=env, pass_fds=fds, timeout=600)
            rows = list(map(json.loads, res.stdout.splitlines()))
            if res.returncode:
                summary = {"decision": "BLOCKED", "returncode": res.returncode}
            else:
                summary = summarize(rows)
            save(output / (arm + ".json"), {"arm": arm, "summary": summary, "rows": rows})
            print(arm, summary, flush=True)
            success &= summary["decision"] == "PASS"
    return 0 if success else 2


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--cpu-test", action="store_true")
    mode.add_argument("--run", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--arms", choices=("stock", "v3"), nargs="+", default=["stock", "v3"])
    args = parser.parse_args()
    if args.run and (args.output is None or len(set(args.arms)) != len(args.arms)):
        parser.error("Specify a new --output directory and distinct arms")
    subprocess.run(["sha256sum", "-c", "PREREG.sha256", "CODE.sha256"], cwd=HERE, check=True)
    with tempfile.TemporaryDirectory(prefix="omm-rollback-", dir="/tmp") as scratch:
        binary = build(Path(scratch))
        if args.cpu_test:
            print("Production binary linked only. CPU controls use a separate test binary.")
            cpu_test(Path(scratch))
            return 0
        return gpu_run(binary, args.output.resolve(), args.arms)


if __name__ == "__main__":
    raise SystemExit(main())
