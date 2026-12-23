"""Locked local Q8_0 replay. Cache and logs contain private model output.

Use with backend(arm, workdir) as generate. A single owned llama-server
serves the arm over a private Unix socket, with no web UI or TCP listener.
"""

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
import hashlib
import http.client
import json
import math
import os
from pathlib import Path
import socket
import subprocess
import tempfile
import time


ROOT = Path.home() / ".cache/omm-aa-dec18"
MODEL = ROOT / "Qwen3.5-9B-Q8_0.gguf"
SERVER = Path.home() / "llama-d1-src/build/bin/llama-server"
Q8_SHA = "809626574d0cb43d4becfa56169980da2bb448f2299270f7be443cb89d0a6ae4"
ADAPTER_SHA = {
    "v1": "97c417caf17282db04183c98448a586788797543625d2ba39c2c410bd92b3f27",
    "v3": "806ba2c1e94b7658eb56d0fdd8de53af8943e5f979d3431300afca6b2f8bbb75",
}
LOCKS = ("/tmp/bend-bench.lock", "/tmp/llb-gpu-bench.lock")
SLOTS, CONTEXT = 10, 16384
REQUEST_SECONDS = 1800


def _json(obj):
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False,
                      separators=(",", ":")).encode()


def _digest(obj):
    return hashlib.sha256(_json(obj)).hexdigest()


def _sha(path):
    h = hashlib.sha256()
    with path.open("rb") as src:
        for block in iter(lambda: src.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _write(path, obj):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        f.write(_json(obj))
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name, path)


def _configuration(arm):
    if arm not in ("stock", "v1", "v3"):
        raise ValueError(f"Unexpected Q8 arm {arm!r}")
    args = [str(SERVER), "-m", str(MODEL), "--offline", "--no-webui", "--special",
            "--ctx-size", str(SLOTS * CONTEXT), "--parallel", str(SLOTS), "--no-kv-unified",
            "--no-context-shift", "--no-cache-prompt", "--cache-ram", "0",
            "--threads-http", str(SLOTS + 2), "--timeout", str(REQUEST_SECONDS),
            "--fit", "off", "-ngl", "99", "--flash-attn", "on"]
    if _sha(MODEL) != Q8_SHA:
        raise ValueError(f"Unexpected Q8_0 model hash for {MODEL}")
    adapter = verification_sha = None
    if arm != "stock":
        path = ROOT / "gguf" / f"E_exec_recover_{arm}.f32.gguf"
        verification = path.with_name(f"{arm}.verification.json").read_bytes()
        verification_sha = hashlib.sha256(verification).hexdigest()
        info = json.loads(verification)
        required = {
            "tag": arm, "base_model": "Qwen/Qwen3.5-9B", "format": "F32",
            "weights_reference_sha256": Q8_SHA, "output": path.name,
            "output_sha256": ADAPTER_SHA[arm], "alpha": 128, "rank": 64,
            "matched_source_tensors": 256, "matched_base_modules": 128,
        }
        if any(info.get(k) != v for k, v in required.items()) or _sha(path) != ADAPTER_SHA[arm]:
            raise ValueError(f"Adapter or verification receipt mismatch for {arm}")
        adapter = str(path)
        args += ["--lora-scaled", adapter + ":1.0"]
    # Do not inherit LLAMA_ARG_* overrides or tokens from the caller.
    env = {k: os.environ[k] for k in ("HOME", "PATH", "LD_LIBRARY_PATH", "CUDA_VISIBLE_DEVICES",
                                      "CUDA_DEVICE_ORDER") if k in os.environ}
    env["LD_LIBRARY_PATH"] = str(SERVER.parent) + (":" + env["LD_LIBRARY_PATH"]
                                                   if env.get("LD_LIBRARY_PATH") else "")
    binaries = [SERVER, *sorted(SERVER.parent.glob("lib*.so"))]
    return {
        "arm": arm, "model_sha256": Q8_SHA, "adapter": adapter, "adapter_sha256": ADAPTER_SHA.get(arm),
        "verification_sha256": verification_sha, "worker_sha256": _sha(Path(__file__)),
        "binary_sha256": {p.name: _sha(p) for p in binaries}, "command": args, "environment": env,
    }


@contextmanager
def _locks():
    # flock operates on the shared open file description. The server inherits
    # the same descriptors so an interrupted parent cannot release them early.
    for _ in range(20):
        with ExitStack() as stack:
            fds = []
            for name in LOCKS:
                fd = os.open(name, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
                stack.callback(os.close, fd)
                rc = subprocess.run(["/usr/bin/flock", "-x", "-w", "30", str(fd)],
                                    pass_fds=(fd,), timeout=35).returncode
                if rc == 1:
                    break
                if rc != 0:
                    raise RuntimeError(f"flock failed on {name} with exit code {rc}")
                fds.append(fd)
            else:
                yield tuple(fds)
                return
    raise TimeoutError("GPU locks busy after 20 attempts")


class _Connection(http.client.HTTPConnection):
    def __init__(self, path, timeout):
        super().__init__("localhost", timeout=timeout)
        self.path = path

    def connect(self):
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.settimeout(self.timeout)
        self.sock.connect(self.path)


def _http(path, endpoint, payload=None, timeout=REQUEST_SECONDS):
    conn = _Connection(path, timeout)
    try:
        if payload is None:
            conn.request("GET", endpoint)
        else:
            conn.request("POST", endpoint, _json(payload), {"Content-Type": "application/json"})
        response = conn.getresponse()
        if endpoint == "/health" and response.status == 503:
            return None
        if response.status != 200:
            raise RuntimeError(f"llama-server {endpoint} returned HTTP {response.status}")
        return json.loads(response.read())
    finally:
        conn.close()


def _ready(proc, sock, config, log_path):
    deadline = time.monotonic() + 240
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"llama-server exited {proc.returncode}, see {log_path}")
        try:
            status = _http(sock, "/health", timeout=3)
            if status and status.get("status") == "ok":
                break
        except (FileNotFoundError, ConnectionError, TimeoutError):
            pass
        time.sleep(0.5)
    else:
        raise TimeoutError(f"llama-server failed to become ready, see {log_path}")
    props = _http(sock, "/props", timeout=15)
    if (props["total_slots"], props["default_generation_settings"]["n_ctx"]) != (SLOTS, CONTEXT):
        raise RuntimeError(f"Unexpected llama-server slot configuration, see {log_path}")
    if props["model_path"] != str(MODEL):
        raise RuntimeError("Unexpected loaded Q8 model")
    adapters = _http(sock, "/lora-adapters", timeout=15)
    actual = [(item["path"], item["scale"]) for item in adapters]
    expected = [(config["adapter"], 1.0)] if config["adapter"] else []
    if actual != expected:
        raise RuntimeError(f"Unexpected loaded adapters {actual!r}")


def _prompt(system, user):
    # Qwen3.5 GGUF tokenizer.chat_template, two text messages, thinking on.
    return (f"<|im_start|>system\n{system.strip()}<|im_end|>\n"
            f"<|im_start|>user\n{user.strip()}<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n")


class _Generate:
    def __init__(self, sock, config, directory, log_path):
        self.sock = sock
        self.config = config
        self.identity = _digest(config)
        self.directory = directory
        self.log_path = log_path

    def _complete(self, prompt, cap, temp, seed, policy, phase):
        payload = {
            "prompt": prompt, "n_predict": cap, "temperature": temp, "seed": seed,
            "top_p": 0.95 if temp else 1.0, "top_k": 0, "min_p": 0.0, "repeat_penalty": 1.0,
            "stop": ["<|im_end|>", "<|endoftext|>"], "cache_prompt": False, "stream": False,
        }
        key = _digest([self.identity, policy, phase, payload])
        path = self.directory / f"{key}.json"
        if path.exists():
            row = json.loads(path.read_bytes())
            result = row["result"]
            if row["key"] != key or row["sha256"] != _digest([key, result]):
                raise ValueError(f"Corrupted Q8 cache entry {path}")
            return result
        reply = _http(self.sock, "/completion", payload)
        text, count = reply["content"], reply["tokens_predicted"]
        if (reply["truncated"] or not reply["stop"] or reply["stop_type"] not in ("word", "eos", "limit")
                or not isinstance(text, str) or type(count) is not int or not 0 < count <= cap):
            raise RuntimeError(f"Incomplete or truncated Q8 generation, see {self.log_path}")
        result = [text, count]
        _write(path, {"key": key, "policy": policy, "phase": phase, "result": result,
                      "sha256": _digest([key, result]), "stop_type": reply["stop_type"]})
        return result

    def __call__(self, prompts, *, max_tokens, rf_toks, temp, seed):
        if (any(type(x) is not int for x in (max_tokens, rf_toks, seed))
                or not 0 <= rf_toks < max_tokens <= CONTEXT or not 0 <= seed < 2**32 - 1
                or type(temp) not in (int, float) or not math.isfinite(temp) or temp < 0):
            raise ValueError("Invalid Q8 sampling parameters")
        policy = dict(max_tokens=max_tokens, rf_toks=rf_toks, temp=temp, seed=seed)

        def one(pair):
            system, user = pair
            prompt = _prompt(system, user)
            text, count = self._complete(prompt, max_tokens - rf_toks, temp, seed, policy, "first")
            if rf_toks and "</think>" not in text:
                text = text.removesuffix("<|im_end|>").removesuffix("<|endoftext|>") + "\n</think>\n"
                if system.startswith("You are E_stem,"):
                    text += "FINAL_ANSWER: "
                answer, extra = self._complete(prompt + text, rf_toks, 0.0, seed, policy, "reserve")
                text += answer
                count += extra
            return text, count

        # Preserve input order even when short completions finish first.
        pool = ThreadPoolExecutor(max_workers=SLOTS)
        try:
            return list(pool.map(one, prompts))
        finally:
            pool.shutdown(wait=False, cancel_futures=True)


@contextmanager
def backend(arm, workdir):
    """Yield an ordered generate callback for one verified local Q8 arm."""
    config = _configuration(arm)
    directory = Path(workdir).resolve() / arm / _digest(config)
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    if directory.is_symlink() or directory.stat().st_mode & 0o077:
        raise PermissionError(f"Private Q8 cache directory required at {directory}")
    _write(directory / "config.json", config)
    with _locks() as fds, tempfile.TemporaryDirectory(prefix="omm-aa.", dir="/tmp") as tmp:
        sock = str(Path(tmp) / "llama.sock")
        with tempfile.NamedTemporaryFile(prefix="server-", suffix=".log", dir=directory,
                                         delete=False) as log:
            log_path = Path(log.name)
            # setpriv execs in place. The Popen handle belongs only to this server.
            proc = subprocess.Popen(
                ["/usr/bin/setpriv", "--pdeathsig=TERM", *config["command"], "--host", sock],
                cwd=directory, env=config["environment"], pass_fds=fds, start_new_session=True,
                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
            )
            try:
                _ready(proc, sock, config, log_path)
                yield _Generate(sock, config, directory, log_path)
            finally:
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=15)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait(timeout=15)
