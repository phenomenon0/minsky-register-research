"""Load local tokenizer metadata only. See README for the gguf-py import path."""

import hashlib
import json
from pathlib import Path

from gguf import GGUFReader
from jinja2.sandbox import ImmutableSandboxedEnvironment
import tokenizers

from contract import EOS, require

BASE = Path("/mnt/storage/models/qwen35-9b-base")
GGUF = Path.home() / ".cache/omm-aa-dec18/Qwen3.5-9B-Q8_0.gguf"


def load():
    config = json.loads((BASE / "tokenizer_config.json").read_bytes())
    tokenizer_file = BASE / "tokenizer.json"
    tok = tokenizers.Tokenizer.from_file(str(tokenizer_file))
    for sid, spec in sorted(config["added_tokens_decoder"].items(), key=lambda item: int(item[0])):
        if tok.token_to_id(spec["content"]) is None:
            add = tok.add_special_tokens if spec["special"] else tok.add_tokens
            add([tokenizers.AddedToken(**spec)])
        require(tok.token_to_id(spec["content"]) == int(sid), "Added token mismatch")
    # Memory-map read-only and access metadata fields only. No tensor is evaluated.
    reader = GGUFReader(GGUF, "r")
    tokens = reader.get_field("tokenizer.ggml.tokens")
    require(tok.get_vocab_size() == 248077 and len(tokens.data) == 248320, "Incompatible vocabulary")
    for i in range(len(tokens.data)):
        require(tokens.contents(i) == (tok.id_to_token(i) or f"[PAD{i}]"), "Vocabulary mismatch")
    merges = json.loads(tokenizer_file.read_bytes())["model"]["merges"]
    require(merges == reader.get_field("tokenizer.ggml.merges").contents(), "BPE merges differ")
    require(reader.get_field("tokenizer.ggml.pre").contents() == "qwen35"
            and reader.get_field("tokenizer.ggml.eos_token_id").contents() == tok.token_to_id("<|im_end|>") == EOS,
            "Wrong instruction tokenizer")
    text = reader.get_field("tokenizer.chat_template").contents()
    template_sha = hashlib.sha256(text.encode()).hexdigest()
    require(template_sha == "7f0e529032c25183bcd66c7f238da2d377f43be754a94e2725a58c4e16d2ed67",
            "Unknown instruction template")
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
    env.filters["tojson"] = lambda value: json.dumps(value, ensure_ascii=False)
    stats = {"tokenizers": tokenizers.__version__, "vocabulary": tok.get_vocab_size(),
             "merges": len(merges), "instruct_eos": EOS, "template_sha256": template_sha,
             "files_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                              for p in (tokenizer_file, BASE / "tokenizer_config.json")}}
    return tok, env.from_string(text), stats
