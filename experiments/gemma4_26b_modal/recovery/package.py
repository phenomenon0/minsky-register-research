"""Build a fixed-content zipapp in scratch. No model, evaluation inputs or auth data."""

import ast
import hashlib
import json
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
OUT = Path("/tmp/omm-gemma-recovery-20261218/train_only.pyz")
PINS = {
    "data/gemma4_26b_exec_train.json": "6e0b547b919874e0f7909fcacbc2855ea217ff754048014344408c2df6806b2b",
    "colab_26b_killgate.py": "6bf1974f10193fc972186953d6e78efd110cc5a51220a1a590e6348ee3866dcb",
    "gemma4_26b_lora_utils.py": "2d8e6d07f74fddb1831c2f7507f41d489634cb7b07eb2087664719b43b778ace",
    "../gemma4_minsky/gemma4_pass2_mechanisms.py": "1db0be24dfe1395709ce36e3098b9f2a04c71302eb156f209fff4146d0c79b94",
}


def selected(source, names):
    nodes = [node for node in ast.parse(source).body if getattr(node, "name", "") in names]
    if len(nodes) != len(names):
        raise ValueError("Training helper missing")
    return "\n\n".join(ast.get_source_segment(source, node) for node in nodes) + "\n"


def build():
    data = {}
    for name, pin in PINS.items():
        raw = (BASE / name).read_bytes()
        if hashlib.sha256(raw).hexdigest() != pin:
            raise ValueError(f"Source changed: {name}")
        data[name] = raw.decode()
    # Include only the helper declarations needed by SFT. In particular, drop
    # the legacy sys.path mutation, external cache imports and live decoders.
    utils = data["gemma4_26b_lora_utils.py"]
    helpers = (
        utils[utils.index("from __future__ import annotations"):utils.index("THIS_DIR =")]
        + "\nimport time\n"
        + selected(data["../gemma4_minsky/gemma4_pass2_mechanisms.py"],
                   {"BoundedFrameRouterBias", "certify_router_stability"})
        + selected(data["colab_26b_killgate.py"], {"_select_best_experts_impl"})
        + utils[utils.index("MASKED_ROLES ="):utils.index("def get_gemma4_eos_ids")]
        + utils[utils.index("def encode_segmented_example"):utils.index("def load_router_bias_into_module")]
        + utils[utils.index("def _fnv64_bytes"):utils.index("# 7. Unified Strict-Budget")]
    )
    members = {
        "__main__.py": (HERE / "train_only.py").read_bytes(),
        "training_helpers.py": helpers.encode(),
        "train.json": data["data/gemma4_26b_exec_train.json"].encode(),
        "sources.json": json.dumps(PINS, sort_keys=True).encode(),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(OUT, "w") as archive:
        for name, content in members.items():
            if name.endswith(".py"):
                compile(content, name, "exec")
            archive.writestr(zipfile.ZipInfo(name), content, zipfile.ZIP_DEFLATED, compresslevel=9)
    print(hashlib.sha256(OUT.read_bytes()).hexdigest(), OUT)
    return OUT


if __name__ == "__main__":
    build()
