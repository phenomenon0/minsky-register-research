"""Start independent downloads and environment installation inside the assigned Colab."""
from pathlib import Path
import os, subprocess, sys, shutil
import importlib.metadata as md
# Match the V3 merge environment from the original session.
os.environ["USE_HUB_KERNELS"]="NO"
root = Path("/content/omm")
root.mkdir(mode=0o700, exist_ok=True)
print("available GiB",shutil.disk_usage(root).free//2**30)
print(subprocess.check_output(["nvidia-smi","--query-gpu=name,memory.total,driver_version","--format=csv"]).decode())
print(sys.version)
for p in ("torch","transformers","vllm","peft","huggingface-hub"):
    try: print(p,md.version(p))
    except md.PackageNotFoundError: print(p,"missing")
def start(label,argv):
    with (root / (label + ".log")).open("wb") as fout:
        p = subprocess.Popen(argv, cwd=root, stdout=fout, stderr=subprocess.STDOUT,
                            stdin=subprocess.DEVNULL, start_new_session=True)
        print(label, p.pid)
if not (root/"started").exists():
    start("fetch",[sys.executable,"-u","-c","""
from huggingface_hub import snapshot_download
from pathlib import Path
import os, json
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"]="1"
revision="c202236235762e1c871ad0ccb60c8ee5ba337b9a"
print(revision)
snapshot_download("Qwen/Qwen3.5-9B", revision=revision, local_dir="model", allow_patterns=["*.json","*.jinja","*.safetensors","tokenizer*","*.txt"],max_workers=6)
assert list(Path('model').glob("*.safetensors"))
Path('revision').write_text(revision)
print('FETCHED')
"""])
    start("deps",["bash","-ec", """
python -m venv --without-pip /content/omm/venv
if ! command -v uv > /dev/null; then python -m pip install -q uv; fi
uv pip install --python /content/omm/venv/bin/python 'vllm==0.35.0' 'transformers==5.25.1' 'peft==0.22.0' 'accelerate==1.16.0' 'safetensors'
/content/omm/venv/bin/python -c 'import vllm, torch, transformers, peft; print(torch.__version__,vllm.__version__,torch.cuda.is_available()); assert torch.cuda.is_available()'
touch /content/omm/installed
"""])
    (root/"started").touch()
