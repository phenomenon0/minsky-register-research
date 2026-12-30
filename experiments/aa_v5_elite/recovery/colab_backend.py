"""Prepaid Colab transport for the separate BF16 replay.

Only prompts are sent for inference. The model output is data. The isolated
grader runs locally and withheld tests never go to the generation worker.
"""
from contextlib import contextmanager
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
import subprocess
import tempfile
import time
from remote_worker import file_sha256, ADAPTER_SHA256

HERE=Path(__file__).parent
CLI=[str(Path.home()/".local/bin/colab"),"--auth","adc"]
SESSION=os.environ.get("OMM_COLAB_SESSION","omm-aa-standard")
REMOTE="/content/omm"
DATA=Path("/mnt/storage/scratch-minsky-v2/aa_v5_exec_recover")
WORKER=HERE / "remote_worker.py"
REVISION="c202236235762e1c871ad0ccb60c8ee5ba337b9a"

def cached_generate(workdir, arm, revision, worker, fetch):
    """Share a greedy first pass across panels, including after resumption."""
    common={"arm":arm,"revision":revision,"worker":worker}
    def generate(queries,*,max_tokens,rf_toks,temp,seed):
        if not queries:
            return []
        params=dict(common,max_tokens=max_tokens,rf_toks=rf_toks,temp=temp,seed=seed)
        keys=[tuple(q) for q in queries]
        stored={}
        if temp==0:
            for dest in sorted(workdir.glob("response_*.json")):
                inp=dest.with_name(dest.name.replace("response_", "request_",1))
                if not inp.exists():
                    continue
                raw=inp.read_bytes()
                req=json.loads(raw)
                pairs=req.pop("queries")
                if req!=params:
                    continue
                digest=hashlib.sha256(raw).hexdigest()
                if dest.name!=f"response_{digest}.json":
                    raise ValueError("Mismatched BF16 request hash")
                response=json.loads(dest.read_bytes())
                if response['request_sha256']!=digest or response['arm']!=arm:
                    raise ValueError("Mismatched BF16 response")
                meta=response['metadata']
                if meta['worker_sha256']!=worker or meta['adapter_sha256']!=ADAPTER_SHA256.get(arm):
                    raise ValueError("Mismatched BF16 worker or adapter")
                for pair,(text,n) in zip(pairs,response['outputs'],strict=True):
                    answer=(text.removesuffix('<|im_end|>').removesuffix('<|endoftext|>'),n)
                    if stored.setdefault(tuple(pair),answer)!=answer:
                        raise ValueError("Inconsistent repeated greedy generation")
        missing=list(dict.fromkeys(key for key in keys if key not in stored))
        if missing:
            new=fetch(missing, max_tokens=max_tokens, rf_toks=rf_toks, temp=temp, seed=seed)
            stored.update(zip(missing,new,strict=True))
        return [stored[k] for k in keys]
    return generate

def cli(cmd,*args,code=None,timeout=180):
    if SESSION not in ("omm-aa-a100","omm-aa-standard","omm-recovery-g4","omm-aa-dec18"):
        raise ValueError("Expected recovery session")
    p=subprocess.run(CLI+[cmd,"-s",SESSION,*map(str,args)],input=code,text=True,capture_output=True,timeout=timeout)
    if p.returncode:
        if cmd=="download" and ("not found" in (p.stderr+p.stdout).lower() or "404" in p.stderr):
            raise FileNotFoundError(args[0])
        raise RuntimeError(f"Colab {cmd} failed ({p.returncode})")
    return p.stdout

def run(code):
    for delay in [0,5,15]:
        time.sleep(delay)
        try:
            return cli("exec","--timeout","100", code=code+"\n")
        except (RuntimeError,subprocess.TimeoutExpired):
            if delay==15: raise
def send(path,remote):
    cli("upload",path,REMOTE+"/"+remote)
def retrieve(remote,path):
    tmp=path.with_suffix(".partial")
    cli("download",REMOTE+"/"+remote,tmp)
    tmp.replace(path)

def stage(arm,workdir):
    if arm=="stock":
        return
    archive=DATA/f"adapter_E_exec_recover_{arm}.tar.gz"
    expected=ADAPTER_SHA256[arm]
    if file_sha256(archive)!=expected:
        raise ValueError("Unexpected local LoRA archive")
    if "ALREADY_VERIFIED" in run(f"""
from pathlib import Path
import hashlib
p=Path('{REMOTE}/{archive.name}')
if p.exists() and hashlib.sha256(p.read_bytes()).hexdigest()=='{expected}': print('ALREADY_VERIFIED')
"""):
        return
    size=8*2**20
    n=(archive.stat().st_size+size-1)//size
    def chunk(i):
        with archive.open("rb") as src:
            src.seek(i*size)
            data=src.read(size)
        for attempt in range(3):
            try:
                with tempfile.NamedTemporaryFile(dir=workdir) as t:
                    t.write(data)
                    t.flush()
                    send(t.name,f"{arm}.part{i:03d}")
                return
            except (RuntimeError,subprocess.TimeoutExpired):
                if attempt==2: raise
                time.sleep(3)
    with ThreadPoolExecutor(3) as pool:
        for i,_ in enumerate(pool.map(chunk,range(n))):
            if i%10==0: print(arm,i+1,'/',n,flush=True)
    out=run(f"""
from pathlib import Path
import hashlib
folder=Path('{REMOTE}')
pieces=[folder/f'{arm}.part{{i:03d}}' for i in range({n})]
a=folder/'{archive.name}'
with a.open('wb') as w:
    for piece in pieces: w.write(piece.read_bytes())
assert hashlib.sha256(a.read_bytes()).hexdigest()=='{expected}'
print('ASSEMBLED_OK')
""")
    if "ASSEMBLED_OK" not in out: raise RuntimeError("Failed adapter verification")

@contextmanager
def backend(arm,workdir):
    workdir=Path(workdir)/arm
    workdir.mkdir(parents=True,exist_ok=True,mode=0o700)
    stage(arm,workdir)
    digest=file_sha256(WORKER)
    send(WORKER,'remote_worker.py')
    out=run(f"""
from pathlib import Path
import hashlib, subprocess, time
root=Path('{REMOTE}')
assert (root/'installed').exists() and (root/'revision').exists()
assert hashlib.sha256((root/'remote_worker.py').read_bytes()).hexdigest()=='{digest}'
if 'omm_proc' in globals() and omm_proc.poll() is None:
    assert omm_arm=='{arm}'
else:
    omm_arm='{arm}'
    for f in ('ready_','error_','STOP_'):
        (root/(f+omm_arm+('' if f=='STOP_' else '.json'))).unlink(missing_ok=True)
    with (root/('worker_'+omm_arm+'.log')).open('ab') as log:
        omm_proc=subprocess.Popen([str(root/'venv/bin/python'),'-u','remote_worker.py','--arm',omm_arm,'--root',str(root)],stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,cwd=root)
print('RUNNING',omm_proc.pid,(root/'revision').read_text())
""")
    if 'RUNNING' not in out: raise RuntimeError("Remote startup failed")
    revision=out.split('RUNNING')[-1].split()[1]
    if revision!=REVISION:
        run(f"(root/'STOP_{arm}').touch()")
        raise ValueError("Unexpected remote Qwen snapshot")
    print('Remote arm',arm,'revision',revision,flush=True)
    def generate(queries,*,max_tokens,rf_toks,temp,seed):
        if not queries: return []
        data=dict(queries=queries,arm=arm,max_tokens=max_tokens,rf_toks=rf_toks,temp=temp,seed=seed, revision=revision, worker=digest)
        raw=json.dumps(data,sort_keys=True,ensure_ascii=False,allow_nan=False).encode()
        req=hashlib.sha256(raw).hexdigest()
        name=f"request_{req}.json"
        inp=workdir/name
        dest=workdir/f"response_{req}.json"
        if not dest.exists():
            inp.write_bytes(raw)
            send(inp,"pending_"+req)
            if "PUBLISHED" not in run(f"""
import hashlib
p=root/'pending_{req}'
final=root/'{name}'
if not final.exists():
    assert hashlib.sha256(p.read_bytes()).hexdigest()=='{req}'
    p.replace(final)
assert hashlib.sha256(final.read_bytes()).hexdigest()=='{req}'
print('PUBLISHED')
"""): raise RuntimeError("Request publishing failed")
            print(time.ctime(),arm,len(queries),'queries',req[:12],flush=True)
            # The Jupyter control socket can disconnect under load. Poll only
            # immutable, atomically-published artifacts, with bounded backoff.
            failures=0
            for tick in range(500):
                time.sleep(15)
                try:
                    retrieve(dest.name,dest)
                    break
                except FileNotFoundError:
                    failures=0
                    if tick%8==7:
                        try:
                            retrieve(f"error_{arm}.json",workdir/f"error_{arm}.json")
                        except FileNotFoundError:
                            print(time.ctime(),arm,req[:12],"pending",flush=True)
                        except (RuntimeError,subprocess.TimeoutExpired):
                            continue
                        else:
                            raise RuntimeError("Check the inference worker log")
                except (RuntimeError,subprocess.TimeoutExpired):
                    failures+=1
                    if failures>=5:
                        raise
            else: raise TimeoutError(req)
        response=json.loads(dest.read_bytes())
        meta=response['metadata']
        output=response['outputs']
        if (response['arm']!=arm or response['request_sha256']!=req or meta['worker_sha256']!=digest
            or meta['adapter_sha256']!=ADAPTER_SHA256.get(arm) or len(output)!=len(queries)):
            raise RuntimeError("Response identity mismatch")
        return [(text.removesuffix('<|im_end|>').removesuffix('<|endoftext|>'),n) for text,n in output]
    yield cached_generate(workdir,arm,revision,digest,generate)
    run(f"""
(root/'STOP_{arm}').touch()
omm_proc.wait(timeout=75)
""")
