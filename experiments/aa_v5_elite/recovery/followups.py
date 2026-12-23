"""Run the locked offline checks serially after the existing execution queue."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

HERE=Path(__file__).resolve().parent
OUT=HERE/'results'/'q8'
def run(*args):
    print(time.ctime(), *map(str,args),flush=True)
    subprocess.run([sys.executable, '-B',*map(str,args)],cwd=HERE,check=True)

def main():
    os.umask(0o077)
    deadline=time.monotonic()+6*3600
    while not all((OUT/f"{arm}_execution.json").is_file() for arm in ("stock","v3","v1")):
        if time.monotonic()>deadline:
            sys.exit("Execution queue has not completed. Inspect it before continuing.")
        time.sleep(10)
    subprocess.run(["sha256sum","-c","PUBLIC_SCOPE.sha256","WORKERS.sha256"],cwd=HERE,check=True)
    run('summarize.py','q8')
    run('omniscience_public/generate.py','--arms','stock','v3')
    probe=HERE/'results'/'rollback-01'
    if not probe.exists():
        try:
            run('rollback/run.py','--run','--output',probe)
        except subprocess.CalledProcessError as exc:
            print('Separate physical state check needs inspection',exc.returncode,flush=True)
    run('evaluate.py','--backend','q8','--arms','v3','stock','--tests','retention')
    run('profile_outputs.py')
    run('summarize.py','q8')
    if json.loads((OUT/'summary.json').read_bytes())['pending']:
        sys.exit("Missing execution or retention outcomes")

if __name__=="__main__":
    main()
