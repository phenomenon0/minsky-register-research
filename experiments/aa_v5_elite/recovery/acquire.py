"""Try the paid-up Colab pool, one runtime at a time. No GCP or Modal path."""
from pathlib import Path
import os, subprocess, sys, time
CLI = [str(Path.home()/".local/bin/colab"),"--auth","adc"]
session="omm-aa-standard"
env = dict(os.environ,COLAB_CLI_ASSIGN_RETRIES="0")
def call(*args):
    p = subprocess.run(CLI+list(args), capture_output=True, text=True, env=env)
    print(time.ctime(), " ".join(args), p.returncode, flush=True)
    return p.returncode,p.stdout+p.stderr
def idle():
    rc, status = call("sessions")
    return not rc and "No active sessions" in status
def acquire():
    if not idle():
        sys.exit("An assignment already exists or status was uncertain")
    for number, gpu in enumerate(["A100","H100","G4","A100","G4","H100","A100","G4","A100"]):
        if number:
            time.sleep(55)
        if not idle():
            sys.exit("Check assignments before retrying")
        rc,out = call("new","--session",session,"--gpu",gpu)
        if not rc:
            print("Allocated",gpu,flush=True)
            rc,out = call("exec","--session",session,"-f",str(Path(__file__).with_name("bootstrap_colab.py")))
            print(out[:1100],flush=True)
            return rc
        if not ("503" in out or "502" in out):
            print("No additional allocation after unexpected response",out[:300],flush=True)
            return 1
        print("Capacity unavailable",gpu,flush=True)
    return 1
if __name__ == "__main__":
    sys.exit(acquire())
