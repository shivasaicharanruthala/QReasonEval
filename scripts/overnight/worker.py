#!/usr/bin/env python
"""One of N workers sharing jobs.tsv. A job is claimed atomically (mkdir), waits for its deps,
runs, and leaves <state>/<id>.done or .failed. A job whose dep failed is marked .failed too.

  python worker.py --jobs jobs.tsv --state /workspace/queue --name w1
"""
import argparse, os, subprocess, time
from pathlib import Path

ENVS = {
    "main": "export HF_HUB_ENABLE_HF_TRANSFER=0; ",
    "qrm": "export HF_HUB_ENABLE_HF_TRANSFER=0; if [ -x /root/venvq/bin/python ]; then export PATH=/root/venvq/bin:$PATH; "
           "else . /workspace/venvs/qrm/bin/activate; fi; ",
}

ap = argparse.ArgumentParser()
ap.add_argument("--jobs", required=True); ap.add_argument("--state", required=True); ap.add_argument("--name", required=True)
a = ap.parse_args()
st = Path(a.state); (st / "locks").mkdir(parents=True, exist_ok=True); (st / "logs").mkdir(exist_ok=True)

def log(msg):
    with open(st / "status.log", "a") as f:
        f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} [{a.name}] {msg}\n")

for line in open(a.jobs):
    if not line.strip():
        continue
    jid, deps, env, cmd = line.rstrip("\n").split("\t", 3)
    try:
        os.mkdir(st / "locks" / jid)
    except FileExistsError:
        continue
    deps = [] if deps == "-" else [d for d in deps.split(",") if d]
    while True:
        if any((st / f"{d}.failed").exists() for d in deps):
            (st / f"{jid}.failed").write_text("dependency failed\n"); log(f"SKIP {jid} (dep failed)"); break
        if all((st / f"{d}.done").exists() for d in deps):
            log(f"START {jid}")
            t0 = time.time()
            with open(st / "logs" / f"{jid}.log", "w") as out:
                rc = subprocess.call(["bash", "-c", ENVS[env] + cmd], stdout=out, stderr=subprocess.STDOUT)
            dt = round((time.time() - t0) / 60, 1)
            (st / f"{jid}.{'done' if rc == 0 else 'failed'}").write_text(f"rc={rc} minutes={dt}\n")
            log(f"{'DONE' if rc == 0 else 'FAILED'} {jid} rc={rc} {dt} min")
            break
        time.sleep(20)
log("worker finished")
