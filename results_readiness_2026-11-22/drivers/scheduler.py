"""Dispatch readiness-audit jobs across free GPUs. One job per GPU.

jobs.json: [{"name": str, "cmd": [argv...], "out": dir, "env": {k: v}}, ...]
Each job's stdout+stderr goes to <out>/log.txt; seed/config/commit go to
<out>/run_meta.txt. GPUs are taken from --gpus (default 1-7; GPU 0 belongs to
another user's process).

    python scheduler.py --jobs jobs.json [--gpus 1 2 3 4 5 6 7]
"""
from __future__ import annotations

import argparse, json, os, subprocess, time

BASE_ENV = {
    "NANO_INDEX": "/home/bsada1/babymedgemma/data/index_transfer.json",
    "NANO_FEATS": "/home/bsada1/babymedgemma/cache/transfer_feats.pt",
    "NANO_POOLED": "/home/bsada1/babymedgemma/cache/transfer_pooled.pt",
    "NANO_GEMMA_TOK": "1", "NANO_MAXLEN": "20",
    "NANO_EVAL_SPLIT": "val", "NANO_EVAL_MAX": "2000",
    "NANO_EVAL_EVERY": "500", "NANO_PATIENCE": "12",
    "PYTHONUNBUFFERED": "1", "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2",
}


def commit():
    return subprocess.run(["git", "-C", "/home/bsada1/babymedgemma", "rev-parse", "HEAD"],
                          capture_output=True, text=True).stdout.strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--gpus", nargs="+", type=int, default=[1, 2, 3, 4, 5, 6, 7])
    a = ap.parse_args()
    jobs = json.load(open(a.jobs))
    sha = commit()
    free = list(a.gpus)
    queue = list(jobs)
    running = {}
    t0 = time.time()
    done = failed = 0
    total = len(jobs)
    while queue or running:
        while queue and free:
            gpu = free.pop(0)
            job = queue.pop(0)
            out = job["out"]
            os.makedirs(out, exist_ok=True)
            env = dict(os.environ, **BASE_ENV, **job.get("env", {}),
                       CUDA_VISIBLE_DEVICES=str(gpu))
            with open(os.path.join(out, "run_meta.txt"), "w") as f:
                f.write(f"commit: {sha}\ngpu: {gpu}\nenv: {job.get('env', {})}\n"
                        f"cmd: {' '.join(job['cmd'])}\nstart: {time.strftime('%FT%T')}\n")
            logf = open(os.path.join(out, "log.txt"), "w")
            p = subprocess.Popen(job["cmd"], cwd="/home/bsada1/babymedgemma",
                                 env=env, stdout=logf, stderr=subprocess.STDOUT)
            running[p.pid] = (job, gpu, p, logf, time.time())
        time.sleep(5)
        for pid in list(running):
            job, gpu, p, logf, ts = running[pid]
            if p.poll() is not None:
                logf.close()
                free.append(gpu)
                del running[pid]
                ok = p.returncode == 0
                with open(os.path.join(job["out"], "run_meta.txt"), "a") as f:
                    f.write(f"end: {time.strftime('%FT%T')}\nexit_code: {p.returncode}\n"
                            f"duration_s: {time.time()-ts:.0f}\n")
                done += 1
                failed += 0 if ok else 1
                print(f"[{done}/{total}] {'ok ' if ok else 'FAIL'} {job['name']} "
                      f"gpu{gpu} {time.time()-ts:.0f}s (total {time.time()-t0:.0f}s)", flush=True)
    print(f"[scheduler done] {total} jobs, {failed} failed, {(time.time()-t0)/3600:.2f}h", flush=True)


if __name__ == "__main__":
    main()
