"""Kaggle entry point: early-round gradient inversion (round-2 upload) for several training setups in one kernel.

EARLY_RUNS:    JSON list of [name, train_args, victim_args]. For each run: train EARLY_ROUNDS (default 1) round(s)
               with train.py, build the victim gradient from that state (victim.py), then drop the large checkpoints.
EARLY_CLIENTS: comma list of attacked clients (same batches as every round-30 attack: victim seed 0, same order).
EARLY_ATTACK:  GradInversion arguments shared by every job.
Results: /kaggle/working/early/<name>/{run,victim}, /kaggle/working/gi/<name>/<client>/
"""
import glob
import json
import os
import shlex
import shutil
import subprocess
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS = json.loads(os.environ["EARLY_RUNS"])
CLIENTS = os.environ["EARLY_CLIENTS"].split(",")
ROUNDS = os.environ.get("EARLY_ROUNDS", "1")
ATTACK = os.environ.get("EARLY_ATTACK", "--settings none --iterations 20000 --num_seeds 2 --alpha_tv 1 "
                        "--alpha_noise 0 --log_every 1000 --track_psnr 1 --time_budget_hours 11")


def sh(cmd):
    print("+", " ".join(cmd) if isinstance(cmd, list) else cmd, flush=True)
    subprocess.run(cmd, check=True, shell=isinstance(cmd, str), cwd=REPO)


sh("pip install -q 'timm>=1.0.9'")
_sf = glob.glob("/kaggle/input/**/driver_imgs_list.csv", recursive=True)
data_root = os.path.dirname(_sf[0]) if _sf else "/tmp/cifar100"
common = ["--data_root", data_root, "--cache_dir", "/tmp/fedkd_cache"]

jobs = []
for name, train_args, victim_args in RUNS:
    base = f"/kaggle/working/early/{name}"
    sh([sys.executable, "train.py", *common, "--out_dir", f"{base}/run", "--num_workers", "0", "--rounds", ROUNDS,
        *shlex.split(train_args)])
    sh([sys.executable, "attacks/victim.py", *common, "--baseline_dir", f"{base}/run", "--out_dir", f"{base}/victim",
        "--clients", ",".join(CLIENTS), *shlex.split(victim_args)])
    shutil.rmtree(f"{base}/run/ckpt", ignore_errors=True)  # private teachers: GBs, not needed after the victim step
    jobs += [[f"{name}/{c}", c, f"--victim_dir {base}/victim {ATTACK}"] for c in CLIENTS]

# The attack runner takes the victim dir from each job's own --victim_dir (argparse: last value wins).
env = dict(os.environ, ATTACK_JOBS=json.dumps(jobs), VICTIM_DIR=f"/kaggle/working/early/{RUNS[0][0]}/victim")
print("attack jobs:", jobs, flush=True)
subprocess.run([sys.executable, os.path.join(REPO, "kaggle", "run_attack.py")], check=True, env=env)
