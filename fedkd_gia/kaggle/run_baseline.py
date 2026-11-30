"""Kaggle entry point (run from a clone of the repo by kernels/*/kernel.py): finds the
competition data, runs/resumes FedKD training.

Resume: if this kernel's own previous output (attached as a kernel source) contains a run with
state.json, training continues from it. Outputs go to /kaggle/working/run.
"""
import glob
import os
import subprocess
import sys

MODE = os.environ.get("FEDKD_MODE", "full")  # "bench" = short speed test, "full" = baseline run
DATASET = os.environ.get("FEDKD_DATASET", "statefarm")  # "statefarm" or "cifar100"
EXTRA = os.environ.get("FEDKD_ARGS", "").split()
BUDGET_HOURS = os.environ.get("FEDKD_BUDGET_HOURS", "11.2")


def sh(cmd):
    print("+", cmd, flush=True)
    subprocess.run(cmd, shell=True, check=True)


sh("nvidia-smi")
sh("pip install -q 'timm>=1.0.9'")

# VRAM/utilization of every GPU once a minute, interleaved with the training log.
subprocess.Popen("nvidia-smi --query-gpu=timestamp,index,memory.used,memory.total,utilization.gpu "
                 "--format=csv,noheader -l 60 | sed -u 's/^/VRAM /'", shell=True)

if DATASET == "cifar100":
    data_root = "/tmp/cifar100"  # downloaded by torchvision inside prepare_cache
else:
    data_root = os.path.dirname(glob.glob("/kaggle/input/**/driver_imgs_list.csv", recursive=True)[0])
prev = [os.path.dirname(p) for p in glob.glob("/kaggle/input/**/run/state.json", recursive=True)]
print("data_root:", data_root, "| previous runs:", prev, flush=True)

args = [
    sys.executable, "train.py",
    "--data_root", data_root,
    "--cache_dir", "/tmp/fedkd_cache",
    "--out_dir", "/kaggle/working/run",
    "--num_workers", "0",  # Python 3.13 Kaggle images: forked DataLoader workers fail next to filelock
    "--time_budget_hours", BUDGET_HOURS,
]
args += EXTRA
if prev:
    args += ["--resume_from", prev[0]]
if MODE == "bench":
    args += ["--rounds", "1", "--max_clients", "4", "--local_epochs", "1", "--max_steps", "60", "--max_eval", "64"]

os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# Optional oracle teacher: train one ViT-B centrally on all clients' training data first, then start every
# client's (frozen) teacher from it. FEDKD_CENTRAL_ARGS: extra train_central.py arguments (split, epochs, ...).
central = os.environ.get("FEDKD_CENTRAL_ARGS")
if central is not None:
    teacher_path = "/kaggle/working/central_teacher/teacher.pt"
    subprocess.run([sys.executable, "train_central.py", "--data_root", data_root, "--cache_dir", "/tmp/fedkd_cache",
                    "--out", teacher_path, *central.split()], check=True)
    args += ["--teacher_init", teacher_path, "--freeze_teacher", "1"]
subprocess.run(args, check=True)
