"""Kaggle entry point: Scale-MIA (malicious server) vs our ViT-S student, both FL modes + defense sweep.

FEDKD_DATASET: statefarm | cifar100. Runs attacks/malicious/scalemia_run.py for mode in {fedsgd, fedkd}
with a fully trained decoder and the sigma sweep {0,1e-4,1e-3,1e-2}. Outputs: /kaggle/working/mal/<ds>/.
"""
import glob
import os
import subprocess
import sys

DATASET = os.environ.get("FEDKD_DATASET", "statefarm")
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def sh(cmd):
    print("+", cmd, flush=True)
    subprocess.run(cmd, shell=True, check=True)


sh("nvidia-smi")
sh("pip install -q 'timm>=1.0.9' scipy")

if DATASET == "cifar100":
    data_root, clip = "/tmp/cifar100", 2.0
else:
    data_root = os.path.dirname(glob.glob("/kaggle/input/**/driver_imgs_list.csv", recursive=True)[0])
    clip = 4.0
out = f"/kaggle/working/mal/{DATASET}"
os.chdir(REPO)
for mode in ("fedsgd", "fedkd"):
    args = [sys.executable, "attacks/malicious/scalemia_run.py",
            "--data_root", data_root, "--cache_dir", "/tmp/fedkd_cache", "--dataset", DATASET,
            "--mode", mode, "--out_dir", out,
            "--batch", "16", "--n_bins", "512", "--trials", "10",
            "--sigmas", "0,1e-4,1e-3,1e-2", "--clip", str(clip),
            "--aux_size", "10000", "--dec_steps", "4000", "--dec_batch", "64", "--dec_lr", "1e-3",
            "--local_epochs", "5" if DATASET == "statefarm" else "1", "--lr", "0.01"]
    print("\n==== Scale-MIA", DATASET, mode, "====", flush=True)
    subprocess.run(args, check=True)
