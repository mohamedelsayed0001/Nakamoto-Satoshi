"""Kaggle entry point: Geminio (malicious server, VLM-targeted GIA) vs our ViT-S student + defense sweep.

FEDKD_DATASET: statefarm | cifar100. Runs attacks/malicious/geminio_run.py with a dataset-appropriate
natural-language query. Hyperparameters are read from env so the same kernel can do a quick pilot first
(validate the inversion reconstructs on real data + GPU, measure timing) and then a fuller sweep:
  GEMINIO_ITERS  (default 800)   gradient-inversion Adam steps per reconstruction
  GEMINIO_TRIALS (default 2)     victim batches per sigma
  GEMINIO_SIGMAS (default 0,1e-2)
  GEMINIO_BATCH  (default 8)
Output: /kaggle/working/mal/geminio/<ds>/.
"""
import glob
import os
import subprocess
import sys

DATASET = os.environ.get("FEDKD_DATASET", "cifar100")
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def sh(cmd):
    print("+", cmd, flush=True)
    subprocess.run(cmd, shell=True, check=True)


sh("nvidia-smi")
sh("pip install -q 'timm>=1.0.9' 'transformers>=4.38' scipy")

# Fast CLIP self-check BEFORE the heavy cache build, so a CLIP API break fails in ~10 min, not ~25.
sys.path.insert(0, os.path.join(REPO, "attacks", "malicious"))
import torch  # noqa: E402
from geminio_run import clip_text, clip_images  # noqa: E402
_dev = "cuda" if torch.cuda.is_available() else "cpu"
_t = clip_text("a vehicle", _dev)
_i = clip_images(torch.rand(2, 3, 32, 32).to(_dev), _dev)
print(f"CLIP self-check ok: text {tuple(_t.shape)} image {tuple(_i.shape)} "
      f"sim {(_i @ _t.t()).flatten().tolist()}", flush=True)

if DATASET == "cifar100":
    data_root, clip, query = "/tmp/cifar100", 2.0, "a vehicle"
else:
    data_root = os.path.dirname(glob.glob("/kaggle/input/**/driver_imgs_list.csv", recursive=True)[0])
    clip, query = 4.0, "a person using a phone"

out = f"/kaggle/working/mal/geminio/{DATASET}"
os.chdir(REPO)
args = [sys.executable, "attacks/malicious/geminio_run.py",
        "--data_root", data_root, "--cache_dir", "/tmp/fedkd_cache", "--dataset", DATASET,
        "--query", query, "--out_dir", out, "--clip", str(clip),
        "--batch", os.environ.get("GEMINIO_BATCH", "8"),
        "--trials", os.environ.get("GEMINIO_TRIALS", "2"),
        "--sigmas", os.environ.get("GEMINIO_SIGMAS", "0,1e-2"),
        "--iters", os.environ.get("GEMINIO_ITERS", "800"),
        "--aux_size", "2000", "--craft_epochs", "3", "--craft_batch", "32",
        "--tv", "1e-2", "--inv_lr", "0.1"]
print("\n==== Geminio", DATASET, "query=", query, "====", flush=True)
subprocess.run(args, check=True)
