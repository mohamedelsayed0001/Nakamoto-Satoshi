"""Kaggle entry: Geminio via the real HFGradInv/breaching framework vs our ViT-S.

Clones HKU-TASR/Geminio (provides the breaching framework), installs hydra/kornia, and runs
attacks/malicious/geminio_breaching.py. Env GEMINIO_* tune the smoke vs real run:
  GEMINIO_BATCH (2), GEMINIO_ITERS (300), GEMINIO_SIGMA (0), GEMINIO_CLIP (0).
Output: /kaggle/working/mal/geminio_breaching/cifar100/.
"""
import os
import subprocess
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def sh(c):
    print("+", c, flush=True)
    subprocess.run(c, shell=True, check=True)


sh("nvidia-smi")
sh("pip install -q 'timm>=1.0.9' hydra-core kornia scipy")
sh("rm -rf /tmp/geminio && git clone --depth 1 https://github.com/HKU-TASR/Geminio /tmp/geminio")
os.environ["GEMINIO_DIR"] = "/tmp/geminio"

out = "/kaggle/working/mal/geminio_breaching/cifar100"
os.chdir(REPO)
args = [sys.executable, "attacks/malicious/geminio_breaching.py", "--dataset", "cifar100",
        "--batch", os.environ.get("GEMINIO_BATCH", "2"),
        "--iters", os.environ.get("GEMINIO_ITERS", "300"),
        "--sigma", os.environ.get("GEMINIO_SIGMA", "0"),
        "--clip", os.environ.get("GEMINIO_CLIP", "0"),
        "--out_dir", out]
print("\n==== Geminio/HFGradInv smoke ====", flush=True)
subprocess.run(args, check=True)
