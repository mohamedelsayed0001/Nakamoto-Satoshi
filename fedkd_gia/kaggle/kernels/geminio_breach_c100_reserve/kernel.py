# Kaggle kernel: Geminio arm - CLIP-crafted head ("Any human faces?") + HFGradInv vs our ViT-S, CIFAR-100, B=16.
import os
import subprocess
os.environ["GEMINIO_QUERY"] = "Any human faces?"
os.environ["GEMINIO_BATCH"] = "16"
os.environ["GEMINIO_ITERS"] = "24000"
os.environ["GEMINIO_SIGMA"] = "0"
subprocess.run("rm -rf /tmp/repo && git clone --depth 1 https://github.com/mohamedelsayed0001/Nakamoto-Satoshi /tmp/repo",
               shell=True, check=True)
subprocess.run(["python", "/tmp/repo/fedkd_gia/kaggle/run_geminio_breaching.py"], check=True)
