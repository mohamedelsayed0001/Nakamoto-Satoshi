# Kaggle kernel: Geminio (malicious server, VLM-targeted GIA) vs our ViT-S student + sigma sweep.
import os
import subprocess

os.environ["FEDKD_DATASET"] = "statefarm"
subprocess.run("rm -rf /tmp/repo && git clone --depth 1 https://github.com/mohamedelsayed0001/Nakamoto-Satoshi /tmp/repo",
               shell=True, check=True)
subprocess.run(["python", "/tmp/repo/fedkd_gia/kaggle/run_geminio.py"], check=True)
