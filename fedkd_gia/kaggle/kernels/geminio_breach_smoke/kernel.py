# Kaggle kernel: Geminio via real HFGradInv/breaching vs our ViT-S (smoke: validate stack + timing).
import subprocess
subprocess.run("rm -rf /tmp/repo && git clone --depth 1 https://github.com/mohamedelsayed0001/Nakamoto-Satoshi /tmp/repo",
               shell=True, check=True)
subprocess.run(["python", "/tmp/repo/fedkd_gia/kaggle/run_geminio_breaching.py"], check=True)
