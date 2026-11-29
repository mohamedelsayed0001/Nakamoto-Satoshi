# Kaggle kernel stub: seed repeat (44) of fedavg on State Farm with client-side clip + Gaussian noise, sigma = 1e-2.
import os
import subprocess

os.environ["FEDKD_ARGS"] = "--method fedavg --client_test_frac 0.2 --weight_decay 0.05 --defense gaussian --clip 4 --sigma 1e-2 --seed 44"
subprocess.run("rm -rf /tmp/repo && git clone --depth 1 https://github.com/mohamedelsayed0001/Nakamoto-Satoshi /tmp/repo",
               shell=True, check=True)
subprocess.run(["python", "/tmp/repo/fedkd_gia/kaggle/run_baseline.py"], check=True)
