# Kaggle kernel stub: FedKD without hidden-state loss (--hid_weight 0) on State Farm, client-side clip + Gaussian
# noise on every released student update, sigma = 1e-3 (same clip as the FedKD and FedAvg sweeps).
import os
import subprocess

os.environ["FEDKD_ARGS"] = "--client_test_frac 0.2 --teacher_trainable_blocks 2 --teacher_lr 1e-5 --weight_decay 0.05 --hid_weight 0 --defense gaussian --clip 4 --sigma 1e-3"
subprocess.run("rm -rf /tmp/repo && git clone --depth 1 https://github.com/mohamedelsayed0001/Nakamoto-Satoshi /tmp/repo",
               shell=True, check=True)
subprocess.run(["python", "/tmp/repo/fedkd_gia/kaggle/run_baseline.py"], check=True)
