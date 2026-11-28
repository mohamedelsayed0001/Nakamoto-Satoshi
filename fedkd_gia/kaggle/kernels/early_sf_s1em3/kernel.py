# Kaggle kernel stub: early-round attack on State Farm, sigma = 1e-3. For FedAvg and for FedKD
# without hidden-state loss: train 1 round, build the round-2 upload of p002,p012 (same batches as every attack), then
# GradInversion S1 20k iterations.
import json
import os
import subprocess

os.environ["EARLY_RUNS"] = json.dumps([["fedavg", "--method fedavg --client_test_frac 0.2 --weight_decay 0.05 --defense gaussian --clip 4 --sigma 1e-3", "--defense gaussian --clip 100 --sigma 1e-3"], ["fedkd_nohid", "--client_test_frac 0.2 --teacher_trainable_blocks 2 --teacher_lr 1e-5 --weight_decay 0.05 --hid_weight 0 --defense gaussian --clip 4 --sigma 1e-3", "--defense gaussian --clip 100 --sigma 1e-3"]])
os.environ["EARLY_CLIENTS"] = "p002,p012"
subprocess.run("rm -rf /tmp/repo && git clone --depth 1 https://github.com/mohamedelsayed0001/Nakamoto-Satoshi /tmp/repo",
               shell=True, check=True)
subprocess.run(["python", "/tmp/repo/fedkd_gia/kaggle/run_early.py"], check=True)
