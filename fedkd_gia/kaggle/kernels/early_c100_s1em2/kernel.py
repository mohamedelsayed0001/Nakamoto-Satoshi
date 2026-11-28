# Kaggle kernel stub: early-round attack on CIFAR-100, sigma = 1e-2. For FedAvg and for FedKD
# without hidden-state loss: train 1 round, build the round-2 upload of c01,c02 (same batches as every attack), then
# GradInversion S1 20k iterations.
import json
import os
import subprocess

os.environ["EARLY_RUNS"] = json.dumps([["fedavg", "--method fedavg --split iid --num_clients 30 --local_epochs 1 --weight_decay 0.05 --defense gaussian --clip 2 --sigma 1e-2", "--defense gaussian --clip 40 --sigma 1e-2"], ["fedkd_nohid", "--split iid --num_clients 30 --local_epochs 1 --teacher_lr 1e-5 --weight_decay 0.05 --teacher_trainable_blocks 2 --hid_weight 0 --defense gaussian --clip 2 --sigma 1e-2", "--defense gaussian --clip 40 --sigma 1e-2"]])
os.environ["EARLY_CLIENTS"] = "c01,c02"
subprocess.run("rm -rf /tmp/repo && git clone --depth 1 https://github.com/mohamedelsayed0001/Nakamoto-Satoshi /tmp/repo",
               shell=True, check=True)
subprocess.run(["python", "/tmp/repo/fedkd_gia/kaggle/run_early.py"], check=True)
