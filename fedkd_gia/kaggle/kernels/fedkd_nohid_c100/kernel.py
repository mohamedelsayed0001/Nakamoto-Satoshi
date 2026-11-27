# Kaggle kernel stub: FedKD ablation on CIFAR-100 v3 (frozen teacher) WITHOUT the hidden-state/attention loss
# (--hid_weight 0: student loss = CE_s + KL_s / (CE_t + CE_s)); everything else as the frozen-teacher baseline.
import os
import subprocess

os.environ["FEDKD_DATASET"] = "cifar100"
os.environ["FEDKD_ARGS"] = "--split iid --num_clients 30 --local_epochs 1 --rounds 30 --teacher_lr 1e-5 --weight_decay 0.05 --teacher_trainable_blocks 2 --hid_weight 0"
subprocess.run("rm -rf /tmp/repo && git clone --depth 1 https://github.com/mohamedelsayed0001/Nakamoto-Satoshi /tmp/repo",
               shell=True, check=True)
subprocess.run(["python", "/tmp/repo/fedkd_gia/kaggle/run_baseline.py"], check=True)
