# Kaggle kernel stub: FedKD without hidden-state loss, ORACLE teacher (one ViT-B trained centrally on all clients'
# training data, then frozen in every client), CIFAR-100, noise 1e-3.
import os
import subprocess

os.environ["FEDKD_DATASET"] = "cifar100"
os.environ["FEDKD_ARGS"] = "--split iid --num_clients 30 --local_epochs 1 --teacher_lr 1e-5 --weight_decay 0.05 --teacher_trainable_blocks 2 --hid_weight 0 --defense gaussian --clip 2 --sigma 1e-3"
os.environ["FEDKD_CENTRAL_ARGS"] = "--split iid --num_clients 30 --epochs 3"
subprocess.run("rm -rf /tmp/repo && git clone --depth 1 https://github.com/mohamedelsayed0001/Nakamoto-Satoshi /tmp/repo",
               shell=True, check=True)
subprocess.run(["python", "/tmp/repo/fedkd_gia/kaggle/run_baseline.py"], check=True)
