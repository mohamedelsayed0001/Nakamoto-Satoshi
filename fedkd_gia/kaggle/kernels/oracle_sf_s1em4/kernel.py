# Kaggle kernel stub: FedKD without hidden-state loss, ORACLE teacher (one ViT-B trained centrally on all clients'
# training data, then frozen in every client), State Farm, noise 1e-4.
import os
import subprocess

os.environ["FEDKD_ARGS"] = "--client_test_frac 0.2 --teacher_trainable_blocks 2 --teacher_lr 1e-5 --weight_decay 0.05 --hid_weight 0 --defense gaussian --clip 4 --sigma 1e-4"
os.environ["FEDKD_CENTRAL_ARGS"] = "--split driver --client_test_frac 0.2 --epochs 3"
subprocess.run("rm -rf /tmp/repo && git clone --depth 1 https://github.com/mohamedelsayed0001/Nakamoto-Satoshi /tmp/repo",
               shell=True, check=True)
subprocess.run(["python", "/tmp/repo/fedkd_gia/kaggle/run_baseline.py"], check=True)
