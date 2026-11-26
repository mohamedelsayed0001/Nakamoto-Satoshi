# Kaggle kernel stub: plain FedAvg baseline (ViT-S student only, cross-entropy, no teacher) on CIFAR-100,
# client-side clip + Gaussian noise, sigma = 1e-4. Trains, builds the round-30 victim gradient, then GradInversion S1 (exact loss) 20k on c01, c02.
import os
import subprocess

os.environ["FEDKD_DATASET"] = "cifar100"
os.environ["FEDKD_ARGS"] = "--method fedavg --split iid --num_clients 30 --local_epochs 1 --rounds 30 --weight_decay 0.05 --defense gaussian --clip 2 --sigma 1e-4"
os.environ["FEDKD_BUDGET_HOURS"] = "5"
os.environ["BASELINE_DIR"] = "/kaggle/working/run"
os.environ["VICTIM_ARGS"] = "--defense gaussian --clip 40 --sigma 1e-4 --clients c01,c02"
os.environ["VICTIM_DIR"] = "/kaggle/working/victim"
os.environ["ATTACK_JOBS"] = "[[\"S1_full/c01\", \"c01\", \"--settings none --iterations 20000 --num_seeds 2 --alpha_tv 1 --alpha_noise 0 --log_every 1000 --track_psnr 1 --time_budget_hours 7\"], [\"S1_full/c02\", \"c02\", \"--settings none --iterations 20000 --num_seeds 2 --alpha_tv 1 --alpha_noise 0 --log_every 1000 --track_psnr 1 --time_budget_hours 7\"]]"
subprocess.run("rm -rf /tmp/repo && git clone --depth 1 https://github.com/mohamedelsayed0001/Nakamoto-Satoshi /tmp/repo",
               shell=True, check=True)
subprocess.run(["python", "/tmp/repo/fedkd_gia/kaggle/run_baseline.py"], check=True)
subprocess.run(["python", "/tmp/repo/fedkd_gia/kaggle/run_victim.py"], check=True)
subprocess.run(["python", "/tmp/repo/fedkd_gia/kaggle/run_attack.py"], check=True)
