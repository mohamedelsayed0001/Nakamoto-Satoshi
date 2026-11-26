# Kaggle kernel stub: plain FedAvg baseline (ViT-S student only, cross-entropy, no teacher) on State Farm,
# client-side clip + Gaussian noise, sigma = 1e-2. Trains, builds the round-30 victim gradient, then GradInversion S1 (exact loss) 20k on p002, p012.
import os
import subprocess

os.environ["FEDKD_ARGS"] = "--method fedavg --client_test_frac 0.2 --weight_decay 0.05 --defense gaussian --clip 4 --sigma 1e-2"
os.environ["FEDKD_BUDGET_HOURS"] = "5"
os.environ["BASELINE_DIR"] = "/kaggle/working/run"
os.environ["VICTIM_ARGS"] = "--defense gaussian --clip 100 --sigma 1e-2 --clients p002,p012"
os.environ["VICTIM_DIR"] = "/kaggle/working/victim"
os.environ["ATTACK_JOBS"] = "[[\"S1_full/p002\", \"p002\", \"--settings none --iterations 20000 --num_seeds 2 --alpha_tv 1 --alpha_noise 0 --log_every 1000 --track_psnr 1 --time_budget_hours 7\"], [\"S1_full/p012\", \"p012\", \"--settings none --iterations 20000 --num_seeds 2 --alpha_tv 1 --alpha_noise 0 --log_every 1000 --track_psnr 1 --time_budget_hours 7\"]]"
subprocess.run("rm -rf /tmp/repo && git clone --depth 1 https://github.com/mohamedelsayed0001/Nakamoto-Satoshi /tmp/repo",
               shell=True, check=True)
subprocess.run(["python", "/tmp/repo/fedkd_gia/kaggle/run_baseline.py"], check=True)
subprocess.run(["python", "/tmp/repo/fedkd_gia/kaggle/run_victim.py"], check=True)
subprocess.run(["python", "/tmp/repo/fedkd_gia/kaggle/run_attack.py"], check=True)
