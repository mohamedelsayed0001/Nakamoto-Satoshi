# Scale-MIA with a stronger, longer-trained decoder (deep, 150 epochs, 10k aux) vs our ViT-S, State Farm.
import os, subprocess
os.environ["FEDKD_DATASET"] = "statefarm"
os.environ["SCALEMIA_DECODER"] = "deep"
os.environ["SCALEMIA_DEC_EPOCHS"] = "150"
os.environ["SCALEMIA_AUX"] = "10000"
subprocess.run("rm -rf /tmp/repo && git clone --depth 1 https://github.com/mohamedelsayed0001/Nakamoto-Satoshi /tmp/repo",
               shell=True, check=True)
subprocess.run(["python", "/tmp/repo/fedkd_gia/kaggle/run_scalemia.py"], check=True)
