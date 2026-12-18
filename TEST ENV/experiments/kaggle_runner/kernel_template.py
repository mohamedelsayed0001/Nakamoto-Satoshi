# Kaggle batch kernel made by make_kernel.py: clone the branch, run the job, pack the new result files.
# Everything written to /kaggle/working is the kernel's output (downloaded with `kaggle kernels output`).
import os, subprocess, sys, time
BRANCH, JOB = "__BRANCH__", r"""__JOB__"""
REPO, OUT = "/kaggle/temp/repo", "/kaggle/working"
os.makedirs("/kaggle/temp", exist_ok=True)


def sh(cmd, cwd=None):
    print(f"$ {cmd}", flush=True)
    r = subprocess.run(cmd, shell=True, cwd=cwd)
    print(f"[exit {r.returncode}] {time.strftime('%H:%M:%S')}", flush=True)
    return r.returncode


sh(f"git clone -q --depth 1 -b {BRANCH} https://github.com/mohamedelsayed0001/Nakamoto-Satoshi.git {REPO}")
sh("pip -q install gmpy2 nbformat pyyaml")
sh("nvidia-smi -L; nproc; free -g; python -c 'import torch; print(torch.__version__, torch.cuda.is_available())'")
sh(f"git -C {REPO} log --oneline -1")
code = sh(JOB, cwd=f"{REPO}/TEST ENV")
# new files only (results, logs, reports): never the data set
sh(f"git -C {REPO} ls-files --others --exclude-standard -- 'TEST ENV' > /kaggle/temp/new.txt; wc -l /kaggle/temp/new.txt")
sh(f"tar czf {OUT}/results.tar.gz -C {REPO} -T /kaggle/temp/new.txt && ls -l {OUT}")
print("JOB EXIT", code, flush=True)
