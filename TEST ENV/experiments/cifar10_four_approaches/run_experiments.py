"""Run this folder's experiments (settings files) x approaches x seeds in parallel processes.

Each job is one approach, one seed, one settings file, run with the project's simulator.ipynb.
Everything stays in this folder:
  <experiment>/raw/    per-seed metrics and updates CSVs
  <experiment>/logs/   one log per job
A job whose CSV already exists with the same settings is skipped, so restarting continues where it stopped
and never redoes finished work. When every job of an experiment is done, make_report.py builds its report.

An approach is a notebook name, optionally with parameters: "fedasync:rho=0.005" runs
FedAsync(rho=0.005), saved as fedasync_rho=0.005 (the run name the simulator gives a variant).

Usage (from this folder):
    python run_experiments.py exp1_alpha05_conc20 exp2_alpha01_conc20 --parallel 4
    python run_experiments.py exp1_alpha05_conc20 --approaches ca2fl_client_cache fedasync:rho=0.005
"""
import argparse, multiprocessing as mp, os, subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).absolute().parent                                   # this experiment folder
ROOT = next(p for p in HERE.parents if (p / "settings.yaml").exists())   # the project (simulator, approaches)
APPROACHES = ["sync_fedavg", "fedasync:rho=0.005", "fedbuff", "ca2fl", "ca2fl_client_cache"]

# GPU fix: simulator.ipynb up to commit 697a988 kept the server model on the GPU while client updates are on
# the CPU, so async approaches failed on CUDA. Applied here when an older simulator.ipynb is loaded (e.g. on Colab).
# On CPU the result is identical.
GPU_FIX = ("self.model = copy.deepcopy(net.state_dict())",
           "self.model = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}")


def make_approach(sim, spec):
    """'fedasync:rho=0.005,alpha=0.6' -> FedAsync(rho=0.005, alpha=0.6). Values are read as YAML (numbers, booleans)."""
    import yaml
    name, _, params = spec.partition(":")
    kwargs = {k: yaml.safe_load(v) for k, v in (p.split("=", 1) for p in params.split(",") if p)}
    return sim["load_approach"](name)(**kwargs)


def settings_path(exp):
    return str(HERE / f"settings_{exp}.yaml")


def raw_dir(exp):
    return HERE / exp / "raw"


def load_simulator(threads=None):
    import nbformat, torch
    if threads:
        torch.set_num_threads(threads)
    os.chdir(ROOT)                                  # the simulator finds the project from the working folder
    ns = {"__name__": "simulator"}
    for cell in nbformat.read(ROOT / "simulator.ipynb", as_version=4).cells:
        if cell.cell_type == "code":
            exec(cell.source.replace(*GPU_FIX), ns)
    return ns


def job_done(sim, exp, approach, seed):
    import pandas as pd
    f = raw_dir(exp) / f"{make_approach(sim, approach).run_name()}_seed{seed}_metrics.csv"
    if not f.exists():
        return False
    m = pd.read_csv(f)                              # run() writes the CSVs only once a job has finished
    return bool(len(m)) and m.settings_id.iloc[-1] == sim["settings_id"](sim["load_settings"](settings_path(exp)))


def worker(args):
    exp, approach, seed, threads = args
    log = HERE / exp / "logs" / f"{approach.replace(':', '_').replace(',', '_')}_seed{seed}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with open(log, "w") as out:
        sys.stdout = sys.stderr = out
        try:
            sim = load_simulator(threads)
            sim["run"](make_approach(sim, approach), seeds=[seed], settings_file=settings_path(exp),
                       results_dir=raw_dir(exp))
            status = "ok"
        except Exception as e:
            import traceback
            traceback.print_exc()
            status = f"FAILED: {e}"
    return exp, approach, seed, status, time.time() - t0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("experiments", nargs="+")
    p.add_argument("--approaches", nargs="+", default=APPROACHES)
    p.add_argument("--parallel", type=int, default=4)
    a = p.parse_args()
    threads = max(1, (os.cpu_count() or 1) // a.parallel)

    sim = load_simulator()
    # download the dataset and set the clock once, before any worker starts
    S = sim["load_settings"](settings_path(a.experiments[0]))
    data = sim["load_data"](S, S.seeds[0])
    sim["set_clock"](S, data.shape, sim["torch"].device("cpu"))
    print(f"seconds_per_batch: {S.measured_seconds_per_batch:.4f}", flush=True)
    del data

    jobs, left = [], {}
    for exp in a.experiments:
        seeds = sim["load_settings"](settings_path(exp)).seeds
        todo = [(exp, ap, s, threads) for ap in a.approaches for s in seeds if not job_done(sim, exp, ap, s)]
        print(f"{exp}: {len(todo)} job(s) to run, {len(a.approaches) * len(seeds) - len(todo)} already done", flush=True)
        jobs += todo
        left[exp] = len(todo)

    def report(exp):
        print(f"[{time.strftime('%H:%M:%S')}] {exp}: all jobs done, building its report", flush=True)
        r = subprocess.run([sys.executable, str(HERE / "make_report.py"), exp], cwd=ROOT, capture_output=True, text=True)
        print(r.stdout[-2000:] + r.stderr[-2000:], flush=True)

    for exp in [e for e in a.experiments if left[e] == 0]:
        report(exp)
    t0 = time.time()
    with mp.get_context("spawn").Pool(a.parallel, maxtasksperchild=1) as pool:
        for n, (exp, approach, seed, status, sec) in enumerate(pool.imap_unordered(worker, jobs), 1):
            print(f"[{time.strftime('%H:%M:%S')}] {n}/{len(jobs)} {exp} {approach} seed={seed} {status} "
                  f"({sec / 60:.1f} min, elapsed {(time.time() - t0) / 3600:.2f} h)", flush=True)
            left[exp] -= 1
            if left[exp] == 0:
                report(exp)


if __name__ == "__main__":
    main()
