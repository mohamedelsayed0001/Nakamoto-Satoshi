"""Run the CA2FL stress test: each experiment (settings file) x {ca2fl, ca2fl_incremental_h, ca2fl_client_cache},
one job at a time.

Each job runs the project's simulator.ipynb with the approach from approaches/<name>.ipynb, plus the stress-test
mixins of stress_mixins.py (the server's work is part of the simulated clock; extra metrics). Results:
  <experiment>/raw/    per-seed metrics and updates CSVs
  <experiment>/logs/   one log per job
(under --out DIR instead of this folder when given, e.g. --out kaggle for the three-arm rerun on Kaggle).
A job whose CSV already exists with the same settings is skipped. When all jobs are done, make_stress_report.py
builds the reports.

Jobs run ONE AT A TIME on purpose: the server's aggregation time is measured in real seconds and drives the
simulated clock, so two jobs sharing the CPU would slow each other down and distort the comparison.

Usage (from anywhere):
    python run_stress.py                       # all three experiments
    python run_stress.py s1_n500_conc100_alpha05
    python run_stress.py --smoke               # 30 simulated seconds of each, into smoke/ (checks the setup)
    python run_stress.py --out kaggle          # all three arms, results under kaggle/<experiment>/
"""
import argparse, multiprocessing as mp, os, subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).absolute().parent
ROOT = next(p for p in HERE.parents if (p / "settings.yaml").exists())
EXPERIMENTS = ["s1_n500_conc100_alpha05", "s2_n1000_conc200_alpha03", "s3_n500_conc250_alpha01"]
APPROACHES = ["ca2fl", "ca2fl_incremental_h", "ca2fl_client_cache"]
OUT = HERE                      # results root, set by --out

# simulator.ipynb keeps the server model where the network lives; on a GPU the client updates are on the CPU.
GPU_FIX = ("self.model = copy.deepcopy(net.state_dict())",
           "self.model = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}")


def load_simulator():
    import nbformat
    os.chdir(ROOT)
    ns = {"__name__": "simulator"}
    for cell in nbformat.read(ROOT / "simulator.ipynb", as_version=4).cells:
        if cell.cell_type == "code":
            exec(cell.source.replace(*GPU_FIX), ns)
    exec((HERE / "stress_mixins.py").read_text(), ns)
    return ns


def make_approach(sim, name):
    """The approach exactly as in its notebook, with the stress-test server and client mixins added."""
    base = sim["load_approach"](name)
    extra = {"server_mixins": (sim["QueuedServer"], *base.server_mixins),
             "client_mixins": (sim["TimedClient"], *base.client_mixins, sim["BaseTimer"]),
             # the client-cache variant keeps its buffer only so the simulator can log the updates
             "buffer_for_metrics_only": name == "ca2fl_client_cache"}
    return type(base.__name__ + "Stress", (base,), extra)()


def settings_path(exp):
    return str(HERE / f"settings_{exp}.yaml")


def job_done(sim, exp, approach, seed):
    import pandas as pd
    f = OUT / exp / "raw" / f"{approach}_seed{seed}_metrics.csv"
    if not f.exists():
        return False
    m = pd.read_csv(f)
    return bool(len(m)) and m.settings_id.iloc[-1] == sim["settings_id"](sim["load_settings"](settings_path(exp)))


def worker(args):
    exp, approach, seed, smoke, root = args
    out = Path(root) / ("smoke" if smoke else exp)
    log = out / "logs" / f"{approach}_seed{seed}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with open(log, "w") as f:
        sys.stdout = sys.stderr = f
        try:
            sim = load_simulator()
            sim["run"](make_approach(sim, approach), seeds=[seed], settings_file=settings_path(exp),
                       results_dir=out / "raw", overrides={"max_time": 30} if smoke else None)
            status = "ok"
        except Exception as e:
            import traceback
            traceback.print_exc()
            status = f"FAILED: {e}"
    return exp, approach, seed, status, time.time() - t0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("experiments", nargs="*", default=EXPERIMENTS)
    p.add_argument("--approaches", nargs="+", default=APPROACHES)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--out", default=None, help="results root (default: this folder)")
    a = p.parse_args()
    global OUT
    OUT = (HERE / a.out) if a.out else HERE
    exps = a.experiments[-1:] if a.smoke else a.experiments

    sim = load_simulator()
    S = sim["load_settings"](settings_path(exps[0]))
    sim["load_data"](S, S.seeds[0])                 # makes sure the dataset is there before the jobs start
    import torch
    print(f"torch {torch.__version__} | cuda {torch.cuda.is_available()} | CPU threads {torch.get_num_threads()}",
          flush=True)

    jobs = []
    for exp in exps:
        seeds = sim["load_settings"](settings_path(exp)).seeds
        todo = [(exp, ap, s, a.smoke, str(OUT)) for ap in a.approaches for s in seeds
                if a.smoke or not job_done(sim, exp, ap, s)]
        print(f"{exp}: {len(todo)} job(s) to run", flush=True)
        jobs += todo

    t0 = time.time()
    with mp.get_context("spawn").Pool(1, maxtasksperchild=1) as pool:       # one job at a time (see above)
        for n, (exp, approach, seed, status, sec) in enumerate(pool.imap(worker, jobs), 1):
            print(f"[{time.strftime('%H:%M:%S')}] {n}/{len(jobs)} {exp} {approach} seed={seed} {status} "
                  f"({sec / 60:.1f} min, elapsed {(time.time() - t0) / 3600:.2f} h)", flush=True)
            if status != "ok":
                log = OUT / ("smoke" if a.smoke else exp) / "logs" / f"{approach}_seed{seed}.log"
                print(log.read_text()[-3000:], flush=True)

    if a.smoke:
        import pandas as pd
        for ap in a.approaches:
            m = pd.read_csv(OUT / "smoke" / "raw" / f"{ap}_seed1_metrics.csv")
            u = pd.read_csv(OUT / "smoke" / "raw" / f"{ap}_seed1_updates.csv")
            last = m.iloc[-1]
            print(f"{ap:22s} updates={int(last.updates)} aggregations={int(last.aggregations)} "
                  f"server_mb={last.server_state_mb:.1f} client_cache_mb={last.client_cache_total_mb:.1f} "
                  f"agg_ms={1000 * u[u.aggregated].server_real_seconds.mean():.2f} "
                  f"queue_peak={int(last.queue_peak)} h_error={last.h_error:.2e} wall={last.wall_total_seconds:.0f}s")
        return
    r = subprocess.run([sys.executable, str(HERE / "make_stress_report.py"), "--root", str(OUT), *exps], capture_output=True, text=True)
    print(r.stdout[-4000:] + r.stderr[-4000:], flush=True)


if __name__ == "__main__":
    main()
