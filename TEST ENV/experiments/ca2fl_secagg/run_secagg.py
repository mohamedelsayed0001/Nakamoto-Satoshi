"""Run the CA2FL secure-aggregation experiment: each stress-test experiment x six approaches, one job at a time.

Approaches (run names):
  ca2fl                        original CA2FL, server-side cache, no SA         (stress-test reference, rerun here)
  ca2fl_client_cache           CA2FL with client-side caches, no SA             (stress-test reference, rerun here)
  ca2fl_client_cache_lsa       client-side caches + LightSecAgg (BASecAgg)
  ca2fl_client_cache_buffalo   client-side caches + Buffalo
  ca2fl_lsa                    server-side cache + LightSecAgg (masked caches, users keep shares of latest masks)
  ca2fl_buffalo                server-side cache + Buffalo (encrypted caches, assistants keep latest key shares)

The settings are the stress test's own files (../ca2fl_stress_test/settings_<experiment>.yaml), unchanged, so the
results carry the same settings fingerprint as the reference results. The server's work is part of the simulated
clock exactly as in the stress test (../ca2fl_stress_test/stress_mixins.py); secagg_mixins.py adds the SA work.

Usage:
    python run_secagg.py                                  # all experiments, all approaches
    python run_secagg.py s1_n500_conc100_alpha05 --approaches ca2fl_lsa
    python run_secagg.py --smoke                          # 30 simulated seconds of S1, into smoke/
"""
import argparse, multiprocessing as mp, os, subprocess, sys, time
from pathlib import Path

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):   # the server is one CPU thread
    os.environ.setdefault(v, "1")

HERE = Path(__file__).absolute().parent
STRESS = HERE.parent / "ca2fl_stress_test"
ROOT = next(p for p in HERE.parents if (p / "settings.yaml").exists())
EXPERIMENTS = ["s1_n500_conc100_alpha05", "s2_n1000_conc200_alpha03", "s3_n500_conc250_alpha01"]
APPROACHES = ["ca2fl", "ca2fl_client_cache", "ca2fl_client_cache_lsa", "ca2fl_client_cache_buffalo",
              "ca2fl_lsa", "ca2fl_buffalo"]
LABELS = {"ca2fl_client_cache_lsa": "CA2FL client cache + LightSecAgg",
          "ca2fl_client_cache_buffalo": "CA2FL client cache + Buffalo",
          "ca2fl_lsa": "CA2FL server cache + LightSecAgg", "ca2fl_buffalo": "CA2FL server cache + Buffalo"}
GPU_FIX = ("self.model = copy.deepcopy(net.state_dict())",
           "self.model = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}")


def load_simulator():
    import nbformat
    os.chdir(ROOT)
    ns = {"__name__": "simulator"}
    for cell in nbformat.read(ROOT / "simulator.ipynb", as_version=4).cells:
        if cell.cell_type == "code":
            exec(cell.source.replace(*GPU_FIX), ns)
    exec((STRESS / "stress_mixins.py").read_text(), ns)
    exec((HERE / "secagg_mixins.py").read_text(encoding="utf-8"), ns)
    return ns


def make_approach(sim, name):
    if name in ("ca2fl", "ca2fl_incremental_h", "ca2fl_client_cache"):     # exactly as in the stress test
        base = sim["load_approach"](name)
        extra = {"server_mixins": (sim["QueuedServer"], *base.server_mixins),
                 "client_mixins": (sim["TimedClient"], *base.client_mixins, sim["BaseTimer"]),
                 "buffer_for_metrics_only": name == "ca2fl_client_cache"}
        return type(base.__name__ + "Stress", (base,), extra)()
    client_cache = name.startswith("ca2fl_client_cache")
    base = sim["load_approach"]("ca2fl_client_cache" if client_cache else "ca2fl")
    secure = sim["CA2FLClientCacheSecure" if client_cache else "CA2FLServerCacheSecure"]
    cmix = (sim["SecAggClient"], *base.client_mixins) if client_cache else (sim["SecAggDeltaClient"],)
    extra = {"name": name, "label": LABELS[name], "protocol": "lsa" if name.endswith("_lsa") else "buffalo",
             "server_mixins": (sim["SecQueuedServer"], sim["QueuedServer"], *base.server_mixins),
             "client_mixins": (sim["TimedClient"], *cmix, sim["BaseTimer"])}
    return type(name, (secure, base), extra)()


# accuracy check: the main CIFAR-10 experiment 1 (100 clients, 20 at once), where CA2FL converges
EXTRA = {"exp1_alpha05_conc20": HERE.parent / "cifar10_four_approaches" / "settings_exp1_alpha05_conc20.yaml"}


def settings_path(exp):
    return str(EXTRA.get(exp, STRESS / f"settings_{exp}.yaml"))


def job_done(sim, exp, approach, seed):
    import pandas as pd
    f = HERE / exp / "raw" / f"{approach}_seed{seed}_metrics.csv"
    if not f.exists():
        return False
    m = pd.read_csv(f)
    return bool(len(m)) and m.settings_id.iloc[-1] == sim["settings_id"](sim["load_settings"](settings_path(exp)))


def worker(args):
    exp, approach, seed, smoke = args
    out = HERE / ("smoke" if smoke else exp)
    log = out / "logs" / f"{approach}_seed{seed}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with open(log, "w") as f:
        sys.stdout = sys.stderr = f
        try:
            import torch
            torch.set_num_threads(1)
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
    p.add_argument("--no-report", action="store_true")
    a = p.parse_args()
    exps = a.experiments[:1] if a.smoke else a.experiments

    sim = load_simulator()
    S = sim["load_settings"](settings_path(exps[0]))
    sim["load_data"](S, S.seeds[0])
    import torch
    print(f"torch {torch.__version__} | cuda {torch.cuda.is_available()} | gmpy2 {sim['HAVE_GMPY2']}", flush=True)

    jobs = []
    for exp in exps:
        seeds = sim["load_settings"](settings_path(exp)).seeds
        todo = [(exp, ap, s, a.smoke) for ap in a.approaches for s in seeds
                if a.smoke or not job_done(sim, exp, ap, s)]
        print(f"{exp}: {len(todo)} job(s) to run", flush=True)
        jobs += todo

    t0 = time.time()
    with mp.get_context("spawn").Pool(1, maxtasksperchild=1) as pool:       # one job at a time
        for n, (exp, approach, seed, status, sec) in enumerate(pool.imap(worker, jobs), 1):
            print(f"[{time.strftime('%H:%M:%S')}] {n}/{len(jobs)} {exp} {approach} seed={seed} {status} "
                  f"({sec / 60:.1f} min, elapsed {(time.time() - t0) / 3600:.2f} h)", flush=True)
            if status != "ok":
                log = HERE / ("smoke" if a.smoke else exp) / "logs" / f"{approach}_seed{seed}.log"
                print(log.read_text()[-3000:], flush=True)
            elif not a.smoke:
                summary(HERE / exp, approach)

    if a.smoke:
        for ap in a.approaches:
            summary(HERE / "smoke", ap)
        return
    if not a.no_report:
        r = subprocess.run([sys.executable, str(HERE / "make_secagg_report.py")], capture_output=True, text=True)
        print(r.stdout[-4000:] + r.stderr[-4000:], flush=True)


def summary(folder, ap):
    import pandas as pd
    try:
        m = pd.read_csv(folder / "raw" / f"{ap}_seed1_metrics.csv")
        u = pd.read_csv(folder / "raw" / f"{ap}_seed1_updates.csv")
    except FileNotFoundError:
        print(f"{ap}: no results", flush=True)
        return
    last = m.iloc[-1]
    agg = u[u.aggregated]
    extra = ""
    if "sa_mismatch_total" in m:
        extra = (f" mismatch={int(last.sa_mismatch_total)}/{int(last.sa_recoveries_total)} "
                 f"wait_ms={1000 * agg.sa_wait_seconds.mean():.1f} decode_ms={1000 * agg.sa_decode_seconds.mean():.1f} "
                 f"client_bench_ms={1000 * last.sa_client_bench_seconds:.1f} clipped={int(u.sa_clipped.sum())}")
    print(f"  {ap:28s} acc={100 * last.accuracy:.2f} updates={int(last.updates)} aggs={int(last.aggregations)} "
          f"agg_ms={1000 * agg.server_real_seconds.mean():.2f} busy={100 * last.server_utilisation:.1f}% "
          f"queue_peak={int(last.queue_peak)} server_mb={m.server_state_mb.max():.1f} h_err={last.h_error:.2e} "
          f"wall={last.wall_total_seconds:.0f}s{extra}", flush=True)


if __name__ == "__main__":
    main()
