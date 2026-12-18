"""CA2FL where it converges: 4 arms x 3 seeds, with the stress test's clock (the server's work is simulated time).

Arms: ca2fl (server cache, h recomputed from all caches), ca2fl_incremental_h (server cache, h updated
incrementally), ca2fl_client_cache (our variant), ca2fl_client_cache_lsa (our variant + LightSecAgg).

Experiments (settings files in this folder, seeds 1, 2, 3):
  c1_n100_conc20_alpha05    the main experiment 1 (100 clients, 20 at once): CA2FL's default K=5, server_rate 0.5
  c2_n500_conc100_alpha05   the stress test's S1 (500 clients, 100 at once): buffer_size and server_rate tuned by
                            the sweep below, because the default diverges there

Usage (from anywhere):
    python run_converging.py sweep          # tune (buffer_size, server_rate) for c2 on validation accuracy, seed 1
    python run_converging.py run [exp ...]  # all arms x seeds (c2 uses the parameters chosen by the sweep)
    python run_converging.py --smoke        # 20 simulated seconds of every arm on c1, into smoke/

Results: <exp>/raw/, <exp>/logs/, sweep/; make_converging_report.py builds the reports. Jobs run one at a time
(the server's real aggregation time drives the simulated clock).
"""
import argparse, json, multiprocessing as mp, os, sys, time
from pathlib import Path

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):   # the server is one CPU thread (as SA runs)
    os.environ.setdefault(v, "1")

HERE = Path(__file__).absolute().parent
sys.path.insert(0, str(HERE.parent / "ca2fl_secagg"))
EXPERIMENTS = ["c1_n100_conc20_alpha05", "c2_n500_conc100_alpha05"]
ARMS = ["ca2fl", "ca2fl_incremental_h", "ca2fl_client_cache", "ca2fl_client_cache_lsa"]
SWEEP_EXP = "c2_n500_conc100_alpha05"
# (buffer_size, server_rate): the default first; larger buffers and smaller steps both damp CA2FL's stale cache terms
SWEEP = [(5, 0.5), (5, 0.2), (5, 0.1), (10, 0.5), (10, 0.2), (20, 0.5), (20, 0.2)]


def settings_path(exp):
    return str(HERE / f"settings_{exp}.yaml")


def params_for(exp):
    f = HERE / exp / "params.json"
    if exp == SWEEP_EXP:
        if not f.exists():
            raise SystemExit(f"{f} missing: run the sweep first")
        return json.loads(f.read_text())
    return {}


def build(sim, name, params):
    from run_secagg import make_approach
    obj = make_approach(sim, name)
    return type(obj)(**params)                    # parameters become part of the run name (e.g. _buffer_size=10)


def worker(args):
    exp, name, seed, params, out, overrides = args
    out = Path(out)
    from run_secagg import load_simulator
    log = out / "logs" / f"{name}{''.join(f'_{k}={v}' for k, v in params.items())}_seed{seed}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with open(log, "w") as f:
        sys.stdout = sys.stderr = f
        try:
            import torch
            torch.set_num_threads(1)
            sim = load_simulator()
            sim["run"](build(sim, name, params), seeds=[seed], settings_file=settings_path(exp),
                       results_dir=out / "raw", overrides=overrides)
            status = "ok"
        except Exception as e:
            import traceback
            traceback.print_exc()
            status = f"FAILED: {e}"
    return exp, name, seed, params, status, time.time() - t0, str(log)


def done(sim, out, name, params, seed, exp):
    import pandas as pd
    run = name + "".join(f"_{k}={v}" for k, v in params.items())
    f = Path(out) / "raw" / f"{run}_seed{seed}_metrics.csv"
    if not f.exists():
        return False
    m = pd.read_csv(f)
    return bool(len(m)) and m.settings_id.iloc[-1] == sim["settings_id"](sim["load_settings"](settings_path(exp)))


def run_jobs(jobs):
    t0 = time.time()
    with mp.get_context("spawn").Pool(1, maxtasksperchild=1) as pool:       # one job at a time
        for n, (exp, name, seed, params, status, sec, log) in enumerate(pool.imap(worker, jobs), 1):
            print(f"[{time.strftime('%H:%M:%S')}] {n}/{len(jobs)} {exp} {name} {params} seed={seed} {status} "
                  f"({sec / 60:.1f} min, elapsed {(time.time() - t0) / 3600:.2f} h)", flush=True)
            if status != "ok":
                print(Path(log).read_text()[-3000:], flush=True)


def sweep(sim):
    """ca2fl_client_cache (the same global steps as ca2fl, and the cheapest to run) on c2, seed 1, every candidate;
    the best mean validation accuracy over the last 5 evaluations wins."""
    import pandas as pd
    out = HERE / "sweep"
    jobs = [(SWEEP_EXP, "ca2fl_client_cache", 1, dict(buffer_size=k, server_rate=r), str(out), None)
            for k, r in SWEEP if not done(sim, out, "ca2fl_client_cache", dict(buffer_size=k, server_rate=r), 1, SWEEP_EXP)]
    print(f"sweep: {len(jobs)} job(s) to run", flush=True)
    run_jobs(jobs)
    rows = []
    for k, r in SWEEP:
        m = pd.read_csv(out / "raw" / f"ca2fl_client_cache_buffer_size={k}_server_rate={r}_seed1_metrics.csv")
        rows.append(dict(buffer_size=k, server_rate=r, val_last5=100 * m.val_accuracy.tail(5).mean(),
                         test_final=100 * m.accuracy.iloc[-1], test_best=100 * m.accuracy.max(),
                         worst10_final=100 * m.worst10_client_acc.iloc[-1], loss_final=m.loss.iloc[-1],
                         updates=int(m.updates.iloc[-1]), versions=int(m.version.iloc[-1])))
    s = pd.DataFrame(rows).sort_values("val_last5", ascending=False)
    s.to_csv(out / "sweep_summary.csv", index=False, float_format="%.4g")
    print(s.to_string(index=False), flush=True)
    best = s.iloc[0]
    chosen = dict(buffer_size=int(best.buffer_size), server_rate=float(best.server_rate))
    (HERE / SWEEP_EXP).mkdir(exist_ok=True)
    (HERE / SWEEP_EXP / "params.json").write_text(json.dumps(chosen))
    print("chosen:", chosen, flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("command", nargs="?", default="run", choices=["sweep", "run"])
    p.add_argument("experiments", nargs="*", default=EXPERIMENTS)
    p.add_argument("--arms", nargs="+", default=ARMS)
    p.add_argument("--seeds", nargs="+", type=int, default=None)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    from run_secagg import load_simulator
    sim = load_simulator()
    S = sim["load_settings"](settings_path(EXPERIMENTS[0]))
    sim["load_data"](S, 1)                         # the dataset is there before the jobs start
    import torch
    print(f"torch {torch.__version__} | cuda {torch.cuda.is_available()} | gmpy2 {sim['HAVE_GMPY2']}", flush=True)
    if a.smoke:
        run_jobs([(EXPERIMENTS[0], n, 1, {}, str(HERE / "smoke"), {"max_time": 20}) for n in a.arms])
        return
    if a.command == "sweep":
        sweep(sim)
        return
    jobs = []
    for exp in a.experiments:
        params = params_for(exp)
        seeds = a.seeds or sim["load_settings"](settings_path(exp)).seeds
        todo = [(exp, n, s, params, str(HERE / exp), None) for s in seeds for n in a.arms
                if not done(sim, HERE / exp, n, params, s, exp)]
        print(f"{exp} {params}: {len(todo)} job(s) to run", flush=True)
        jobs += todo
    run_jobs(jobs)


if __name__ == "__main__":
    main()
