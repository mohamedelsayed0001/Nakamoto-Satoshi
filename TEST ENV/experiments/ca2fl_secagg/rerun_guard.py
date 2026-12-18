"""Rerun the two S2 Buffalo arms with the client-side non-finite guard, into s2_n1000_conc200_alpha03_guard/.

Question: do Buffalo's exactness failures in S2 (299 and 355 recoveries before the guard) disappear when no client
can upload a non-finite update? Same settings and seed as the original runs; only the guard differs.
Usage: python rerun_guard.py [--approaches ...]
"""
import argparse, multiprocessing as mp, os, sys, time
from pathlib import Path

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")
HERE = Path(__file__).absolute().parent
sys.path.insert(0, str(HERE))
EXP = "s2_n1000_conc200_alpha03"
OUT = HERE / f"{EXP}_guard"


def worker(approach):
    from run_secagg import load_simulator, make_approach, settings_path
    log = OUT / "logs" / f"{approach}_seed1.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with open(log, "w") as f:
        sys.stdout = sys.stderr = f
        try:
            import torch
            torch.set_num_threads(1)
            sim = load_simulator()
            sim["run"](make_approach(sim, approach), seeds=[1], settings_file=settings_path(EXP), results_dir=OUT / "raw")
            status = "ok"
        except Exception as e:
            import traceback
            traceback.print_exc()
            status = f"FAILED: {e}"
    return approach, status, time.time() - t0


def summary():
    import pandas as pd
    rows = []
    for f in sorted((OUT / "raw").glob("*_metrics.csv")):
        M, U = pd.read_csv(f), pd.read_csv(str(f).replace("_metrics", "_updates"))
        before = HERE / EXP / "raw" / f.name
        B = pd.read_csv(before) if before.exists() else None
        rows.append(dict(run=M.run.iloc[-1], updates=len(U), recoveries=int(M.sa_recoveries_total.iloc[-1]),
                         mismatches=int(M.sa_mismatch_total.iloc[-1]), nonfinite_replaced=int(U.sa_nonfinite.sum()),
                         nan_train_loss=int(U.train_loss.isna().sum()), clipped_uploads=int((U.sa_clipped > 0).sum()),
                         h_error=M.h_error.iloc[-1], final_acc=100 * M.accuracy.iloc[-1],
                         mismatches_before=None if B is None else int(B.sa_mismatch_total.iloc[-1]),
                         recoveries_before=None if B is None else int(B.sa_recoveries_total.iloc[-1])))
    s = pd.DataFrame(rows)
    s.to_csv(OUT / "guard_summary.csv", index=False, float_format="%.6g")
    print(s.to_string(index=False), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--approaches", nargs="+", default=["ca2fl_buffalo", "ca2fl_client_cache_buffalo"])
    a = p.parse_args()
    from run_secagg import load_simulator, settings_path
    sim = load_simulator()
    sim["load_data"](sim["load_settings"](settings_path(EXP)), 1)
    with mp.get_context("spawn").Pool(1, maxtasksperchild=1) as pool:       # one job at a time
        for name, status, sec in pool.imap(worker, a.approaches):
            print(f"[{time.strftime('%H:%M:%S')}] {name} {status} ({sec / 60:.1f} min)", flush=True)
    summary()
