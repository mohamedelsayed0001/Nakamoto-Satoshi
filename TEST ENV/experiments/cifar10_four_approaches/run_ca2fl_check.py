"""Check why CA2FL degrades in exp3_alpha01_conc50 (50 clients training at once).

Runs CA2FL variants on the exp3 settings, in parallel, into this folder (the original exp3 results are not touched):

  ca2fl_server_rate=0.2   -> exp3_ca2fl_check/raw/   smaller global step (0.5 was chosen at 20 concurrent clients)
  ca2fl_stale             -> exp3_ca2fl_check/raw/   server_rate 0.5, each delta scaled by 1 / sqrt(1 + staleness)
  ca2fl                   -> exp3_ca2fl_rerun/raw/   unchanged CA2FL (server_rate 0.5): does the collapse reproduce?

Usage (from this folder):  python run_ca2fl_check.py [variant ...]      (default: the two check variants)
"""
import copy, multiprocessing as mp, sys, time

from run_experiments import HERE, load_simulator, settings_path

EXP = "exp3_alpha01_conc50"
FOLDER = {"ca2fl_server_rate=0.2": "exp3_ca2fl_check", "ca2fl_stale": "exp3_ca2fl_check", "ca2fl": "exp3_ca2fl_rerun"}


def make(sim, variant):
    CA2FL = sim["load_approach"]("ca2fl")
    if variant == "ca2fl":
        return CA2FL()
    if variant == "ca2fl_server_rate=0.2":
        return CA2FL(server_rate=0.2)

    class CA2FLStale(CA2FL):
        name = "ca2fl_stale"
        label = "CA2FL K=5, staleness-scaled deltas"
        power = 0.5               # delta scaled by 1 / (1 + staleness) ^ power, as in FedBuff

        def on_update(self, server, update):
            s = 1.0 / (1.0 + update.staleness) ** self.power
            scaled = copy.copy(update)
            scaled._delta = {k: v * s if v.is_floating_point() else v for k, v in update.delta.items()}
            CA2FL.on_update(self, server, scaled)

    return CA2FLStale()


def worker(variant):
    folder = HERE / FOLDER[variant]
    (folder / "logs").mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with open(folder / "logs" / f"{variant}.log", "w") as log:
        sys.stdout = sys.stderr = log
        try:
            sim = load_simulator(threads=1)
            sim["run"](make(sim, variant), settings_file=settings_path(EXP), results_dir=folder / "raw")
            status = "ok"
        except Exception as e:
            import traceback
            traceback.print_exc()
            status = f"FAILED: {e}"
    return variant, status, time.time() - t0


if __name__ == "__main__":
    variants = sys.argv[1:] or ["ca2fl_server_rate=0.2", "ca2fl_stale"]
    print(f"running {', '.join(variants)} on {EXP}", flush=True)
    with mp.get_context("spawn").Pool(len(variants)) as pool:
        for variant, status, sec in pool.imap_unordered(worker, variants):
            print(f"[{time.strftime('%H:%M:%S')}] {variant} {status} ({sec / 60:.1f} min)", flush=True)
