"""Run CA2FL with client-side caches on the exp4 settings (the exp3 values) into exp4/raw/ and exp4/logs/.

    python exp4/run_exp4.py

Self-contained, so it works with any copy of this folder: it loads the project's simulator.ipynb (with the same
one-line GPU fix as ../run_experiments.py) and approaches/ca2fl_client_cache.ipynb. Skips the job if it is done.
"""
import os, sys, time
from pathlib import Path

HERE = Path(__file__).absolute().parent.parent                            # the experiment folder (exp4/..)
ROOT = next(p for p in HERE.parents if (p / "settings.yaml").exists())   # the project (simulator, approaches)
EXP, APPROACH, SEED = "exp4", "ca2fl_client_cache", 1
GPU_FIX = ("self.model = copy.deepcopy(net.state_dict())",
           "self.model = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}")


def main():
    import nbformat
    raw, log = HERE / EXP / "raw", HERE / EXP / "logs" / f"{APPROACH}_seed{SEED}.log"
    if (raw / f"{APPROACH}_seed{SEED}_metrics.csv").exists():
        print("already done:", raw / f"{APPROACH}_seed{SEED}_metrics.csv")
        return
    log.parent.mkdir(parents=True, exist_ok=True)
    os.chdir(ROOT)                                  # the simulator finds the project from the working folder
    ns = {"__name__": "simulator"}
    for cell in nbformat.read(ROOT / "simulator.ipynb", as_version=4).cells:
        if cell.cell_type == "code":
            exec(cell.source.replace(*GPU_FIX), ns)
    t0 = time.time()
    with open(log, "w") as out:
        sys.stdout = sys.stderr = out
        ns["run"](ns["load_approach"](APPROACH)(), seeds=[SEED], settings_file=str(HERE / f"settings_{EXP}.yaml"),
                  results_dir=raw)
    sys.stdout, sys.stderr = sys.__stdout__, sys.__stderr__
    print(open(log).read()[-2000:])
    print(f"done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
