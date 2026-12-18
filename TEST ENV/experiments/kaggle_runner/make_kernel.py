"""Make (and push) a Kaggle batch kernel that runs one shell job on this branch with a GPU.

    python make_kernel.py <slug> "<shell command run from TEST ENV>" [--push]

The kernel folder is written to kaggle_out/<slug>/ in the repository root (ignored by git). Needs the Kaggle CLI and
~/.kaggle/kaggle.json (or KAGGLE_USERNAME / KAGGLE_KEY). Results come back with
    kaggle kernels output <user>/<slug> -p kaggle_out/<slug>/output
as results.tar.gz (the new files of the run, paths relative to the repository root).
"""
import json, os, subprocess, sys
from pathlib import Path

HERE = Path(__file__).absolute().parent
REPO = next(p for p in HERE.parents if (p / ".git").exists())


def user():
    if os.environ.get("KAGGLE_USERNAME"):
        return os.environ["KAGGLE_USERNAME"]
    return json.loads((Path.home() / ".kaggle" / "kaggle.json").read_text())["username"]


def main():
    slug, job = sys.argv[1], sys.argv[2]
    branch = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--abbrev-ref", "HEAD"], capture_output=True,
                            text=True).stdout.strip()
    d = REPO / "kaggle_out" / slug
    d.mkdir(parents=True, exist_ok=True)
    src = (HERE / "kernel_template.py").read_text().replace("__BRANCH__", branch).replace("__JOB__", job)
    (d / "run.py").write_text(src)
    (d / "kernel-metadata.json").write_text(json.dumps(dict(
        id=f"{user()}/{slug}", title=slug, code_file="run.py", language="python", kernel_type="script",
        is_private=True, enable_gpu=True, enable_internet=True, dataset_sources=[], competition_sources=[],
        kernel_sources=[]), indent=1))
    print("kernel folder:", d)
    if "--push" in sys.argv:
        subprocess.run(["kaggle", "kernels", "push", "-p", str(d), "--accelerator", "NvidiaTeslaT4"], check=False)


if __name__ == "__main__":
    main()
