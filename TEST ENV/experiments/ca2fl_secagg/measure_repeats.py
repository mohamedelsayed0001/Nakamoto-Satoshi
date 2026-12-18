"""How often does a client appear twice in one CA2FL buffer? (EQUIVALENCE.md, section 4)

Scans every *_updates.csv of a CA2FL run under ../ (any run whose name starts with "ca2fl"). The updates between two
aggregations form one buffer (the aggregating update closes it; logs without an `aggregated` column are cut every
K = buffer_size updates, 5 unless the run name says otherwise). For every run: number of buffers, buffers in which
some client appears more than once, and the share of updates involved.

    python measure_repeats.py            # writes repeats.csv next to this file and prints the table
"""
import re
from pathlib import Path

import pandas as pd

HERE = Path(__file__).absolute().parent
EXP = HERE.parent


def buffers(u, k):
    """Yield the client ids of every completed buffer, in order (every k-th update aggregates when the log has no
    `aggregated` column)."""
    cur = []
    agg = u.aggregated if "aggregated" in u else (pd.Series(range(1, len(u) + 1)) % k == 0)
    for cid, a in zip(u.client, agg):
        cur.append(int(cid))
        if a:
            yield cur
            cur = []


def main():
    rows = []
    for f in sorted(EXP.rglob("ca2fl*_updates.csv")):
        if any("smoke" in p for p in f.parts):
            continue
        u = pd.read_csv(f)
        if "client" not in u or not len(u):
            continue
        m = re.search(r"buffer_size=(\d+)", f.name)
        bs = list(buffers(u, int(m.group(1)) if m else 5))
        rep = [b for b in bs if len(set(b)) < len(b)]
        rows.append(dict(experiment=str(f.parent.parent.relative_to(EXP)).replace("\\", "/"),
                         run=f.name.replace("_updates.csv", ""), buffers=len(bs), with_repeat=len(rep),
                         share=len(rep) / len(bs) if bs else float("nan"),
                         updates_in_repeat=sum(len(b) - len(set(b)) for b in rep),
                         buffer_size=max((len(b) for b in bs), default=0)))
    df = pd.DataFrame(rows)
    df.to_csv(HERE / "repeats.csv", index=False, float_format="%.5g")
    pd.set_option("display.width", 200)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
