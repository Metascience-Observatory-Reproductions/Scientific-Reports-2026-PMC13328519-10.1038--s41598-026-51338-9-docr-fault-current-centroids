"""Regenerate the 112 plotted values of Figure 4(b) from NumPy's np.random.seed(77); rand().

Paper: "Optimal protection coordination of DOCRs for microgrids using a hybrid deep reinforcement
learning and metaheuristic optimization framework", Scientific Reports 16 (2026), 20489.
https://doi.org/10.1038/s41598-026-51338-9

The values are the heights of the plotted points of Figure 4(b), "Cluster Centroids: Fault Current
Profiles" (normalized fault current in p.u., 28 relay locations, series SG1-SG4), read from the
vector graphics of the article PDF by extract_figure_points.py and written to the CSV next to this
script. This script regenerates them with NumPy only:

    np.random.seed(77)
    SG1 = 0.75 + 0.15 * np.random.rand(28)     # draws   0-27
    SG2 = 0.55 + 0.12 * np.random.rand(28)     # draws  28-55
    SG3 = 0.32 + 0.10 * np.random.rand(28)     # draws  56-83
    SG4 = 0.18 + 0.08 * np.random.rand(28)     # draws  84-111

and compares every point with the generated value. A point position in a PDF has no printed digits:
the y coordinates are stored to 0.001 pt, which is 1e-5 p.u. on this axis, and the tick marks used
to calibrate the axis are quantised the same way. The comparison therefore uses TOL = 2e-5 p.u.
(0.002 pt, 0.3% of the 0.74 pt line width) instead of a printed rounding step.

Run:  python replay.py      (needs only numpy; writes compare.csv; exits non-zero on any mismatch)
"""

import csv
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE / "Scientific-Reports-2026-PMC13328519-10.1038--s41598-026-51338-9-docr-fault-current-centroids.csv"
COL = "Normalized Fault Current (p.u.)"
TOL = 2e-5            # p.u.; see the docstring

# series -> (first draw of the block, lower bound, width): value = lo + width * rand(), 28 draws each
RECIPE = {
    "SG1": (0, 0.75, 0.15),
    "SG2": (28, 0.55, 0.12),
    "SG3": (56, 0.32, 0.10),
    "SG4": (84, 0.18, 0.08),
}


def main():
    np.random.seed(77)
    u = np.random.rand(112)         # NumPy legacy generator, uniform doubles in [0, 1)
    rows = list(csv.DictReader(open(DATA, encoding="utf-8")))
    out, per, worst = [], {}, 0.0
    for r in rows:
        first, lo, width = RECIPE[r["series"]]
        k = int(r["relay_location"]) - 1
        pub = float(r[COL])
        gen = float(lo + width * u[first + k])
        d = pub - gen
        ok = abs(d) <= TOL
        t = per.setdefault(r["series"], [0, 0])
        t[0] += ok
        t[1] += 1
        worst = max(worst, abs(d))
        out.append({"series": r["series"], "relay_location": r["relay_location"], "x_pt": r["x_pt"],
                    "y_pt": r["y_pt"], "stream_position": first + k, "published": r[COL],
                    "generated": repr(gen), "diff": "0" if d == 0 else f"{d:.2e}"})
    with open(HERE / "compare.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    for s, (a, n) in per.items():
        first, lo, width = RECIPE[s]
        print(f"{s}: {a} of {n} values within {TOL} p.u. of {lo} + {width} * rand() (draws {first}-{first + 27})")
    tot = sum(a for a, n in per.values())
    n_all = sum(n for a, n in per.values())
    print(f"largest |published - generated| = {worst:.2e} p.u.")
    print(f"\n{tot} of {n_all} plotted values of Figure 4(b) within {TOL} p.u. of np.random.seed(77) rand() draws")
    sys.exit(0 if tot == n_all else 1)


if __name__ == "__main__":
    main()
