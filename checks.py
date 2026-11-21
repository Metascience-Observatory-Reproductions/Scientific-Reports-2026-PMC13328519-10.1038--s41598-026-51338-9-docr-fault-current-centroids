"""Consistency checks on the Figure 4(b) values that need no generator, plus a chance reference.

Reads the points CSV written by extract_figure_points.py. The last check also reads the article PDF
(sources/10.1038--s41598-026-51338-9.pdf) and is skipped when it is absent.

Run:  python checks.py
"""

import csv
import itertools
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE / "Scientific-Reports-2026-PMC13328519-10.1038--s41598-026-51338-9-docr-fault-current-centroids.csv"
PDF = HERE / "sources" / "10.1038--s41598-026-51338-9.pdf"
COL = "Normalized Fault Current (p.u.)"
TOL = 2e-5
RECIPE = {"SG1": (0, 0.75, 0.15), "SG2": (28, 0.55, 0.12), "SG3": (56, 0.32, 0.10), "SG4": (84, 0.18, 0.08)}

rows = list(csv.DictReader(open(DATA, encoding="utf-8")))
V = {s: np.array([float(r[COL]) for r in rows if r["series"] == s]) for s in RECIPE}
U = np.random.RandomState(77).random_sample(112)
G = {s: lo + w * U[f:f + 28] for s, (f, lo, w) in RECIPE.items()}

print("1. Stream layout: the four series use consecutive blocks of one seed-77 stream")
print("   blocks (draws): " + ", ".join(f"{s} {f}-{f + 27}" for s, (f, lo, w) in RECIPE.items())
      + "; no gap and no overlap, 112 draws in all")

print("\n2. Least-squares fit of each series on its own draws (value = a + b * draw), in p.u.")
for s, (f, lo, w) in RECIPE.items():
    b, a = np.polyfit(U[f:f + 28], V[s], 1)
    print(f"   {s}: a = {a:.5f}, b = {b:.5f}, largest residual {np.abs(a + b * U[f:f + 28] - V[s]).max():.1e}; "
          f"round constants {lo} and {w}, so the upper bound is {lo + w:.2f}")

print("\n3. Published values lie inside [lower bound, upper bound) of their series")
for s, (f, lo, w) in RECIPE.items():
    print(f"   {s}: min {V[s].min():.4f}, max {V[s].max():.4f}, bounds [{lo}, {lo + w:.2f}); "
          f"all inside: {bool(((V[s] > lo - TOL) & (V[s] < lo + w + TOL)).all())}")

print("\n4. Pearson r of each plotted series with its generated draws (about 1 means the same sequence)")
for s in RECIPE:
    print(f"   {s}: r = {np.corrcoef(V[s], G[s])[0, 1]:.6f}")

print("\n5. Chance reference: the same recipe with other NumPy seeds (0-9999), same tolerance")
counts = {}
for seed in range(10000):
    u = np.random.RandomState(seed).random_sample(112)
    counts[seed] = sum(int((np.abs(V[s] - (lo + w * u[f:f + 28])) <= TOL).sum()) for s, (f, lo, w) in RECIPE.items())
print(f"   seed 77: {counts[77]} of 112 values within {TOL} p.u.; best of the other 9,999 seeds: "
      f"{max(n for k, n in counts.items() if k != 77)} of 112")

print("\n6. The four series do not overlap, so SG1 > SG2 > SG3 > SG4 at every relay location")
print(f"   {bool(((V['SG1'] > V['SG2']) & (V['SG2'] > V['SG3']) & (V['SG3'] > V['SG4'])).all())} "
      f"(smallest SG1-SG2 gap {np.min(V['SG1'] - V['SG2']):.3f}, SG2-SG3 {np.min(V['SG2'] - V['SG3']):.3f}, "
      f"SG3-SG4 {np.min(V['SG3'] - V['SG4']):.3f} p.u.)")

print("\n7. Relay-to-relay structure of the centroid profiles (28 relay locations)")
for s in RECIPE:
    print(f"   {s}: lag-1 autocorrelation {np.corrcoef(V[s][:-1], V[s][1:])[0, 1]:+.2f}")
for a, b in itertools.combinations(RECIPE, 2):
    print(f"   r({a}, {b}) across relay locations = {np.corrcoef(V[a], V[b])[0, 1]:+.2f}")
print("   (independent uniform draws give r near 0, with a spread of about 0.19 for 28 values)")

print("\n8. Largest relative difference (SGi - SGj) / SGj between two plotted centroids at one relay location, in %")
rel = max(100 * (V[a][i] - V[b][i]) / V[b][i] for a, b in itertools.combinations(RECIPE, 2) for i in range(28))
print(f"   {rel:.0f}% (the text quotes 340-780% between clusters 'in the case of critical relay locations')")

print("\n9. Other seed-77 matches in the article PDF (all 26 pages)")
try:
    import collections
    import fitz
    from numpy.lib.stride_tricks import sliding_window_view as swv
except ImportError:
    fitz = None
if fitz is None or not PDF.exists():
    print("   skipped (needs PyMuPDF and the PDF in sources/)")
else:
    N = 20000
    stream = {"uniform": np.random.RandomState(77).random_sample(N),
              "normal": np.random.RandomState(77).standard_normal(N)}
    cache = {}

    def best_corr(v):
        v = np.asarray(v, float)
        if np.ptp(v) < 1e-9:
            return None
        v = (v - v.mean()) / np.linalg.norm(v - v.mean())
        best = (0, "", 0)
        for nm, S in stream.items():
            if (nm, len(v)) not in cache:
                W = swv(S, len(v))
                W = W - W.mean(1, keepdims=True)
                cache[(nm, len(v))] = W / np.linalg.norm(W, axis=1, keepdims=True)
            r = np.abs(cache[(nm, len(v))] @ v)
            k = int(np.argmax(r))
            best = max(best, (float(r[k]), nm, k))
        return best

    doc = fitz.open(str(PDF))
    n_series, hits = 0, []
    for pno, page in enumerate(doc, 1):
        groups = collections.defaultdict(list)
        for j, d in enumerate(page.get_drawings(extended=True)):
            if "rect" not in d:
                continue
            r, ops = d["rect"], tuple(it[0] for it in d["items"])
            col = tuple(round(x, 2) for x in (d.get("fill") or d.get("color") or ()))
            if len(ops) >= 8 and set(ops) == {"l"}:
                pts = [d["items"][0][1]] + [it[2] for it in d["items"]]
                groups[("line", j, "x")] = [p.x for p in pts]
                groups[("line", j, "y")] = [p.y for p in pts]
            elif r.width < 8 and r.height < 8 and d["type"] in ("f", "fs"):
                groups[("marker", d["type"], ops[:4], round(r.width, 1), round(r.height, 1), col, "x")].append((r.x0 + r.x1) / 2)
                groups[("marker", d["type"], ops[:4], round(r.width, 1), round(r.height, 1), col, "y")].append((r.y0 + r.y1) / 2)
            elif d["type"] == "f" and ops == ("re",) and r.width > 0.3:
                groups[("bar", round(r.width, 1), col, "top")].append(r.y0)
                groups[("bar", round(r.width, 1), col, "bottom")].append(r.y1)
                groups[("bar", round(r.width, 1), col, "right")].append(r.x1)
        for k, v in groups.items():
            if len(v) >= 10:
                n_series += 1
                b = best_corr(v)
                if b and b[0] > 0.99:
                    hits.append((pno, k[0], len(v), round(b[0], 6), b[1], b[2]))
    print(f"   {n_series} candidate series (lines, marker runs and bars of 10 or more) correlated with the first "
          f"{N} uniform and normal draws of seed 77; correlation above 0.99:")
    for h in hits:
        print(f"   page {h[0]} {h[1]} of {h[2]} values: r = {h[3]} with {h[4]} draws from position {h[5]}")
    print(f"   {len(hits)} hits, on page(s) {sorted({h[0] for h in hits})}")
