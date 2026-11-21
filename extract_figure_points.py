"""Read the plotted points of Figure 4(b) out of the article PDF and convert them to axis units.

Needs PyMuPDF (`pip install pymupdf`) and the article PDF saved as
sources/10.1038--s41598-026-51338-9.pdf (open access, not redistributed with this repository).
Writes two CSV files that the other scripts read:

  axes.csv      the y-axis tick marks of panel (b): PDF y coordinate (pt) and tick label
  <name>.csv    one row per plotted point: series (SG1-SG4), relay location index (1-28), PDF x and
                y coordinates (pt) of the point and the value read off the y axis (normalized
                fault current, p.u.)

How it works: panel (b) of Figure 4 (page 14) draws one polyline per series (28 vertices, one per
relay location) plus a marker at each vertex. The vertices of the polyline are the exact data
coordinates (the markers of the triangle series are centred 0.36 pt off the data point, so
the marker boxes are not used). The y axis is calibrated from its tick marks, fitted by
least squares: value = a + b * y_pt. The tick at 0 coincides with the axis line and is drawn
0.1 pt off its true position, so the fit uses the ticks 0.2, 0.4, ..., 1.0 (largest tick residual
printed). Coordinates are stored in the PDF to 0.001 pt, which is 1e-5 p.u. on this axis.

Run:  python extract_figure_points.py
"""

import csv
import re
import sys
from pathlib import Path

import fitz  # PyMuPDF
import numpy as np

HERE = Path(__file__).resolve().parent
PDF = HERE / "sources" / "10.1038--s41598-026-51338-9.pdf"
OUT = HERE / "Scientific-Reports-2026-PMC13328519-10.1038--s41598-026-51338-9-docr-fault-current-centroids.csv"
AXES = HERE / "axes.csv"
PAGE = 14                       # 1-based page of Figure 4
PANEL = (335.0, 355.0, 520.0, 495.0)   # x0, y0, x1, y1 (pt) of panel (b) plot area
# legend order of the figure; the series colours are those of the legend markers
SERIES = ("SG1", "SG2", "SG3", "SG4")


def main():
    if not PDF.exists():
        sys.exit(f"missing {PDF}: save the open-access article PDF there first")
    page = fitz.open(str(PDF))[PAGE - 1]
    x0, y0, x1, y1 = PANEL
    words = page.get_text("words")
    drawings = [d for d in page.get_drawings(extended=True) if "rect" in d]

    # y-axis ticks: small filled rectangles just left of the plot, one per labelled tick
    ticks = []
    for d in drawings:
        r = d["rect"]
        if d["type"] == "f" and [it[0] for it in d["items"]] == ["re"] and 337 < r.x0 < 338 \
                and r.width < 0.3 and r.height < 0.5 and y0 < r.y0 < y1:
            yc = (r.y0 + r.y1) / 2
            lab = [w[4] for w in words if abs((w[1] + w[3]) / 2 - yc) < 4 and 325 < w[0] < 337
                   and re.fullmatch(r"\d+(\.\d+)?", w[4])]
            if lab:
                ticks.append((yc, float(lab[0])))
    ticks.sort(reverse=True)
    assert len(ticks) == 6, ticks
    axes = [{"tick_label": f"{v:g}", "tick_y_pt": f"{y:.4f}"} for y, v in ticks]
    fit_ticks = [t for t in ticks if t[1] > 0]       # the 0 tick coincides with the axis line
    ty = np.array([t[0] for t in fit_ticks])
    tv = np.array([t[1] for t in fit_ticks])
    b, a = np.polyfit(ty, tv, 1)
    print(f"y axis: value = {a:.6f} + {b:.8f} * y_pt from {len(fit_ticks)} ticks; "
          f"largest tick residual {np.abs(a + b * ty - tv).max():.2e} p.u.")

    # polylines of the plot area with 27 line segments (28 vertices), in drawing order
    lines = []
    for d in drawings:
        ops = [it[0] for it in d["items"]]
        r = d["rect"]
        if d["type"] == "s" and len(ops) == 27 and set(ops) == {"l"} and x0 < r.x0 and r.x1 < x1 \
                and y0 < r.y0 and r.y1 < y1:
            pts = [d["items"][0][1]] + [it[2] for it in d["items"]]
            lines.append(np.array([(p.x, p.y) for p in pts]))
    assert len(lines) == 4, len(lines)
    # the legend orders the series SG1..SG4 from top to bottom; so does the mean height of the lines
    lines.sort(key=lambda p: p[:, 1].mean())

    rows = []
    for name, pts in zip(SERIES, lines):
        for i, (x, y) in enumerate(pts, 1):
            rows.append({"series": name, "relay_location": i, "x_pt": f"{x:.3f}", "y_pt": f"{y:.4f}",
                         "Normalized Fault Current (p.u.)": f"{a + b * y:.6f}"})
    with open(OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with open(AXES, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(axes[0]))
        w.writeheader()
        w.writerows(axes)
    print(f"wrote {OUT.name}: {len(rows)} points in {len(SERIES)} series of 28; wrote {AXES.name}")


if __name__ == "__main__":
    main()
