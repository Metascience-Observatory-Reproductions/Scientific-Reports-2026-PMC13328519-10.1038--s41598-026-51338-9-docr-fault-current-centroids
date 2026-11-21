"""Overlay the generated values on Figure 4(b) of the article PDF.

Left: the figure as published. Right: the same crop with
  - a red ring around every plotted point that replay.py reproduces,
  - a black + at the generated value (lo + width * draw of np.random.seed(77); rand), drawn at the
    point's own x position and the y position of the generated value,
  - a grey ring around every extracted point that is not reproduced (none in this figure),
  - each reproduced series labelled with its draws and constants.

Writes overlays/figure_4_overlay.png. Needs PyMuPDF, NumPy and
matplotlib. Run extract_figure_points.py and replay.py first (they write the CSV files read here).
"""
import csv
from pathlib import Path

import fitz
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

HERE = Path(__file__).resolve().parent
PDF = HERE / "sources" / "10.1038--s41598-026-51338-9.pdf"
DATA = HERE / "Scientific-Reports-2026-PMC13328519-10.1038--s41598-026-51338-9-docr-fault-current-centroids.csv"
OUT = HERE / "overlays"
ZOOM = 6                                     # render scale (pixels per pt)
PAGE = 14
CLIP = fitz.Rect(316, 343, 574, 500)         # figure panel (b): axes, title and legend
COL = "Normalized Fault Current (p.u.)"
LABEL = {"SG1": "SG1: draws 0-27\n0.75 + 0.15 u", "SG2": "SG2: draws 28-55\n0.55 + 0.12 u",
         "SG3": "SG3: draws 56-83\n0.32 + 0.10 u", "SG4": "SG4: draws 84-111\n0.18 + 0.08 u"}
PAD = 330                                    # extra white pixels right of the crop for the series labels
TOL = 2e-5


def render(page, clip):
    pix = page.get_pixmap(matrix=fitz.Matrix(ZOOM, ZOOM), clip=clip)
    return np.frombuffer(pix.samples, np.uint8).reshape(pix.h, pix.w, pix.n)[..., :3]


def main():
    OUT.mkdir(exist_ok=True)
    page = fitz.open(str(PDF))[PAGE - 1]
    comp = {(r["series"], int(r["relay_location"])): r for r in csv.DictReader(open(HERE / "compare.csv"))}
    pts = []
    for r in csv.DictReader(open(DATA)):
        c = comp[(r["series"], int(r["relay_location"]))]
        pub, gen = float(c["published"]), float(c["generated"])
        pts.append({"series": r["series"], "x": float(r["x_pt"]), "y": float(r["y_pt"]), "pub": pub,
                    "gen": gen, "ok": abs(pub - gen) <= TOL})
    # axis calibration from the tick marks 0.2 ... 1.0 (axes.csv), as in extract_figure_points.py
    ticks = [(float(r["tick_y_pt"]), float(r["tick_label"])) for r in csv.DictReader(open(HERE / "axes.csv"))
             if float(r["tick_label"]) > 0]
    b, a = np.polyfit([t[0] for t in ticks], [t[1] for t in ticks], 1)   # value = a + b * y_pt
    for p in pts:
        p["y_gen"] = (p["gen"] - a) / b          # y position of the generated value (pt)

    img = render(page, CLIP)
    to_px = lambda x, yy: ((x - CLIP.x0) * ZOOM, (yy - CLIP.y0) * ZOOM)
    n_ok, n_all = sum(p["ok"] for p in pts), len(pts)
    worst = max(abs(p["pub"] - p["gen"]) for p in pts if p["ok"])
    fig, ax = plt.subplots(1, 2, figsize=(16, 5.4), dpi=100)
    for k in (0, 1):
        ax[k].imshow(img)
        ax[k].axis("off")
    ax[0].set_title("Figure 4(b) as published", fontsize=12)
    for k in (0, 1):                                  # same extent, so both panels have the same scale
        ax[k].set_xlim(0, img.shape[1] + PAD)
        ax[k].set_ylim(img.shape[0], 0)
    ax[1].set_title(f"Figure 4(b): {n_ok} of {n_all} points reproduced by np.random.seed(77); rand()", fontsize=12)
    for p in pts:
        px, py = to_px(p["x"], p["y"])
        gx, gy = to_px(p["x"], p["y_gen"])
        ax[1].add_patch(plt.Circle((px, py), 3.2 * ZOOM, fill=False, lw=1.3, ec="red" if p["ok"] else "grey"))
        if p["ok"]:
            ax[1].plot([gx], [gy], marker="+", ms=9, mew=1.2, color="black")
    for s, txt in LABEL.items():
        sp = [p for p in pts if p["series"] == s]
        px, py = to_px(CLIP.x1 + 2, np.mean([p["y"] for p in sp]))     # right of the legend, at the series height
        ax[1].text(px, py, txt, fontsize=9, color="red", va="center", ha="left")
    handles = [Line2D([], [], marker="o", ls="", mfc="none", mec="red", ms=9, label="published point reproduced"),
               Line2D([], [], marker="+", ls="", color="black", ms=9, label="generated value"),
               Line2D([], [], marker="o", ls="", mfc="none", mec="grey", ms=9, label="point not reproduced")]
    fig.legend(handles=handles, loc="lower center", fontsize=10, framealpha=0.9, ncol=3, bbox_to_anchor=(0.5, 0.0))
    fig.text(0.99, 0.075, f"largest |published - generated| = {worst:.1e} p.u.", ha="right", fontsize=10)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(OUT / "figure_4_overlay.png", dpi=100)
    plt.close(fig)

    print(f"wrote overlays/figure_4_overlay.png ({n_ok} of {n_all} points reproduced; "
          f"largest |published - generated| = {worst:.1e} p.u.)")


if __name__ == "__main__":
    main()
