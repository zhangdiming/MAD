import glob, json, sys
import statistics as st
from collections import defaultdict
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle, FancyBboxPatch

import os
from matplotlib import font_manager
if os.environ.get("FIGURE_FONT_DIR"):
    for font_file in Path(os.environ["FIGURE_FONT_DIR"]).glob("*.[Tt][Tt][Ff]"):
        font_manager.fontManager.addfont(str(font_file))

FS_LETTER, FS_TITLE, FS_LABEL, FS_TICK, FS_TEXT, FS_NOTE = 9.8, 8.6, 8.1, 7.6, 7.6, 7.3

INK, GREY, LGREY, RULE = "#1A1A1A", "#5A5A5A", "#A6A6A6", "#D4D4D4"
WARM, COOL, NEUTRAL = "#B2182B", "#2166AC", "#4D4D4D"
COOL_LIGHT, COOL_MID = "#9ECAE1", "#6BAED6"
CLASS_FILL = ["#66C2A5", "#FC8D62", "#8DA0CB"]
CLASS_EDGE = ["#2B8C6E", "#D4572A", "#5A6DA6"]
MECH_LABEL, MECH_FEAT = "#B35806", "#542788"

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman"],
    "mathtext.fontset": "stix", "font.size": FS_TEXT, "axes.labelsize": FS_LABEL,
    "axes.titlesize": FS_TITLE, "xtick.labelsize": FS_TICK, "ytick.labelsize": FS_TICK,
    "legend.fontsize": FS_TEXT, "axes.linewidth": 0.65, "lines.linewidth": 1.05,
    "lines.markersize": 3.8, "lines.markeredgewidth": 0.65,
    "xtick.major.width": 0.65, "ytick.major.width": 0.65,
    "xtick.major.size": 2.6, "ytick.major.size": 2.6,
    "xtick.minor.size": 1.6, "ytick.minor.size": 1.6,
    "xtick.direction": "out", "ytick.direction": "out",
    "xtick.major.pad": 2.0, "ytick.major.pad": 2.0,
    "xtick.color": "#333333", "ytick.color": "#333333",
    "xtick.labelcolor": INK, "ytick.labelcolor": INK,
    "axes.edgecolor": "#333333", "axes.labelcolor": INK, "axes.labelpad": 2.5,
    "axes.facecolor": "white", "figure.facecolor": "white",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": False, "grid.color": "#E6E6E6", "grid.linewidth": 0.5,
    "axes.axisbelow": True,
    "legend.frameon": False, "legend.handlelength": 1.8, "legend.handletextpad": 0.5,
    "legend.borderaxespad": 0.3, "legend.labelspacing": 0.35,
    "figure.dpi": 200, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    "savefig.facecolor": "white",
    "pdf.fonttype": 42, "ps.fonttype": 42,
    "hatch.linewidth": 0.5,
})

C = dict(
    blue=COOL, red=WARM, amber="#B35806", green="#1B9E77",
    indigo="#3E3A8C", orange="#6E9A44", purple="#A5508E", teal="#56B2AC",
    wine="#7E3B55", olive="#A09A50", cyan="#5FB3D6",
    mech_warm=MECH_LABEL, mech_cool=MECH_FEAT, mech_neutral=NEUTRAL,
    mech_warm_txt=MECH_LABEL, mech_cool_txt=MECH_FEAT,
    ink=INK, grey=GREY, mgrey="#8C8C8C", lgrey="#CFCFCF", vlgrey="#EDEDED", paper="#F4F4F4",
    tint_warm="#F6E8DC", tint_cool="#ECE6F2", tint_rose="#FBEAEA",
)
OI = C
OI.update(sky=C["cyan"], verm=C["red"], yellow=C["tint_warm"], black=C["ink"])

DS = ["Scene15", "LandUse21", "Reuters"]
DSTY = {"Scene15": dict(color=COOL, marker="o", ls="-"),
        "LandUse21": dict(color="#1B9E77", marker="s", ls="--"),
        "Reuters": dict(color=NEUTRAL, marker="^", ls=":")}
MSTY = {"ROLL": dict(color=C["indigo"], marker="o", ls="-"),
        "DIVIDE": dict(color=C["teal"], marker="v", ls="-"),
        "CAMERA": dict(color=C["purple"], marker="D", ls="-"),
        "SURE": dict(color=C["orange"], marker="s", ls="-"),
        "CANDY": dict(color=C["olive"], marker="P", ls="-"),
        "CorreGen": dict(color=C["wine"], marker="o", ls="-"),
        "GCFAgg": dict(color=C["cyan"], marker="X", ls="-")}
for d in (DSTY, MSTY):
    for k in d:
        d[k].setdefault("mec", "white")
        d[k].setdefault("mew", 0.5)
        d[k].setdefault("ms", 3.4)

CELLS9 = ["G0_M0_N0", "G1_M1_N0", "G2_M2_N0", "G4_M0_N1", "G5_M0_N2",
          "G6_M1_N1", "G7_M2_N1", "C1_M0_N1k5", "C2_M0_N1k25"]
SHORT = {"G0_M0_N0": "G0", "G1_M1_N0": "G1", "G2_M2_N0": "G2", "G4_M0_N1": "G4",
         "G5_M0_N2": "G5", "G6_M1_N1": "G6", "G7_M2_N1": "G7",
         "C1_M0_N1k5": "C1", "C2_M0_N1k25": "C2"}
METH = {"Scene15": ["ROLL", "DIVIDE", "CAMERA", "SURE"],
        "LandUse21": ["CAMERA"], "Reuters": ["ROLL", "CAMERA", "SURE"]}
REF = ["S1_singleview", "S2_concat", "S3_completecase"]


def ptitle(ax, letter, text, pad=3.0):
    ax.set_title("")
    ylabel = ax.get_ylabel()
    ax.set_ylabel("")
    if ylabel and ylabel not in text:
        text += "\n" + ylabel
    ax.annotate(f"$\\mathbf{{({letter})}}$ {text}", xy=(0, 1), xycoords="axes fraction",
                xytext=(0, pad), textcoords="offset points", ha="left", va="bottom",
                fontsize=8.0, color=C["ink"])


def band(ax, j, tint, half=0.45):
    ax.axvspan(j - half, j + half, color=tint, lw=0, zorder=0)


def ref_line(ax, y, text=None, x=None, color=None, ha="right", dy=0.0):
    color = color or C["mgrey"]
    ax.axhline(y, color=color, lw=0.6, ls=(0, (2, 2)), zorder=1)
    if text:
        ax.text(x if x is not None else ax.get_xlim()[1], y + dy, text, fontsize=7.0,
                color=color, ha=ha, va="bottom")


def tidy_legend(ax, **kw):
    kw.setdefault("frameon", False)
    kw.setdefault("fontsize", 7.0)
    leg = ax.legend(**kw)
    for t in leg.get_texts():
        t.set_color(C["ink"])
    return leg


ROOT = Path(sys.argv[1]); OUT = Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True)

best = {}
for f in sorted(glob.glob(str(ROOT / "runs" / "grid_*.jsonl"))):
    if "smoke" in f: continue
    for line in open(f):
        r = json.loads(line)
        if r.get("artifacts") is None: continue
        best[(r["method"], Path(r["artifacts"]).name, r["dataset"], r["cell"], r["seed"])] = r
A = defaultdict(list); A0 = defaultdict(list)
for k, v in best.items():
    if v["status"] != "ok": continue
    if k[1] == "artifacts": A[(k[2], k[0], k[3])].append(v["acc"] * 100)
    elif k[1] == "artifacts_r0" and k[4] in (0, 1, 2):
        A0[(k[2], k[0], k[3])].append(v["acc"] * 100)
def _ms(v):
    return (st.mean(v), st.stdev(v) if len(v) > 1 else 0.0) if v else (None, None)
def am(ds, m, c):  return _ms(A.get((ds, m, c)))
def am0(ds, m, c): return _ms(A0.get((ds, m, c)))
NCELLS = ["G0_M0_N0", "G4_M0_N1", "C1_M0_N1k5", "C2_M0_N1k25", "G5_M0_N2"]
METH0 = {"Scene15": ["CorreGen", "CANDY", "GCFAgg"],
         "LandUse21": ["CorreGen", "CANDY", "GCFAgg"]}

SC = {}
for ds in DS:
    man = json.load(open(ROOT / "artifacts" / ds / "manifest.json"))
    for cell, per in man["cells"].items():
        for key in ("I_miss", "H_conf", "E_pat"):
            SC[(ds, cell, key)] = st.mean(s[key] for s in per.values())


TW = 119.9 / 25.4


def house_style():
    plt.rcParams.update({"mathtext.fontset": "custom", "mathtext.rm": "Times New Roman",
                         "mathtext.it": "Times New Roman:italic",
                         "mathtext.bf": "Times New Roman:bold",
                         "mathtext.bfit": "Times New Roman:bold:italic",
                         "mathtext.sf": "Times New Roman", "mathtext.tt": "Times New Roman",
                         "mathtext.cal": "Times New Roman:italic"})


def embolden(fig, texts=()):
    fig.canvas.draw()
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            axis.label.set_fontweight("bold")
            for tk in axis.get_major_ticks():
                tk.label1.set_fontweight("bold"); tk.label2.set_fontweight("bold")
        leg = ax.get_legend()
        if leg is not None:
            for t in leg.get_texts():
                t.set_fontweight("bold")
    for t in texts:
        t.set_fontweight("bold")


MM = 1 / 25.4
IS_TW = 160 * MM


def light(hex_colour, f):
    c = np.array(matplotlib.colors.to_rgb(hex_colour))
    return tuple(c + (1 - c) * f)


def num(v, nd=1):
    return f"{v:.{nd}f}".replace("-", "−")


def panel_head(fig, x, y, letter, title=None, note=None, gap_mm=2.6):
    out = [fig.text(x, y, letter, fontsize=FS_LETTER, fontweight="bold", color=INK,
                    va="baseline", ha="left")]
    if title:
        dx = gap_mm * MM / fig.get_figwidth()
        out.append(fig.text(x + dx, y, title, fontsize=FS_TITLE, fontweight="bold",
                            color=INK, va="baseline", ha="left"))
    if note:
        fig.canvas.draw()
        r = fig.canvas.get_renderer()
        x1 = out[-1].get_window_extent(r).x1 / fig.bbox.width
        out.append(fig.text(x1 + 1.6 * MM / fig.get_figwidth(), y, note, fontsize=FS_NOTE,
                            color=GREY, va="baseline", ha="left", style="italic"))
    return out


def hrule(fig, x0, x1, y, color=RULE, lw=0.5):
    fig.lines.append(plt.Line2D([x0, x1], [y, y], transform=fig.transFigure, color=color,
                                lw=lw, solid_capstyle="butt"))


def vrule(fig, x, y0, y1, color=RULE, lw=0.5):
    fig.lines.append(plt.Line2D([x, x], [y0, y1], transform=fig.transFigure, color=color,
                                lw=lw, solid_capstyle="butt"))
