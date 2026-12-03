import glob, json, re, sys
import statistics as st
from collections import defaultdict
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "harness"))
from scipy.stats import rankdata, spearmanr

import pathlib
exec(open(pathlib.Path(__file__).with_name("figures_common.py")).read())
house_style()

def roc(rel, pos):
    o = np.argsort(rel, kind="stable"); y = pos[o]
    ends = np.r_[np.flatnonzero(np.diff(rel[o])), len(o) - 1]
    tp = np.cumsum(y)[ends]; fp = np.cumsum(~y)[ends]
    tpr = np.r_[0, tp / max(tp[-1], 1)]; fpr = np.r_[0, fp / max(fp[-1], 1)]
    return fpr, tpr, float(np.trapezoid(tpr, fpr))

def load_rel(ds, cell, meth, seed):
    p = ROOT / "runs/work" / ds / cell / f"reliability_{meth}_{seed}.npy"
    if not p.exists():
        p = ROOT / "npy" / ds / cell / f"reliability_{meth}_{seed}.npy"
    if not p.exists(): return None, None
    s = np.load(p)
    art = np.load(ROOT / "artifacts" / ds / cell / f"seed{seed}.npz")
    mm = art["mismatched"].any(axis=1)
    ok = np.isfinite(s)
    return s[ok], mm[ok]

fig = plt.figure(figsize=(TW + 60.0 / 72.27, 4.05))
gs = fig.add_gridspec(2, 2, wspace=0.38, hspace=0.52)

ax = fig.add_subplot(gs[0, 0])
ax.grid(False)
ax.plot([0, 1], [0, 1], ls=(0,(2,2)), color=C["mgrey"], lw=0.6)
for m, sd in [("ROLL", 4), ("SURE", 4), ("CAMERA", 4)]:
    s, mm = load_rel("Scene15", "G0_M0_N0", m, sd)
    if s is None: continue
    if m == "CAMERA":
        fl = s < 0.5
        flag = float(fl.mean())
        tpr0 = float(fl[mm].mean()); fpr0 = float(fl[~mm].mean())
        ax.plot([fpr0], [tpr0], marker="*", ms=9, color=C["purple"], zorder=5,
                mec="white", mew=0.6, ls="")
        ax.annotate(f"flags {flag*100:.0f}%", (fpr0, tpr0),
                    textcoords="offset points", xytext=(6, -6), fontsize=7.0,
                    ha="left", va="top", color=C["purple"])
    fpr, tpr, a = roc(s, mm)
    ax.plot(fpr, tpr, color=MSTY[m]["color"], ls="-", lw=1.0,
            label=f"{m} {a:.2f}")
ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect("equal")
ax.set_xlabel("false positive rate"); ax.set_ylabel("true positive rate")
tidy_legend(ax, loc="lower right", handlelength=1.4,
            title="AUC$_{\\mathrm{rel}}$", title_fontsize=7.0)
ptitle(ax, "a", "Scene15, G0, one seed")

ax = fig.add_subplot(gs[0, 1])
for j, c in enumerate(CELLS9):
    if c in ("G4_M0_N1", "G6_M1_N1", "G7_M2_N1", "C1_M0_N1k5", "C2_M0_N1k25"):
        band(ax, j, C["tint_cool"])
aucs = defaultdict(dict)
for m in ("ROLL", "SURE", "CAMERA"):
    for j, c in enumerate(CELLS9):
        vals = []
        for sd in range(5):
            s, mm = load_rel("Scene15", c, m, sd)
            if s is None or mm.sum() == 0: continue
            vals.append(roc(s, mm)[2])
        if vals: aucs[m][c] = (st.mean(vals), len(vals))
    xs = [j for j, c in enumerate(CELLS9) if c in aucs[m]]
    ys = [aucs[m][CELLS9[j]][0] for j in xs]
    ax.plot(xs, ys, label=f"{m} ($n{{=}}${aucs[m][CELLS9[xs[0]]][1]})", **MSTY[m])
ref_line(ax, 0.5, "chance", x=8.45, dy=-0.06)
ax.set_xticks(range(9)); ax.set_xticklabels([SHORT[c] for c in CELLS9], fontsize=7.0)
ax.set_xlim(-0.55, 8.55)
ax.set_ylabel("AUC$_{\\mathrm{rel}}$ (own criterion)"); ax.set_ylim(0.42, 1.24)
ax.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
tidy_legend(ax, loc="upper center", bbox_to_anchor=(0.5, 1.02), ncol=2, handlelength=1.0,
            columnspacing=0.4, handletextpad=0.25, borderaxespad=0.1)
ptitle(ax, "b", "shaded: similarity-driven")

ax = fig.add_subplot(gs[1, 0])
NC = [("G4_M0_N1", "$k{=}1$"), ("C1_M0_N1k5", "$k{=}5$"),
      ("C2_M0_N1k25", "$k{=}25$"), ("G5_M0_N2", "subgroup"), ("G0_M0_N0", "uniform")]
OFF = {"$k{=}1$": (3, -8, "left"), "$k{=}5$": (-4, 3, "right"),
       "$k{=}25$": (5, -3, "left"), "subgroup": (-5, 1, "right"),
       "uniform": (-6, 4, "left")}
for ds in DS:
    ref = st.mean([am(ds, m, "G4_M0_N1")[0] for m in METH[ds]])
    pts = sorted((SC[(ds, c, "H_conf")],
                  ref - st.mean([am(ds, m, c)[0] for m in METH[ds]]), lab)
                 for c, lab in NC)
    ax.plot([p[0] for p in pts], [p[1] for p in pts], label=ds, **DSTY[ds])
    if ds == "Scene15":
        for h, d, lb in pts:
            dx, dy, ha = OFF[lb]
            ax.annotate(lb, (h, d), textcoords="offset points", xytext=(dx, dy),
                        fontsize=7.0, ha=ha, va="center", color=C["blue"])
ax.axhline(0, color=C["mgrey"], lw=0.6, ls=(0,(2,2)))
ax.margins(x=0.14, y=0.12)
ax.set_xlabel("$H_{\\mathrm{conf}}$ (detectability)")
ax.set_ylabel("accuracy cost vs. $k{=}1$ (points)")
tidy_legend(ax, loc="lower right", handlelength=1.5)
ptitle(ax, "c", "harm rises with detectability")
ax = fig.add_subplot(gs[1, 1])
pts = []
for ds in DS:
    for m in ("ROLL", "SURE", "CAMERA"):
        av = []
        for c in CELLS9:
            vv = []
            for sd in range(5):
                sc, mm = load_rel(ds, c, m, sd)
                if sc is None or mm.sum() == 0: continue
                vv.append(roc(sc, mm)[2])
            if vv: av.append(st.mean(vv))
        accs = [am(ds, m, c)[0] for c in CELLS9]
        if len(av) < len(CELLS9) or any(a is None for a in accs): continue
        pts.append((ds, m, st.mean(av), max(accs) - min(accs)))
POS = {("Scene15", "ROLL"): (0, -8, "center", "top"),
       ("Scene15", "SURE"): (7, -1, "left", "center"),
       ("Scene15", "CAMERA"): (7, 0, "left", "center"),
       ("Reuters", "SURE"): (7, 1, "left", "center"),
       ("Reuters", "CAMERA"): (7, 0, "left", "center"),
       ("LandUse21", "CAMERA"): (7, 0, "left", "center")}
for ds, m, a, sw in pts:
    binary = (m == "CAMERA")
    ax.plot([a], [sw], marker=MSTY[m]["marker"], ms=5.2, color=DSTY[ds]["color"],
            mec=DSTY[ds]["color"], mfc="white" if binary else DSTY[ds]["color"],
            mew=1.0, ls="", zorder=4)
    dx, dy, ha, va = POS[(ds, m)]
    ax.annotate(f"{m} ({ds})", (a, sw), textcoords="offset points", xytext=(dx, dy),
                fontsize=7.0, ha=ha, va=va, color=DSTY[ds]["color"], linespacing=0.95,
                bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none", alpha=0.85), zorder=5)
ax.axvline(0.5, ls=(0,(2,2)), color=C["mgrey"], lw=0.6, zorder=1)
ax.set_xlim(0.40, 1.04); ax.margins(y=0.26)
ax.set_xlabel("mean AUC$_{\\mathrm{rel}}$ over the nine cells")
ax.set_ylabel("accuracy swing over\nthe nine cells (points)")
ptitle(ax, "d", "sharper criterion, steadier method")
print("panel d:", [(d, m, round(a, 3), round(w, 2)) for d, m, a, w in pts])
fig.savefig(OUT / "Figure_03_reliability.pdf"); plt.close(fig)

rows = []
for line in open(ROOT / "tables/main/T5_fairness.md"):
    p = [x.strip() for x in line.strip().strip("|").split("|")]
    if len(p) == 8 and p[0] in DS:
        rows.append(dict(ds=p[0], cell=p[1], m=p[2], gap=float(p[5]), rho=float(p[6])))
F4 = ["G1_M1_N0", "G6_M1_N1", "G2_M2_N0", "G7_M2_N1"]
MTYPE = {"G1_M1_N0": "M1", "G6_M1_N1": "M1", "G2_M2_N0": "M2", "G7_M2_N1": "M2"}
TCOL = {"M1": MECH_LABEL, "M2": MECH_FEAT}
TICK = {"G1_M1_N0": "uniform\nshuffling", "G6_M1_N1": "nearest\nneighbour",
        "G2_M2_N0": "uniform\nshuffling", "G7_M2_N1": "nearest\nneighbour"}

house_style()
with plt.rc_context({"savefig.bbox": "standard"}):
    FW3, FH3 = 160.0, 66.0
    fig = plt.figure(figsize=(FW3 * MM, FH3 * MM))
    axa = fig.add_axes([12.5 / FW3, 17.5 / FH3, 59.0 / FW3, 39.0 / FH3])
    axb = fig.add_axes([95.0 / FW3, 17.5 / FH3, 63.5 / FW3, 39.0 / FH3])

    ax = axa
    labS = np.load(ROOT / "artifacts/Scene15/data.npz")["y"].ravel()
    CLS = np.unique(labS)
    for c, nm, col, ls, mk, dx in [
            ("G0_M0_N0", "random", NEUTRAL, "-", "o", -0.32),
            ("G1_M1_N0", "label-dependent", MECH_LABEL, "--", "s", 0.0),
            ("G2_M2_N0", "feature-dependent", MECH_FEAT, (0, (1.2, 1.2)), "^", 0.32)]:
        rr = []
        for sd in range(5):
            art = np.load(ROOT / f"artifacts/Scene15/{c}/seed{sd}.npz")
            miss = ~art["mask"][:, 1 - int(art["anchor"])]
            rr.append([miss[labS == k].mean() * 100 for k in CLS])
        y = np.sort(np.mean(rr, axis=0))
        ax.plot(np.arange(len(CLS)) + 1 + dx, y, color=col, ls=ls, lw=1.1, marker=mk,
                ms=3.6 if mk != "^" else 4.0, mfc=col, mec="white", mew=0.5, label=nm)
    ax.axhline(40, color=GREY, lw=0.6, ls=(0, (2, 1.6)))
    ax.text(0.6, 40.5, "marginal rate", fontsize=FS_NOTE, ha="left", va="bottom",
            color=GREY, style="italic")
    ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
    ax.set_xlim(0.4, len(CLS) + 0.6)
    ax.set_xlabel("class rank within each mechanism")
    ax.set_ylabel("per-class missing rate (%)")
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 1.02), handlelength=2.4, borderaxespad=0.1)
    fig.text(0.6 / FW3, (FH3 - 3.8) / FH3, "a", fontsize=FS_LETTER, fontweight="bold",
             va="baseline")
    fig.text(3.8 / FW3, (FH3 - 3.8) / FH3, "Same mean, different allocation (Scene15)",
             fontsize=FS_TITLE, fontweight="bold", va="baseline")

    ax = axb
    for j, c in enumerate(F4):
        v = [r["rho"] for r in rows if r["cell"] == c]
        tc = TCOL[MTYPE[c]]
        ax.boxplot([v], positions=[j], widths=0.5, showfliers=False, zorder=2,
                   patch_artist=True,
                   boxprops=dict(lw=0.8, edgecolor=tc, facecolor=light(tc, 0.85)),
                   medianprops=dict(color=tc, lw=1.4),
                   whiskerprops=dict(lw=0.8, color=tc), capprops=dict(lw=0.8, color=tc))
        sx = 63.0 * MM * 72 / 4.1
        sy = 38.5 * MM * 72 / 2.23
        placed = []
        for r in sorted((x for x in rows if x["cell"] == c), key=lambda x: x["rho"]):
            for dx in sorted(np.linspace(-0.40, 0.40, 161), key=abs):
                if all(np.hypot((dx - a) * sx, (r["rho"] - b) * sy) >= 3.6 for a, b in placed):
                    break
            else:
                raise RuntimeError("no room for a point in the swarm")
            placed.append((dx, r["rho"]))
            ax.scatter(j + dx, r["rho"], s=11, marker=DSTY[r["ds"]]["marker"], color=tc,
                       edgecolors="white", linewidths=0.4, zorder=3)
        k = sum(1 for x in v if (x < 0 if MTYPE[c] == "M1" else x > 0))
        ax.text(j, 1.03, f"{k}/{len(v)}", ha="center", va="bottom", fontsize=FS_TEXT,
                color=INK, fontweight="bold")
    ax.axhline(0, color=GREY, lw=0.6, ls=(0, (2, 1.6)), zorder=1)
    ax.set_xticks(range(4)); ax.set_xticklabels([TICK[c] for c in F4], linespacing=1.0)
    ax.tick_params(axis="x", length=0)
    for xg, s_ in ((0.5, r"$\rho<0$"), (2.5, r"$\rho>0$")):
        ax.text(xg, 1.21, s_, ha="center", va="bottom", fontsize=FS_NOTE, color=GREY)
    ax.set_xlim(-0.55, 3.55); ax.set_ylim(-1.05, 1.18)
    ax.set_yticks([-1, -0.5, 0, 0.5, 1])
    ax.set_yticklabels([num(v, 1 if v % 1 else 0) for v in (-1, -0.5, 0, 0.5, 1)])
    ax.spines["left"].set_bounds(-1, 1)
    ax.set_ylabel(r"$\rho$(class missing rate, class accuracy)")
    for (x0_, x1_), lab, col in (((-0.35, 1.35), "label-dependent", MECH_LABEL),
                                 ((1.65, 3.35), "feature-dependent", MECH_FEAT)):
        ax.annotate("", xy=(x0_, -0.205), xytext=(x1_, -0.205), xycoords=("data", "axes fraction"),
                    textcoords=("data", "axes fraction"),
                    arrowprops=dict(arrowstyle="-", color=col, lw=0.8))
        ax.text((x0_ + x1_) / 2, -0.24, lab, transform=ax.get_xaxis_transform(), ha="center",
                va="top", fontsize=FS_TEXT, color=col, fontweight="bold")
    h = [plt.Line2D([], [], ls="", marker=DSTY[d]["marker"], color=GREY, ms=4.2,
                    mec="white", mew=0.4) for d in DS]
    ax.legend(handles=h, labels=DS, loc="lower left", bbox_to_anchor=(0.0, 0.0),
              handletextpad=0.2, borderaxespad=0.2, ncol=3, columnspacing=0.9)
    fig.text(85.2 / FW3, (FH3 - 4.0) / FH3, "b", fontsize=FS_LETTER, fontweight="bold",
             va="baseline")
    fig.text(88.6 / FW3, (FH3 - 4.0) / FH3, "The majority sign differs by missing mechanism",
             fontsize=FS_TITLE, fontweight="bold", va="baseline")
    embolden(fig)
    fig.savefig(OUT / "Figure_04_fairness.pdf"); plt.close(fig)
print("figures 3 and 4 done")
for m in aucs:
    print(m, {SHORT[c]: round(v[0], 3) for c, v in aucs[m].items()})
