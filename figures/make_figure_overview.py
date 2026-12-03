import pathlib
exec(open(pathlib.Path(__file__).with_name("figures_common.py")).read())

from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch

REP = json.loads((ROOT / "control" / "reports" / "ctrl_first_report.json").read_text())
CD = json.loads((ROOT / "control" / "reports" / "class_damage.json").read_text())
DESC = REP["descriptors"]["Scene15"]
FIRST = CD["r=0.4, q=0.5"]["Scene15"]
R2 = [rec["fits"]["without X1 and X4"]["r2"] for blk in CD.values() for rec in blk.values()]

MIX = NEUTRAL
plt.rcParams["savefig.bbox"] = "standard"
house_style()
FW, FH = 160.0, 90.0
fig = plt.figure(figsize=(FW * MM, FH * MM))
fx = fig.transFigure
X_ = lambda mm_: mm_ / FW
Y_ = lambda mm_: mm_ / FH


def ftext(x, y, s, **kw):
    kw.setdefault("fontsize", FS_TEXT); kw.setdefault("color", INK)
    return fig.text(X_(x), Y_(y), s, **kw)


def farrow(x0, y0, x1, y1, color=LGREY, lw=0.85, ms=7):
    fig.patches.append(FancyArrowPatch((X_(x0), Y_(y0)), (X_(x1), Y_(y1)), transform=fx,
                       figure=fig, arrowstyle="-|>", mutation_scale=ms, color=color, lw=lw,
                       shrinkA=0, shrinkB=0, zorder=2))


WORDS = {7: "seven", 8: "eight", 9: "nine", 10: "ten"}
rend = fig.canvas.get_renderer()

QB = FH - 4.0
QA_FS = 7.7
q_lab = ftext(0.6, QB, "Question", fontsize=QA_FS, fontweight="bold", va="baseline")
a_lab = ftext(0.6, 10.4, "Answer", fontsize=QA_FS, fontweight="bold", va="baseline")
x_t = max(l_.get_window_extent(rend).x1 for l_ in (q_lab, a_lab)) / fig.bbox.width * FW + 2.4
ftext(x_t, QB, "At a fixed missing rate and noise ratio, which property of a wrong "
      "cross-view pair decides how much accuracy it costs?", fontsize=QA_FS, va="baseline")
hrule(fig, X_(0.6), X_(FW - 0.6), Y_(FH - 6.8))
hrule(fig, X_(0.6), X_(FW - 0.6), Y_(14.6))


def wrap(s, x0, x1, **kw):
    words, lines, cur = s.split(" "), [], ""
    probe = ftext(0, 0, "", **kw)
    for w_ in words:
        trial = (cur + " " + w_).strip()
        probe.set_text(trial)
        if probe.get_window_extent(rend).width / fig.bbox.width * FW > x1 - x0 and cur:
            lines.append(cur); cur = w_
        else:
            cur = trial
    probe.remove()
    return "\n".join(lines + [cur])


ANS = ("In the cells we measured, mainly whether it joins two classes: accuracy falls roughly "
       "linearly as the share of class-changing pairs rises "
       f"($R^2$ {min(R2):.2f}–{max(R2):.2f} over the fitted cells of all "
       f"{WORDS[len(R2)]} combinations); at a fixed share, the choice of partner still "
       "changes accuracy.")
ANSWER = ftext(x_t, 12.0, wrap(ANS, x_t, FW - 0.8, fontsize=QA_FS), fontsize=QA_FS,
               va="top", linespacing=1.28)
assert ANSWER.get_text().count("\n") == 1, "the answer must fit on two lines"
a_lab.set_y(Y_(12.0)); a_lab.set_va("top")

PX = [(0.0, 49.0), (53.5, 50.5), (108.5, 51.5)]
TB = FH - 11.8
for (x0, w), nxt in zip(PX[:-1], PX[1:]):
    farrow(x0 + w + 0.8, 48.0, nxt[0] - 0.8, 48.0)
TITLES = [("a", "Degrade at a fixed amount", None),
          ("b", "Separate class damage from similarity", "Scene15, measured before any method is run"),
          ("c", "Measure the cost against the true pairs",
           f"Scene15, {len(FIRST['methods'])} methods, 95% intervals over "
           f"{len(FIRST['cells']['G0_M0_N0']['change']['per_seed'])} seeds")]
for (x0, w), (l, t_, n_) in zip(PX, TITLES):
    ftext(x0 + 0.6, TB, l, fontsize=FS_LETTER, fontweight="bold", va="baseline")
    ftext(x0 + 3.4, TB, t_, fontsize=8.0, fontweight="bold", va="baseline")
    if n_:
        ftext(x0 + 0.6, TB - 4.2, n_, fontsize=7.0, color=GREY, style="italic",
              va="baseline")

axa = fig.add_axes([X_(0), Y_(15.0), X_(50.0), Y_(FH - 15.0 - 17.0)])
axa.set_xlim(0, 50); axa.set_ylim(15.0, FH - 17.0); axa.axis("off")
CLS = [0, 0, 0, 1, 1, 1, 2, 2]
CW_, CH_, PITCH = 6.6, 3.0, 3.85
ROW_TOP = FH - 25.4


def mini_table(cx, title, missing, swap, foot):
    a, b = swap
    col = WARM if CLS[a] != CLS[b] else COOL
    xs = [cx - 8.0, cx - 8.0 + CW_ + 1.2]
    axa.text(cx - 0.6, ROW_TOP + 5.0, title, ha="center", va="bottom", fontsize=FS_TEXT,
             color=INK, linespacing=1.15, fontweight="bold")
    for v, lab in enumerate(["view 1", "view 2"]):
        axa.text(xs[v] + CW_ / 2, ROW_TOP + 1.4, lab, ha="center", va="bottom",
                 fontsize=FS_NOTE, color=GREY)
    for i in range(8):
        y = ROW_TOP - CH_ - i * PITCH
        for v in range(2):
            if (i, v) in missing:
                axa.add_patch(FancyBboxPatch((xs[v], y), CW_, CH_,
                              boxstyle="round,pad=0,rounding_size=0.45", fc="white",
                              ec="#B0B0B0", lw=0.5, ls=(0, (1.6, 1.2))))
                continue
            src = i
            if v == 1 and i in swap:
                src = b if i == a else a
            wrong = v == 1 and i in swap
            axa.add_patch(FancyBboxPatch((xs[v], y), CW_, CH_,
                          boxstyle="round,pad=0,rounding_size=0.45",
                          fc=light(CLASS_FILL[CLS[src]], 0.25), ec=col if wrong else
                          CLASS_EDGE[CLS[src]], lw=1.1 if wrong else 0.5, zorder=3 if wrong else 2))
    ya, yb = (ROW_TOP - CH_ / 2 - k * PITCH for k in (a, b))
    xr = xs[1] + CW_ + 0.5
    axa.add_patch(FancyArrowPatch((xr, ya), (xr, yb), arrowstyle="<|-|>", mutation_scale=5,
                  color=col, lw=0.8, shrinkA=1.0, shrinkB=1.0,
                  connectionstyle=f"arc3,rad={-0.40 if abs(a - b) > 1 else -0.9}"))
    axa.text(cx - 0.6, ROW_TOP - CH_ - 7 * PITCH - 2.4, foot, ha="center", va="top",
             fontsize=FS_TEXT, color=col, linespacing=1.15)


mini_table(13.0, "random missing,\nuniform shuffling",
           missing={(0, 1), (5, 1), (2, 0), (6, 0)}, swap=(3, 7),
           foot="the exchange\njoins two classes")
mini_table(38.0, "label-dependent missing,\nnearest neighbour",
           missing={(0, 0), (1, 0), (3, 1), (5, 1)}, swap=(6, 7),
           foot="the exchange\nkeeps the class")
axa.text(26.2, 16.2, "Each copy has two missing entries per view\n"
         "and one exchange, which makes two wrong pairs.", fontsize=6.9, color=GREY,
         ha="center", va="bottom", style="italic", linespacing=1.2)

AXB = (PX[1][0] + 10.6, 24.4, 38.0, 41.0)
ax = fig.add_axes([X_(AXB[0]), Y_(AXB[1]), X_(AXB[2]), Y_(AXB[3])])
P = lambda c: (DESC[c]["cross_class_fraction"], DESC[c]["relative_partner_distance"])
grid = ["G4_M0_N1", "C1_M0_N1k5", "C2_M0_N1k25", "G0_M0_N0"]
gx, gy = zip(*[P(c) for c in grid])
ax.plot(gx, gy, color=MIX, lw=0.95, ls=(0, (3, 1.6)), zorder=2)
for c in grid:
    sq = c == "G0_M0_N0"
    ax.plot(*P(c), marker="s" if sq else "o", ms=3.8 if sq else 3.4, color=MIX, mec="white",
            mew=0.55, zorder=3)
ax.annotate("grid cells: rank\n$k=1, 5, 25$, uniform", xy=P("C1_M0_N1k5"),
            xytext=(0.31, 0.56), fontsize=6.6, color=MIX, ha="center", va="center",
            linespacing=1.06, arrowprops=dict(arrowstyle="-", color=MIX, lw=0.5, shrinkB=2.8))
CTRL = [
    ("X2_M0_XNN", "near\ncross-class", WARM, True, (0, -5.5), "center", "top"),
    ("X3_M0_Xrand", "random cross-class", WARM, False, (-3.5, 5.0), "right", "bottom"),
    ("X5_M0_SNN", "near same-class", COOL, True, (5.8, -2.5), "left", "center"),
    ("X4_M0_Srand", "random same-class", COOL, False, (5.8, -0.5), "left", "center"),
    ("X1_M0_CMrand", "class-matched\nrandom", MIX, False, (-5.5, 2.5), "right", "bottom")]
LAB = {}
for c, lab, col, near, off, ha, va in CTRL:
    ax.plot(*P(c), marker="o" if near else "D", ms=4.4 if near else 4.0, color=col,
            mfc=col if near else "white", mew=1.0, zorder=4)
    LAB[c] = ax.annotate(lab, xy=P(c), xytext=off, textcoords="offset points",
                         fontsize=6.9, color=col, ha=ha, va=va, linespacing=1.08)
ax.plot(0, 0, marker="*", ms=7.2, color=INK, mec="white", mew=0.45, zorder=4)
ax.annotate("true pairs", xy=(0, 0), xytext=(5.8, 1.8), textcoords="offset points",
            fontsize=6.9, color=INK, va="center")
x2, x3, x5 = P("X2_M0_XNN"), P("X3_M0_Xrand"), P("X5_M0_SNN")
GUIDE = dict(color="#9A9A9A", lw=0.45, ls=(0, (1, 1.2)), zorder=1)
XC, YC = 1.10, 0.16
ARW = dict(arrowstyle="<|-|>", color=INK, lw=0.65, mutation_scale=5, shrinkA=0, shrinkB=0)
ax.annotate("", xy=(XC, x3[1]), xytext=(XC, x2[1]), arrowprops=ARW)
for xx_, yy_ in (x2, x3):
    ax.plot([xx_ + 0.04, XC], [yy_, yy_], **GUIDE)
ax.text(XC + 0.038, (x2[1] + x3[1]) / 2, "distance, at equal\nclass damage", fontsize=7.0,
        rotation=90, va="center", ha="left", color=INK, linespacing=1.02)
ax.annotate("", xy=(x2[0], YC), xytext=(x5[0], YC), arrowprops=ARW)
ax.set_xlim(-0.08, 1.29); ax.set_ylim(-0.10, 1.22)
fig.canvas.draw()
lab_bottom = ax.transData.inverted().transform(
    LAB["X2_M0_XNN"].get_window_extent(fig.canvas.get_renderer()).p0)[1]
ax.plot([x5[0], x5[0]], [YC, x5[1] - 0.045], **GUIDE)
ax.plot([x2[0], x2[0]], [YC, lab_bottom - 0.015], **GUIDE)
ax.text(0.50, YC - 0.032, "class, at similar distance", fontsize=7.0, ha="center",
        va="top", color=INK)
ax.set_xticks([0, 0.5, 1]); ax.set_yticks([0, 0.5, 1])
ax.set_xticklabels(["0", "0.5", "1"]); ax.set_yticklabels(["0", "0.5", "1"])
ax.spines["bottom"].set_bounds(0, 1); ax.spines["left"].set_bounds(0, 1)
ax.set_xlabel("cross-class fraction")
ax.set_ylabel("relative partner distance")

AXC = (PX[2][0] + 11.4, 24.4, 39.2, 41.0)
ax = fig.add_axes([X_(AXC[0]), Y_(AXC[1]), X_(AXC[2]), Y_(AXC[3])])
ax.axhline(0, color=GREY, lw=0.65, ls=(0, (2, 1.6)), zorder=1)
ax.text(1.23, 0.5, "true pairs", fontsize=7.0, color=INK, ha="right", va="bottom")
STYLE = {"X2_M0_XNN": (WARM, "o", True), "X3_M0_Xrand": (WARM, "D", False),
         "X5_M0_SNN": (COOL, "o", True), "X4_M0_Srand": (COOL, "D", False),
         "X1_M0_CMrand": (MIX, "D", False), "G4_M0_N1": (MIX, "o", True),
         "G0_M0_N0": (MIX, "s", True)}
fit = FIRST["fits"]["without X1 and X4"]
OUT_OF_FIT = ("X1_M0_CMrand", "X4_M0_Srand")
xs_fit = [v["cross_class_fraction"] for c, v in FIRST["cells"].items() if c not in OUT_OF_FIT]
xx = np.array([min(xs_fit), max(xs_fit)])
ax.plot(xx, fit["intercept"] + fit["slope"] * xx, color=INK, lw=1.1, zorder=2)
XC_ = {c: v["cross_class_fraction"] for c, v in FIRST["cells"].items()}
XD = dict(XC_)
for c in XC_:
    twins = sorted((d for d in XC_ if abs(XC_[d] - XC_[c]) < 0.02), key=lambda d: STYLE[d][2])
    if len(twins) == 2 and c == twins[0]:
        mid = (XC_[twins[0]] + XC_[twins[1]]) / 2
        mid = min(max(mid, 0.028), 1 - 0.028)
        XD[twins[1]], XD[twins[0]] = mid - 0.028, mid + 0.028
for c, v in FIRST["cells"].items():
    col, mk, filled = STYLE[c]
    ch = v["change"]
    ax.errorbar(XD[c], ch["mean"],
                yerr=[[ch["mean"] - ch["lo"]], [ch["hi"] - ch["mean"]]], fmt=mk,
                ms=4.2 if mk != "D" else 3.8, color=col, mfc=col if filled else "white",
                mew=1.0, elinewidth=0.75, capsize=0, zorder=4)
G0 = FIRST["cells"]["G0_M0_N0"]
ax.annotate("uniform\nshuffling", xy=(XD["G0_M0_N0"], G0["change"]["mean"]),
            xytext=(0.66, -11.1), fontsize=7.0, color=MIX, ha="center", va="center",
            linespacing=1.1, arrowprops=dict(arrowstyle="-", color=MIX, lw=0.5, shrinkB=3.2))
X4 = FIRST["cells"]["X4_M0_Srand"]
ax.text(0.11, X4["change"]["mean"] + 0.5, "random same-class partners:\nabove the true pairs",
        fontsize=7.0, color=COOL, va="bottom", linespacing=1.1)
ax.text(0.03, -8.5, f"least-squares line\n$R^2$ = {fit['r2']:.2f}", fontsize=7.0,
        color=INK, linespacing=1.15)
KY = TB - 8.8
for k_, col in enumerate((MIX, COOL)):
    fig.lines.append(Line2D([X_(PX[2][0] + 1.8 + 2.6 * k_)], [Y_(KY + 0.85)], marker="D",
                            ms=3.4, mfc="white", mec=col, mew=0.95, ls="",
                            transform=fig.transFigure))
ftext(PX[2][0] + 6.6, KY, "left out of the least-squares line", fontsize=7.0,
      va="baseline", fontweight="bold")
ax.set_xlim(-0.08, 1.24); ax.set_ylim(-13.2, 8.0)
ax.set_xticks([0, 0.5, 1]); ax.set_xticklabels(["0", "0.5", "1"])
ax.set_yticks([-10, -5, 0, 5])
ax.set_yticklabels([num(v, 0) for v in (-10, -5, 0, 5)])
ax.spines["bottom"].set_bounds(0, 1)
ax.set_xlabel("cross-class fraction")
ax.set_ylabel("change in accuracy (points)")

for a_ in fig.axes:
    a_.set_zorder(5); a_.patch.set_alpha(0)
embolden(fig)
fig.canvas.draw()
_r = fig.canvas.get_renderer()
_bb = ANSWER.get_window_extent(_r).transformed(fig.transFigure.inverted())
if _bb.x1 > 1 - X_(0.6) or _bb.y0 < Y_(1.0) or _bb.y1 > Y_(14.2):
    raise SystemExit(f"answer text leaves its band: {_bb}")
for t_ in fig.texts:
    bb = t_.get_window_extent(_r).transformed(fig.transFigure.inverted())
    if bb.x1 > 1.0 or bb.x0 < 0:
        raise SystemExit(f"text leaves the figure: {t_.get_text()!r}")
fig.savefig(OUT / "Figure_overview.pdf", bbox_inches=None, pad_inches=0)
fig.savefig(OUT / "Figure_overview.png", dpi=300, bbox_inches=None, pad_inches=0)
plt.close(fig)
print("overview figure done")
