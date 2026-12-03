import pathlib
exec(open(pathlib.Path(__file__).with_name("figures_common.py")).read())

import matplotlib.patheffects as pe
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

plt.rcParams["savefig.bbox"] = "standard"
house_style()
MIX = NEUTRAL
REP = ROOT / "control" / "reports"
CD = json.loads((REP / "class_damage.json").read_text())
REPORTS = {(0.4, 0.5, "first"): json.loads((REP / "ctrl_first_report.json").read_text()),
           (0.2, 0.5, "r20"): json.loads((REP / "ctrl_r20_report.json").read_text()),
           (0.2, 0.25, "r20q25"): json.loads((REP / "ctrl_r20q25_report.json").read_text()),
           (0.4, 0.5, "ds2"): json.loads((REP / "ctrl_ds2_report.json").read_text())}
LABEL2KEY = {"r=0.4, q=0.5": (0.4, 0.5, "first"), "r=0.2, q=0.5": (0.2, 0.5, "r20"),
             "r=0.2, q=0.25": (0.2, 0.25, "r20q25"), "new datasets, r=0.4": (0.4, 0.5, "ds2")}
ORDER = ["Scene15", "Reuters", "LandUse21", "NoisyMNIST", "Caltech101"]
SET_ORDER = [(0.4, 0.5), (0.2, 0.5), (0.2, 0.25)]

ROWS = []
for ds in ORDER:
    for lab, blk in CD.items():
        if ds in blk:
            key = LABEL2KEY[lab]
            ROWS.append(dict(ds=ds, r=key[0], q=key[1], rec=blk[ds],
                             rep=REPORTS[key], nm=len(blk[ds]["methods"])))
ROWS.sort(key=lambda d: (ORDER.index(d["ds"]), SET_ORDER.index((d["r"], d["q"]))))
WORDS = {7: "seven", 8: "eight", 9: "nine", 10: "ten"}

ROW_BAND = "#F3F6FA"
SEP_RULE = "#C5CFDC"


def ci(ax, y, ch, color, lw=1.25, z=3):
    ax.plot([ch["lo"], ch["hi"]], [y, y], color=color, lw=lw, solid_capstyle="butt", zorder=z)


def minus_ticks(ax, ticks, nd=0):
    ax.set_xticks(ticks); ax.set_xticklabels([num(v, nd) for v in ticks])


def row_layout(rows, gap=0.35):
    ys, prev = [], None
    for d in rows:
        ys.append(0.0 if prev is None else ys[-1] - 1.0 - (gap if d["ds"] != prev else 0.0))
        prev = d["ds"]
    return ys, min(ys) - 0.6, max(ys) + 0.6


class RowFig:
    W = 160.0

    def __init__(self, rows, pitch_pt, top_mm, bottom_mm, gap=0.36):
        self.rows = rows
        self.ys, self.ylo, self.yhi = row_layout(rows, gap)
        self.pitch = pitch_pt
        self.ax_h = (self.yhi - self.ylo) * pitch_pt / 72 * 25.4
        self.bottom = bottom_mm
        self.H = bottom_mm + self.ax_h + top_mm
        self.fig = plt.figure(figsize=(self.W * MM, self.H * MM))

    def fy(self, y):
        return self.bottom + (y - self.ylo) * self.pitch / 72 * 25.4

    def axes(self, x_mm, w_mm):
        ax = self.fig.add_axes([x_mm / self.W, self.bottom / self.H, w_mm / self.W,
                                self.ax_h / self.H])
        ax.set_ylim(self.ylo, self.yhi); ax.set_yticks([])
        for s in ("left", "right", "top"):
            ax.spines[s].set_visible(False)
        ax.set_zorder(5); ax.patch.set_alpha(0)
        return ax

    def text(self, x_mm, y_mm, s, **kw):
        kw.setdefault("fontsize", FS_TEXT); kw.setdefault("color", INK)
        return self.fig.text(x_mm / self.W, y_mm / self.H, s, **kw)

    def zebra_bands(self, x0=0.6, x1=159.4, band_h=0.92):
        h_mm = band_h * self.pitch / 72 * 25.4
        for i, y in enumerate(self.ys):
            if i % 2 == 1:
                y0_mm = self.fy(y - band_h / 2)
                self.fig.patches.append(Rectangle(
                    (x0 / self.W, y0_mm / self.H), (x1 - x0) / self.W, h_mm / self.H,
                    fc=ROW_BAND, ec="none", zorder=0, figure=self.fig,
                    transform=self.fig.transFigure))

    def separators(self, x0=0.6, x1=159.4):
        for i in range(1, len(self.rows)):
            if self.rows[i]["ds"] != self.rows[i - 1]["ds"]:
                y = self.fy((self.ys[i] + self.ys[i - 1]) / 2)
                hrule(self.fig, x0 / self.W, x1 / self.W, y / self.H, color=SEP_RULE, lw=0.6)

    def label_rows(self, x_ds, x_set):
        prev = None
        for y, d in zip(self.ys, self.rows):
            if d["ds"] != prev:
                self.text(x_ds, self.fy(y), d["ds"], fontweight="bold", va="center",
                          fontsize=FS_LABEL)
                prev = d["ds"]
            self.text(x_set, self.fy(y), rf"$\mathbfit{{r}}$ = {d['r']}, "
                      rf"$\mathbfit{{q}}$ = {d['q']}", ha="right", va="center",
                      color=GREY, fontweight="bold")

    def legend(self, y_keys_mm, keys, note=None, y_note_mm=None, kg=1.3, ks=4.0):
        fig = self.fig; rend = fig.canvas.get_renderer()
        wmm = lambda t_: t_.get_window_extent(rend).width / fig.bbox.width * self.W
        if note:
            yn = y_note_mm if y_note_mm is not None else max(1.2, y_keys_mm - 3.8)
            self.text(self.W / 2, yn, note, fontsize=FS_NOTE, color=GREY, style="italic",
                      ha="center", va="baseline")
        labs = [self.text(0, y_keys_mm, lab, va="baseline", fontweight="bold")
                for _, lab, _ in keys]
        span = sum(w + kg + wmm(l_) for (_, _, w), l_ in zip(keys, labs)) + ks * (len(labs) - 1)
        x = (self.W - span) / 2
        if x < 0.8:
            raise RuntimeError(f"legend strip too wide: span={span:.1f} mm")
        for (draw, _, w), l_ in zip(keys, labs):
            draw(x, x + w, y_keys_mm + 0.9)
            l_.set_x((x + w + kg) / self.W)
            x += w + kg + wmm(l_) + ks

    def key_marker(self, **kw):
        return lambda x0, x1, y: self.fig.lines.append(
            Line2D([(x0 + x1) / 2 / self.W], [y / self.H], ls="",
                   transform=self.fig.transFigure, **kw))

    def key_line(self, **kw):
        return lambda x0, x1, y: self.fig.lines.append(
            Line2D([x0 / self.W, x1 / self.W], [y / self.H] * 2,
                   transform=self.fig.transFigure, **kw))


def check_inside(fig):
    fig.canvas.draw(); r = fig.canvas.get_renderer()
    for t_ in fig.texts + [t for a in fig.axes for t in a.texts]:
        if t_.get_visible() and t_.get_text():
            bb = t_.get_window_extent(r)
            if bb.x0 < -0.5 or bb.x1 > fig.bbox.width + 0.5 or bb.y0 < -0.5 or bb.y1 > fig.bbox.height + 0.5:
                raise SystemExit(f"text leaves the figure: {t_.get_text()!r}")


n_seeds = len(ROWS[0]["rec"]["cells"]["G0_M0_N0"]["change"]["per_seed"])
SEED_NOTE = f"Means and 95% intervals over {n_seeds} seeds"

U_EDGE = "#123E6B"
BAR_U_FILL = light(WARM, 0.20)
BAR_N_FILL = light(WARM, 0.48)
CELL4 = {"G0_M0_N0": dict(mk="s", ms=4.7, fc=COOL, ec=U_EDGE, line=COOL, side=+1,
                          dot_fc=light(COOL, 0.50), dot_ec=light(COOL, 0.12),
                          bar_fc=BAR_U_FILL, name="uniform shuffling"),
         "G4_M0_N1": dict(mk="o", ms=5.1, fc=COOL_LIGHT, ec=COOL, line=COOL_MID, side=-1,
                          dot_fc=light(COOL, 0.68), dot_ec=light(COOL, 0.22),
                          bar_fc=BAR_N_FILL, name="nearest neighbour")}
P4 = 18.8
OFF_PT = 2.65
R = RowFig(ROWS, P4, top_mm=5.4, bottom_mm=15.6, gap=0.35)
fig = R.fig
AX0, AW0 = 37.8, 90.0
AX1, AW1 = 133.5, 25.0
ax = R.axes(AX0, AW0); axb = R.axes(AX1, AW1)
XMIN, XMAX = -18.2, 10.4
PT_X = AW0 * MM * 72 / (XMAX - XMIN)
OFF = {c_: v["side"] * OFF_PT / P4 for c_, v in CELL4.items()}
R.zebra_bands()
R.separators()
R.label_rows(0.6, AX0 - 2.0)
ax.axvline(0, color=GREY, lw=0.65, ls=(0, (2, 1.6)), zorder=1)
TOP4 = R.bottom + R.ax_h
R.text(AX0 + 0.4, TOP4 + 1.1, "← lower than true pairs", fontsize=FS_NOTE, color=GREY,
       ha="left", va="baseline", style="italic")
R.text(AX0 + AW0 * (0 - XMIN) / (XMAX - XMIN), TOP4 + 1.1, "true pairs",
       fontsize=FS_NOTE, color=INK, ha="center", va="baseline")

DOT_MS = 2.3
DOTS = []
for y, d in zip(R.ys, ROWS):
    cells = d["rec"]["cells"]
    BIG = [(cells[c_]["change"]["mean"] * PT_X, (y + OFF[c_]) * P4, st_["ms"] / 2)
           for c_, st_ in CELL4.items() if cells[c_]["change"]["mean"] > XMIN]
    if len(d["rec"]["methods"]) > 1:
        for c_, st_ in CELL4.items():
            vals = sorted(v["mean"] for m, v in cells[c_]["by_method"].items()
                          if m in d["rec"]["methods"] and XMIN < v["mean"] < XMAX)
            for xm in vals:
                for level in range(2):
                    yd = y + OFF[c_] + st_["side"] * (2.95 + 2.4 * level) / P4
                    if (all(np.hypot(xm * PT_X - a, yd * P4 - b) >= 2.35 for a, b in DOTS) and
                            all(np.hypot(xm * PT_X - a, yd * P4 - b) >= r_ + DOT_MS / 2 + 0.85
                                for a, b, r_ in BIG)):
                        break
                else:
                    raise RuntimeError("method means need a third level")
                assert abs(yd - y) * P4 + DOT_MS / 2 <= P4 / 2, "method mean leaves its row"
                DOTS.append((xm * PT_X, yd * P4))
                ax.plot(xm, yd, "o", ms=DOT_MS, mfc=st_["dot_fc"], mec=st_["dot_ec"],
                        mew=0.45, zorder=2.5)
    for c_, st_ in CELL4.items():
        cell = cells[c_]; ch = cell["change"]; yy = y + OFF[c_]
        if ch["mean"] < XMIN:
            ax.plot(XMIN + 0.35, yy, marker="<", ms=5.0, mfc=st_["fc"], mec=st_["ec"],
                    mew=0.75, zorder=4, clip_on=False)
            meth = ", ".join(f"{m} {num(v['mean'])}" for m, v in sorted(cell["by_method"].items())
                             if m in d["rec"]["methods"])
            ax.annotate(f"uniform shuffling {num(ch['mean'])} [{num(ch['lo'])}, "
                        f"{num(ch['hi'])}]; {meth}", xy=(XMIN + 0.35, yy), xytext=(4.8, 0.3),
                        textcoords="offset points", fontsize=6.3, color=INK,
                        va="bottom", zorder=3.5,
                        bbox=dict(boxstyle="round,pad=0.18,rounding_size=0.18",
                                  fc="#F8FAFC", ec="#CBD5E1", lw=0.5))
        else:
            ci(ax, yy, ch, st_["line"], lw=1.25)
            ax.plot(ch["mean"], yy, marker=st_["mk"], ms=st_["ms"] + 1.3, mfc="white",
                    mec="none", zorder=3.6)
            ax.plot(ch["mean"], yy, marker=st_["mk"], ms=st_["ms"], mfc=st_["fc"],
                    mec=st_["ec"], mew=0.75, zorder=4)
        bh = 2.75 / P4
        axb.add_patch(Rectangle((0, yy - bh / 2), cell["cross_class_fraction"], bh,
                                fc=st_["bar_fc"], ec=WARM, lw=0.65, zorder=3))
ax.set_xlim(XMIN, XMAX); minus_ticks(ax, [-15, -10, -5, 0, 5, 10])
ax.set_xlabel("change in accuracy against the true pairs (points)")
ax.xaxis.grid(True, color="#E2E8F0", lw=0.5)
axb.axvline(0, color="#64748B", lw=0.6, zorder=2)
axb.set_xlim(0, 1.0); axb.set_xticks([0, 0.5, 1]); axb.set_xticklabels(["0", "0.5", "1"])
axb.set_xlabel("cross-class fraction")
axb.xaxis.grid(True, color="#E2E8F0", lw=0.5)
U, N_ = CELL4["G0_M0_N0"], CELL4["G4_M0_N1"]


def key_bars4(x0, x1, y):
    fig.patches.append(Rectangle((x0 / R.W, (y + 0.15) / R.H), (x1 - x0) / R.W,
                                 0.95 / R.H, fc=BAR_U_FILL, ec=WARM, lw=0.55,
                                 figure=fig, transform=fig.transFigure))
    fig.patches.append(Rectangle((x0 / R.W, (y - 1.05) / R.H), (x1 - x0) * 0.65 / R.W,
                                 0.95 / R.H, fc=BAR_N_FILL, ec=WARM, lw=0.55,
                                 figure=fig, transform=fig.transFigure))


R.legend(4.1, [
    (R.key_marker(marker="s", ms=U["ms"], mfc=U["fc"], mec=U["ec"], mew=0.75),
     "uniform shuffling", 3.2),
    (R.key_marker(marker="o", ms=N_["ms"], mfc=N_["fc"], mec=N_["ec"], mew=0.75),
     "nearest neighbour", 3.2),
    (R.key_marker(marker="o", ms=DOT_MS, mfc=U["dot_fc"], mec=U["dot_ec"], mew=0.45),
     "one method", 2.4),
    (key_bars4, "wrong pairs joining two classes", 4.8)],
    note=SEED_NOTE, y_note_mm=0.8, ks=3.4)
embolden(fig)
check_inside(fig)
fig.savefig(OUT / "Figure_cost_two_cells.pdf"); fig.savefig(OUT / "Figure_cost_two_cells.png", dpi=300)
plt.close(fig)

STY = {(0.4, 0.5): dict(color="#1B569E", fill="#1B569E", edge="#0F3566",
                        whisker=light("#1B569E", 0.22), marker="o", ls="-", ms=4.3),
       (0.2, 0.5): dict(color="#4C9ED9", fill="#7CC2F2", edge="#1B569E",
                        whisker=light("#4C9ED9", 0.18), marker="s", ls="--", ms=3.9),
       (0.2, 0.25): dict(color="#4A525D", fill="#5E6875", edge="#22272E",
                         whisker=light("#4A525D", 0.22), marker="^",
                         ls=(0, (1.3, 1.4)), ms=4.5)}
RQ = lambda r, q: rf"$\mathbfit{{r}}$ = {r}, $\mathbfit{{q}}$ = {q}"
HOLLOW = ("X1_M0_CMrand", "X4_M0_Srand")
LEADER_COL = "#8A94A6"
CARD_FC, CARD_EC = "#F6F8FB", "#CFD8E3"
by_ds = defaultdict(list)
for d in ROWS:
    by_ds[d["ds"]].append(d)


def spread_x(items, sx, sy, dom, cap=0.088):
    def spans(i, j):
        return items[i]["lo"] - 2.6 / sy < items[j]["m"] < items[i]["hi"] + 2.6 / sy

    def need(i, j):
        if abs(items[i]["m"] - items[j]["m"]) * sy < 5.6:
            return 5.4 / sx
        if spans(i, j) or spans(j, i):
            return 3.9 / sx
        if items[i]["lo"] < items[j]["hi"] and items[j]["lo"] < items[i]["hi"]:
            return 2.2 / sx
        return 0.0

    order = sorted(range(len(items)), key=lambda i: (round(items[i]["x"], 3), items[i]["rank"]))
    pos = [it["x"] for it in items]
    lo = [max(it["x"] - cap, dom[0]) for it in items]
    hi = [min(it["x"] + cap, dom[1]) for it in items]
    for _ in range(600):
        moved = False
        for ia, i in enumerate(order):
            for j in order[ia + 1:]:
                g, d_ = need(i, j), pos[j] - pos[i]
                if d_ < g - 1e-6:
                    pos[i] -= (g - d_) / 2; pos[j] += (g - d_) / 2; moved = True
                    pos[i] = min(max(pos[i], lo[i]), hi[i])
                    pos[j] = min(max(pos[j], lo[j]), hi[j])
        if not moved:
            break

    for i, it in enumerate(items):
        dx_pt = (pos[i] - it["x"]) * sx
        min_pt = it["s"]["ms"] / 2 + 1.15
        if 1e-6 < abs(dx_pt) < min_pt:
            can_snap = all(
                abs(it["x"] - pos[j]) >= need(min(i, j), max(i, j)) - 0.15 / sx
                for j in range(len(items)) if j != i
            )
            if can_snap:
                pos[i] = it["x"]
            else:
                sgn = -1.0 if dx_pt < 0 else 1.0
                cand = min(max(it["x"] + sgn * min_pt / sx, lo[i]), hi[i])
                pos[i] = cand

    for _ in range(300):
        moved = False
        for ia, i in enumerate(order):
            for j in order[ia + 1:]:
                g, d_ = need(i, j), pos[j] - pos[i]
                if d_ < g - 1e-6:
                    pos[i] -= (g - d_) / 2; pos[j] += (g - d_) / 2; moved = True
                    pos[i] = min(max(pos[i], lo[i]), hi[i])
                    pos[j] = min(max(pos[j], lo[j]), hi[j])
        if not moved:
            break
    return [min(max(p_, l_), h_) for p_, l_, h_ in zip(pos, lo, hi)]


FW5, FH5 = 160.0, 93.0
fig = plt.figure(figsize=(FW5 * MM, FH5 * MM))
T5 = lambda x, y, s, **kw: fig.text(x / FW5, y / FH5, s, **{"fontsize": FS_TEXT,
                                                            "color": INK, **kw})
LINE_HALO = [pe.Stroke(linewidth=2.5, foreground="white"), pe.Normal()]


def assert_box_clear(ax, box_mm, ds):
    bb = fig.transFigure.transform([[box_mm[0] / FW5, box_mm[1] / FH5],
                                    [(box_mm[0] + box_mm[2]) / FW5,
                                     (box_mm[1] + box_mm[3]) / FH5]])
    for ln in ax.lines:
        xy = ax.transData.transform(np.column_stack(ln.get_data()).astype(float))
        pts = np.vstack([a + (b - a) * f for a, b in zip(xy[:-1], xy[1:])
                         for f in np.linspace(0, 1, 50)] or [xy])
        pad = ((ln.get_markersize() / 2) * fig.dpi / 72
               if ln.get_marker() not in (None, "None", "", " ") else 0)
        inside = ((pts[:, 0] > bb[0, 0] - pad) & (pts[:, 0] < bb[1, 0] + pad) &
                  (pts[:, 1] > bb[0, 1] - pad) & (pts[:, 1] < bb[1, 1] + pad))
        assert not inside.any(), f"{ds}: plotted mark runs into stat card ({ln})"


def class_panel(ds, rect, ylabel, y_pad_hi=None, y_pad_lo=None):
    x0, y0, w, h = rect
    nm = by_ds[ds][0]["nm"]
    T5(x0, y0 + h + 2.5, ds, fontsize=FS_TITLE, fontweight="bold", va="baseline")
    T5(x0 + w, y0 + h + 2.5, f"{nm} method{'s' if nm > 1 else ''}", fontsize=FS_NOTE,
       color=GREY, ha="right", va="baseline", style="italic")
    ax = fig.add_axes([x0 / FW5, y0 / FH5, w / FW5, h / FH5])
    ax.axhline(0, color=GREY, lw=0.65, ls=(0, (2, 1.6)), zorder=1)
    sets = sorted(by_ds[ds], key=lambda d: SET_ORDER.index((d["r"], d["q"])))
    items = []
    for d in sets:
        key = (d["r"], d["q"]); s = STY[key]
        fit = d["rec"]["fits"]["without X1 and X4"]
        xs_fit = [v["cross_class_fraction"] for c, v in d["rec"]["cells"].items()
                  if c not in HOLLOW]
        xx = np.array([min(xs_fit), max(xs_fit)])
        ax.plot(xx, fit["intercept"] + fit["slope"] * xx, color=s["color"], ls=s["ls"],
                lw=1.35, zorder=2, path_effects=LINE_HALO)
        for c, v in d["rec"]["cells"].items():
            ch = v["change"]
            items.append(dict(x=v["cross_class_fraction"], m=ch["mean"], lo=ch["lo"],
                              hi=ch["hi"], s=s, hollow=c in HOLLOW,
                              rank=2 * SET_ORDER.index(key) + (c in HOLLOW)))
    XL = (-0.07, 1.11)
    lo_ = min(min(it["lo"] for it in items), 0.0)
    hi_ = max(max(it["hi"] for it in items), 0.0)
    if y_pad_lo is not None:
        lo_ = min(lo_, y_pad_lo)
    if y_pad_hi is not None:
        hi_ = max(hi_, y_pad_hi)
    YL = (lo_ - 0.055 * (hi_ - lo_), hi_ + 0.055 * (hi_ - lo_))
    ax.set_ylim(*YL)
    sx = w * MM * 72 / (XL[1] - XL[0])
    sy = h * MM * 72 / (YL[1] - YL[0])
    xs_disp = spread_x(items, sx, sy, (XL[0] + 0.032, XL[1] - 0.028))
    tick_half = 1.55 / sy
    for it, x in zip(items, xs_disp):
        s = it["s"]
        dx_pt = abs(x - it["x"]) * sx
        if dx_pt > 1e-4:
            sgn = 1.0 if it["x"] > x else -1.0
            x_start = x + sgn * min(dx_pt * 0.85, (s["ms"] / 2 + 0.35)) / sx
            ax.plot([x_start, it["x"]], [it["m"]] * 2, color=LEADER_COL, lw=0.55,
                    zorder=2.4, solid_capstyle="butt")
            ax.plot([it["x"], it["x"]], [it["m"] - tick_half, it["m"] + tick_half],
                    color=LEADER_COL, lw=0.7, zorder=2.4, solid_capstyle="butt")
        ax.plot([x, x], [it["lo"], it["hi"]], color=s["whisker"], lw=0.9, zorder=2.8,
                solid_capstyle="butt")
        ax.plot(x, it["m"], marker=s["marker"], ms=s["ms"] + 1.2, mec="none",
                mfc="white", zorder=3.6)
        ax.plot(x, it["m"], marker=s["marker"], ms=s["ms"], mec=s["edge"],
                mew=0.95 if it["hollow"] else 0.65,
                mfc="white" if it["hollow"] else s["fill"], zorder=4)
    ax.set_xlim(*XL); ax.set_xticks([0, 0.5, 1]); ax.set_xticklabels(["0", "0.5", "1"])
    ax.spines["bottom"].set_bounds(0, 1)
    ax.yaxis.set_major_locator(plt.MaxNLocator(nbins=5, steps=[1, 2, 5, 10], integer=True))
    yt = [v for v in ax.get_yticks() if YL[0] <= v <= YL[1]]
    nd = 1 if any(abs(v - round(v)) > 1e-9 for v in yt) else 0
    ax.set_yticks(yt); ax.set_yticklabels([num(v, nd) for v in yt])
    ax.set_xlabel("cross-class fraction")
    if ylabel:
        ax.set_ylabel("change in accuracy (points)")
    return ax, sets


TOP, TW5 = (55.4, 31.6), 68.0
for x0, ds, yl, yhi in ((11.5, "Scene15", True, 12.6), (90.5, "Reuters", False, None)):
    ax, sets = class_panel(ds, (x0, TOP[0], TW5, TOP[1]), ylabel=yl, y_pad_hi=yhi)
    cw, ch_card = 21.8, 3.3 * len(sets) + 3.6
    bx = x0 + TW5 - cw - 0.6
    by = TOP[0] + TOP[1] - ch_card - 0.5
    box = (bx, by, cw, ch_card)
    assert_box_clear(ax, box, ds)
    fig.patches.append(Rectangle((bx / FW5, by / FH5), cw / FW5, ch_card / FH5,
                                 fc=CARD_FC, ec=CARD_EC, lw=0.5, zorder=1.5,
                                 figure=fig, transform=fig.transFigure))
    ty = by + ch_card - 2.6
    T5(bx + 13.4, ty, "slope", ha="right", va="baseline", fontsize=FS_NOTE, color=GREY,
       fontweight="bold")
    T5(bx + cw - 1.2, ty, r"$\mathbfit{R}^{\mathbf{2}}$", ha="right", va="baseline",
       fontsize=FS_NOTE, color=GREY)
    for j, d in enumerate(sets):
        s = STY[(d["r"], d["q"])]; fit = d["rec"]["fits"]["without X1 and X4"]
        yj = ty - 3.3 * (j + 1)
        fig.lines.append(Line2D([(bx + 1.0) / FW5, (bx + 5.8) / FW5],
                                [(yj + 0.85) / FH5] * 2, color=s["color"], ls=s["ls"],
                                lw=1.25, transform=fig.transFigure))
        fig.lines.append(Line2D([(bx + 3.4) / FW5], [(yj + 0.85) / FH5],
                                marker=s["marker"], ms=s["ms"] * 0.88, mfc=s["fill"],
                                mec=s["edge"], mew=0.6, ls="", transform=fig.transFigure))
        T5(bx + 13.4, yj, num(fit["slope"]), ha="right", va="baseline")
        T5(bx + cw - 1.2, yj, f"{fit['r2']:.2f}", ha="right", va="baseline")

LOW_Y, LOW_H, LOW_W = 16.5, 26.8, 41.2
for x0, ds, yl, ylo in ((11.5, "LandUse21", True, -8.0),
                        (64.4, "NoisyMNIST", False, -42.0),
                        (117.3, "Caltech101", False, -13.0)):
    ax, sets = class_panel(ds, (x0, LOW_Y, LOW_W, LOW_H), ylabel=yl, y_pad_lo=ylo)
    fit = sets[0]["rec"]["fits"]["without X1 and X4"]
    s0 = STY[(sets[0]["r"], sets[0]["q"])]
    cw, ch_card = 29.6, 4.4
    bx, by = x0 + 1.2, LOW_Y + 1.1
    assert_box_clear(ax, (bx, by, cw, ch_card), ds)
    fig.patches.append(Rectangle((bx / FW5, by / FH5), cw / FW5, ch_card / FH5,
                                 fc=CARD_FC, ec=CARD_EC, lw=0.5, zorder=1.5,
                                 figure=fig, transform=fig.transFigure))
    ym = by + 1.35
    fig.lines.append(Line2D([(bx + 1.0) / FW5, (bx + 5.2) / FW5], [(ym + 0.85) / FH5] * 2,
                            color=s0["color"], ls=s0["ls"], lw=1.25,
                            transform=fig.transFigure))
    fig.lines.append(Line2D([(bx + 3.1) / FW5], [(ym + 0.85) / FH5], marker=s0["marker"],
                            ms=s0["ms"] * 0.85, mfc=s0["fill"], mec=s0["edge"], mew=0.6,
                            ls="", transform=fig.transFigure))
    T5(bx + 6.4, ym, f"slope {num(fit['slope'])},  $R^2$ {fit['r2']:.2f}",
       fontsize=FS_NOTE, color=INK, va="baseline")


def key_setting(s, hollow=False):
    def draw(x0, x1, y):
        if not hollow:
            fig.lines.append(Line2D([x0 / FW5, x1 / FW5], [y / FH5] * 2, color=s["color"],
                                    ls=s["ls"], lw=1.3, transform=fig.transFigure))
        fig.lines.append(Line2D([(x0 + x1) / 2 / FW5], [y / FH5], marker=s["marker"],
                                ms=s["ms"], mfc="white" if hollow else s["fill"],
                                mec=s["edge"], mew=0.95 if hollow else 0.65, ls="",
                                transform=fig.transFigure))
    return draw


def key_open(x0, x1, y):
    for j, key in enumerate(SET_ORDER):
        xc = x0 + 0.9 + 2.4 * j
        key_setting(STY[key], hollow=True)(xc, xc, y)


def key_moved(x0, x1, y):
    s = STY[SET_ORDER[0]]
    fig.lines.append(Line2D([(x0 + 1.3) / FW5, x1 / FW5], [y / FH5] * 2,
                            color=LEADER_COL, lw=0.6, transform=fig.transFigure))
    fig.lines.append(Line2D([x1 / FW5, x1 / FW5], [(y - 0.58) / FH5, (y + 0.58) / FH5],
                            color=LEADER_COL, lw=0.75, transform=fig.transFigure))
    fig.lines.append(Line2D([(x0 + 1.0) / FW5], [y / FH5], marker=s["marker"], ms=s["ms"],
                            mfc=s["fill"], mec=s["edge"], mew=0.65, ls="",
                            transform=fig.transFigure))


rend = fig.canvas.get_renderer()
wmm = lambda t_: t_.get_window_extent(rend).width / fig.bbox.width * FW5


def draw_legend_row(y_mm, keys, ks=5.2, extra_note=None):
    labs = [T5(0, y_mm, lab, va="baseline", fontweight="bold") for _, lab, _ in keys]
    note_t = (T5(0, y_mm, extra_note, va="baseline", fontsize=FS_NOTE, color=GREY,
                 style="italic") if extra_note else None)
    span = sum(w + 1.3 + wmm(l_) for (_, _, w), l_ in zip(keys, labs)) + ks * (len(labs) - 1)
    if note_t is not None:
        span += ks + wmm(note_t)
    x = (FW5 - span) / 2
    assert x > 0.8, f"Figure 5 legend row too wide: {span:.1f} mm"
    for (draw, _, w), l_ in zip(keys, labs):
        draw(x, x + w, y_mm + 0.9)
        l_.set_x((x + w + 1.3) / FW5)
        x += w + 1.3 + wmm(l_) + ks
    if note_t is not None:
        note_t.set_x(x / FW5)


draw_legend_row(4.8, [(key_setting(STY[k]), RQ(*k), 6.2) for k in SET_ORDER],
                ks=5.6, extra_note=SEED_NOTE)
draw_legend_row(1.0, [
    (key_open, "open: left out of the fit", 6.6),
    (lambda x0, x1, y: fig.lines.append(Line2D([x0 / FW5, x1 / FW5], [y / FH5] * 2,
                                               color=GREY, lw=0.65, ls=(0, (2, 1.6)),
                                               transform=fig.transFigure)),
     "true pairs", 5.2),
    (key_moved, "measured position", 4.6)], ks=5.6)

for a_ in fig.axes:
    a_.set_zorder(5); a_.patch.set_alpha(0)
embolden(fig)
check_inside(fig)
fig.savefig(OUT / "Figure_class_damage.pdf"); fig.savefig(OUT / "Figure_class_damage.png", dpi=300)
plt.close(fig)

R = RowFig(ROWS, 13.8, top_mm=13.4, bottom_mm=16.0, gap=0.35)
fig = R.fig
PA, PB = (38.4, 49.6), (101.2, 57.3)
COUNT_X = 94.6
axA = R.axes(*PA); axB = R.axes(*PB)
for ax in (axA, axB):
    ax.axvline(0, color=GREY, lw=0.65, ls=(0, (2, 1.6)), zorder=1)
    ax.xaxis.grid(True, color="#E2E8F0", lw=0.5)
R.zebra_bands()
R.separators()
R.label_rows(0.6, PA[0] - 2.2)
B6 = {"X1_M0_CMrand": dict(col=MIX, name="class-matched random"),
      "X4_M0_Srand": dict(col=COOL, name="random same-class")}
OFF6 = 2.65 / R.pitch
for y, d in zip(R.ys, ROWS):
    c = d["rep"]["contrasts"][d["ds"]]["X2 - X3"]
    sig = c["lo"] > 0 or c["hi"] < 0
    ci(axA, y, c, COOL, lw=1.25)
    axA.plot(c["mean"], y, "o", ms=5.8, mfc="white", mec="none", zorder=3.6)
    axA.plot(c["mean"], y, "o", ms=4.8, mfc=COOL if sig else "white",
             mec=U_EDGE if sig else COOL, mew=0.75 if sig else 1.05, zorder=4)
    pos = sum(v > 0 for v in c["per_seed"])
    R.text(COUNT_X, R.fy(y), f"{pos}/{len(c['per_seed'])}", color=INK, va="center",
           ha="center")
    cells = d["rec"]["cells"]
    both = all(k in cells for k in B6)
    for cell, st_ in B6.items():
        if cell not in cells:
            continue
        ch = cells[cell]["change"]
        yy = y + (OFF6 if cell == "X1_M0_CMrand" else -OFF6) if both else y
        ci(axB, yy, ch, st_["col"], lw=1.2)
        axB.plot(ch["mean"], yy, "D", ms=4.8, mfc="white", mec="none", zorder=3.6)
        axB.plot(ch["mean"], yy, "D", ms=4.0, mfc="white", mec=st_["col"], mew=1.05, zorder=4)
axA.set_xlim(-10.5, 7.0); minus_ticks(axA, [-10, -5, 0, 5])
axB.set_xlim(-12, 19); minus_ticks(axB, [-10, -5, 0, 5, 10, 15])
axA.set_xlabel("near minus random partner (points)")
axB.set_xlabel("change against the true pairs (points)")
TOP6 = R.bottom + R.ax_h
panel_head(fig, 0.6 / R.W, (R.H - 4.0) / R.H, "a", "Partner similarity at equal class damage")
R.text(0.6, R.H - 8.2, "both cells: every wrong pair joins two classes", fontsize=FS_NOTE,
       color=GREY, va="baseline", style="italic")
panel_head(fig, PB[0] / R.W, (R.H - 4.0) / R.H, "b", "Random partners for class-keeping pairs")
for x_, s_, ha in ((PA[0] + 0.4, "← near costs more", "left"),
                   (PA[0] + PA[1] - 0.4, "near costs less →", "right"),
                   (PB[0] + PB[1] - 0.4, "above the true pairs →", "right")):
    R.text(x_, TOP6 + 1.4, s_, fontsize=FS_NOTE, color=INK, ha=ha, va="baseline")
R.text(PB[0] + PB[1] * (0 - axB.get_xlim()[0]) / np.ptp(axB.get_xlim()), TOP6 + 1.4,
       "true pairs", fontsize=FS_NOTE, color=INK, ha="center", va="baseline")
R.text(COUNT_X, TOP6 + 1.4, "seeds > 0", fontsize=FS_NOTE, color=GREY, ha="center",
       va="baseline", fontweight="bold")
R.legend(4.1, [
    (R.key_marker(marker="o", ms=4.8, mfc=COOL, mec=U_EDGE, mew=0.75),
     "interval excludes 0", 3.2),
    (R.key_marker(marker="o", ms=4.8, mfc="white", mec=COOL, mew=1.05),
     "includes 0", 3.2),
    (R.key_marker(marker="D", ms=4.0, mfc="white", mec=MIX, mew=1.05),
     B6["X1_M0_CMrand"]["name"], 3.2),
    (R.key_marker(marker="D", ms=4.0, mfc="white", mec=COOL, mew=1.05),
     B6["X4_M0_Srand"]["name"], 3.2)], note=SEED_NOTE, y_note_mm=0.8, ks=3.8)
embolden(fig)
check_inside(fig)
fig.savefig(OUT / "Figure_similarity.pdf"); fig.savefig(OUT / "Figure_similarity.png", dpi=300)
plt.close(fig)
print("result figures done:", len(ROWS), "combinations")
