import pathlib
exec(open(pathlib.Path(__file__).with_name("figures_common.py")).read())

from itertools import combinations
import matplotlib.patheffects as pe
from matplotlib.patches import FancyArrowPatch
from sklearn.cluster import KMeans

house_style()

plt.rcParams["savefig.bbox"] = "standard"

DESC = json.loads((ROOT / "control" / "reports" / "ctrl_first_report.json")
                  .read_text())["descriptors"]["Scene15"]

CENTRES = np.array([[-1.35, 0.65], [1.35, 0.65], [0.0, -1.25]])
XS = np.array([[-1.98, 0.80], [-1.40, 1.30], [-0.40, 0.55], [-0.90, -0.25],
               [1.42, 1.30], [2.00, 0.82], [0.32, 0.55], [0.95, -0.25],
               [-0.47, -0.85], [0.52, -0.85]])
YS = np.array([0, 0, 0, 0, 1, 1, 1, 1, 2, 2])


def background(seed=0, n=11, scale=0.45, gap_bg=0.30, gap_sel=0.44, avoid=None,
               gap_link=0.22):
    r = np.random.default_rng(seed)
    pts, ys = [], []
    for k, c in enumerate(CENTRES):
        tries = 0
        while sum(y == k for y in ys) < n:
            tries += 1
            if tries > 200000:
                raise RuntimeError("cannot place the background instances")
            p = c + r.normal(scale=scale, size=2)
            if abs(p[0]) > 2.25 or not -1.78 < p[1] < 1.58:
                continue
            if pts and np.min(np.linalg.norm(np.array(pts) - p, axis=1)) < gap_bg:
                continue
            if np.min(np.linalg.norm(XS - p, axis=1)) < gap_sel:
                continue
            if avoid is not None and np.min(np.linalg.norm(avoid - p, axis=1)) < gap_link:
                continue
            pts.append(p); ys.append(k)
    return np.array(pts), np.array(ys)


XB, YB = background()
X = np.vstack([XB, XS]); Y = np.concatenate([YB, YS])
N = len(Y)
SEL = np.arange(len(YB), N)


def dist(a, b):
    return float(np.linalg.norm(X[a] - X[b]))


def greedy(members, allowed):
    edges = sorted((dist(a, b), a, b) for a, b in combinations(members, 2) if allowed(a, b))
    taken, pairs = set(), []
    for _, a, b in edges:
        if a not in taken and b not in taken:
            taken |= {a, b}; pairs.append((a, b))
    return pairs


def random_pairs(members, allowed, seed):
    r = np.random.default_rng(seed)
    for _ in range(5000):
        p = r.permutation(members)
        pairs = [(int(p[i]), int(p[i + 1])) for i in range(0, len(p) - 1, 2)]
        if all(allowed(a, b) for a, b in pairs):
            return pairs
    raise RuntimeError("no admissible random pairing")


ANY = lambda a, b: True
CROSS = lambda a, b: Y[a] != Y[b]
SAME = lambda a, b: Y[a] == Y[b]


def legible(pairs, gap=0.24, min_angle=30, cross_gap=0.40):
    for a, b in pairs:
        p, q = X[a], X[b]
        for i in SEL:
            if i not in (a, b):
                t = np.clip(np.dot(X[i] - p, q - p) / np.dot(q - p, q - p), 0, 1)
                if np.linalg.norm(p + t * (q - p) - X[i]) < gap:
                    return False
    crossings = []
    for (a, b), (c, d) in combinations(pairs, 2):
        u, v = X[b] - X[a], X[d] - X[c]
        den = u[0] * v[1] - u[1] * v[0]
        if abs(den) < 1e-12:
            continue
        w = X[c] - X[a]
        s_, t_ = (w[0] * v[1] - w[1] * v[0]) / den, (w[0] * u[1] - w[1] * u[0]) / den
        if 0 < s_ < 1 and 0 < t_ < 1:
            ang = np.degrees(np.arccos(abs(u @ v) / np.linalg.norm(u) / np.linalg.norm(v)))
            if ang < min_angle:
                return False
            crossings.append(X[a] + s_ * u)
    for c1, c2 in combinations(crossings, 2):
        if np.linalg.norm(c1 - c2) < cross_gap:
            return False
    return True


P_UNIF = next(pp for s in range(500) for pp in [random_pairs(SEL, ANY, s)]
              if sum(Y[a] != Y[b] for a, b in pp) == 4 and legible(pp))
P_NEAR = greedy(SEL, ANY)
P_XNEAR = greedy(SEL, CROSS)
P_XRAND = next(pp for s in range(500) for pp in [random_pairs(SEL, CROSS, s)] if legible(pp))
P_SNEAR = greedy(SEL, SAME)
P_SRAND = next(pp for s in range(500) for pp in [random_pairs(SEL, SAME, s)]
               if legible(pp) and sorted(map(sorted, pp)) != sorted(map(sorted, P_SNEAR)))
assert legible(P_NEAR) and legible(P_XNEAR) and legible(P_SNEAR), "move the selected points"


def class_matched_random(ref, seed):
    r = np.random.default_rng(seed)
    for _ in range(5000):
        pool = {k: list(r.permutation([i for i in SEL if Y[i] == k])) for k in range(3)}
        out = []
        ok = True
        for a, b in ref:
            ka, kb = Y[a], Y[b]
            if not pool[ka] or not pool[kb] or (ka == kb and len(pool[ka]) < 2):
                ok = False; break
            u = pool[ka].pop(); v = pool[kb].pop()
            out.append((u, v))
        if ok and sorted(map(sorted, out)) != sorted(map(sorted, ref)):
            return out
    return out


P_CMRAND = next(pp for s in range(500) for pp in [class_matched_random(P_NEAR, s)]
                if legible(pp))
km = KMeans(n_clusters=3, n_init=10, random_state=0).fit(X[SEL])
CYCLES = []
for g in range(3):
    mem = SEL[km.labels_ == g]
    ctr = X[mem].mean(0)
    CYCLES.append(mem[np.argsort(np.arctan2(*(X[mem] - ctr).T[::-1]))])
CYCLE_RAD = 0.18


def link_points():
    links = [(a, b, 0.0) for pp in (P_UNIF, P_NEAR, P_XNEAR, P_XRAND, P_SNEAR, P_SRAND,
                                    P_CMRAND) for a, b in pp]
    for cyc in CYCLES:
        m = len(cyc)
        links += ([(cyc[0], cyc[1], 0.0)] if m == 2 else
                  [(cyc[t], cyc[(t + 1) % m], CYCLE_RAD) for t in range(m)])
    s = np.linspace(0, 1, 50)[:, None]
    out = []
    for a, b, rad in links:
        p, q = X[a], X[b]
        ctrl = (p + q) / 2 + rad * np.array([q[1] - p[1], p[0] - q[0]])
        out.append((1 - s) ** 2 * p + 2 * (1 - s) * s * ctrl + s ** 2 * q)
    return np.vstack(out)


XB, YB_ = background(avoid=link_points())
assert (YB_ == YB).all()
X[:len(YB)] = XB


def frac_cross(pairs):
    return sum(Y[a] != Y[b] for a, b in pairs) / len(pairs)


def toy_axes(fig, rect):
    ax = fig.add_axes(rect)
    ax.set_xlim(-2.45, 2.45); ax.set_ylim(-2.0, 1.75)
    ax.set_aspect("equal", adjustable="box"); ax.axis("off")
    ax.set_zorder(5); ax.patch.set_alpha(0)
    ax.apply_aspect()
    return ax


RING = 2.6


def draw_points(ax, hollow=(), ring=(), faded=False, ms=3.6):
    for i in range(N):
        k = Y[i]
        if i in hollow:
            ax.plot(*X[i], "o", ms=ms, mfc="white", mec=CLASS_EDGE[k], mew=0.8, zorder=4)
        elif faded and i not in ring:
            ax.plot(*X[i], "o", ms=ms, mfc=light(CLASS_FILL[k], 0.45), mec="none", zorder=3)
        else:
            ax.plot(*X[i], "o", ms=ms, mfc=CLASS_FILL[k], mec=CLASS_EDGE[k], mew=0.6,
                    zorder=5)
    for i in ring:
        ax.plot(*X[i], "o", ms=ms + RING, mfc="none", mec=INK, mew=0.7, zorder=6)


DRAWN = {}


def link_rad(ax, a, b, ms):
    to_pt = 72 / ax.figure.dpi
    D = ax.transData.transform(X) * to_pt
    p, q = D[a], D[b]
    others = np.array([D[i] for i in SEL if i not in (a, b)])
    need = (ms + RING) / 2 + 1.0
    prev = DRAWN.setdefault(ax, [])
    s = np.linspace(0.08, 0.92, 60)[:, None]
    best = None
    for rad in (0.0, 0.2, -0.2, 0.3, -0.3, 0.4, -0.4, 0.55, -0.55):
        ctrl = (p + q) / 2 + rad * np.array([q[1] - p[1], p[0] - q[0]])
        pts = (1 - s) ** 2 * p + 2 * (1 - s) * s * ctrl + s ** 2 * q
        gap = np.min(np.linalg.norm(pts[:, None] - others[None], axis=2))
        step = np.linalg.norm(pts[1] - pts[0])
        near = sum(max(0.0, step * np.sum(np.min(np.linalg.norm(pts[:, None] - o[None], axis=2),
                                                 1) < 2.5) - 10.0) for o in prev)
        cost = 100 * max(0.0, need - gap) + near + 10 * abs(rad)
        if best is None or cost < best[0]:
            best = (cost, rad, pts)
    prev.append(best[2])
    return best[1]


HALO = lambda lw: [pe.Stroke(linewidth=lw + 1.6, foreground="white"), pe.Normal()]
KEEP_LS = (0, (2.4, 1.4))


def draw_pairs(ax, pairs, ms=3.6, lw=1.1):
    r = (ms + RING) / 2 + 0.4
    for a, b in pairs:
        col = WARM if Y[a] != Y[b] else COOL
        ax.add_patch(FancyArrowPatch(X[a], X[b], arrowstyle="-", color=col, lw=lw,
                     ls="-" if col == WARM else KEEP_LS,
                     shrinkA=r, shrinkB=r, capstyle="round", zorder=4,
                     connectionstyle=f"arc3,rad={link_rad(ax, a, b, ms)}",
                     path_effects=HALO(lw)))


HEAD = 0.4 * 4.5


def draw_cycles(ax, cycles, ms=3.6):
    r = (ms + RING) / 2 + 0.4
    for cyc in cycles:
        m = len(cyc)
        if m == 2:
            draw_pairs(ax, [tuple(cyc)], ms=ms)
            continue
        for t in range(m):
            a, b = cyc[t], cyc[(t + 1) % m]
            col = WARM if Y[a] != Y[b] else COOL
            kw = dict(color=col, lw=0.9, zorder=4, clip_on=False,
                      connectionstyle=f"arc3,rad={CYCLE_RAD}")
            if col == WARM:
                ax.add_patch(FancyArrowPatch(X[a], X[b], arrowstyle="-|>", mutation_scale=4.5,
                                             shrinkA=r, shrinkB=r, **kw))
                continue
            ax.add_patch(FancyArrowPatch(X[a], X[b], arrowstyle="-", shrinkA=r,
                                         shrinkB=r + 0.9 * HEAD, ls=KEEP_LS, **kw))
            chord = np.hypot(*(ax.transData.transform(X[b]) - ax.transData.transform(X[a])))
            chord *= 72 / ax.figure.dpi
            ax.add_patch(FancyArrowPatch(X[a], X[b], arrowstyle="-|>", mutation_scale=4.5,
                                         shrinkA=max(r, chord - r - HEAD - 1.2), shrinkB=r,
                                         ls="-", **kw))


def ftext(fig, x_mm, y_mm, s, fw, fh, **kw):
    kw.setdefault("fontsize", FS_TEXT); kw.setdefault("color", INK)
    return fig.text(x_mm / fw, y_mm / fh, s, **kw)


def inside(fig, fw, fh):
    fig.canvas.draw(); r = fig.canvas.get_renderer()
    for t in fig.texts + [t for a in fig.axes for t in a.texts]:
        if not t.get_visible() or not t.get_text():
            continue
        bb = t.get_window_extent(r)
        if bb.x0 < -0.5 or bb.y0 < -0.5 or bb.x1 > fig.bbox.width + 0.5 or bb.y1 > fig.bbox.height + 0.5:
            raise SystemExit(f"text leaves the figure: {t.get_text()!r} {bb}")


FW, FH = 160.0, 84.0
fig = plt.figure(figsize=(FW * MM, FH * MM))
T = lambda *a, **k: ftext(fig, *a, FW, FH, **k)
LBW = 98.0
CW = LBW / 3
TOYW = CW - 1.6
TOYH = TOYW * 3.75 / 4.9

N_INC = 14
UNSEL = np.setdiff1d(np.arange(N), SEL)
inc_random = set(np.random.default_rng(9).choice(UNSEL, N_INC, replace=False).tolist())
w = np.where(Y[UNSEL] == 0, 4.0, 1.0)
inc_label = set(np.random.default_rng(1).choice(UNSEL, N_INC, replace=False,
                                                p=w / w.sum()).tolist())
far = np.linalg.norm(X[UNSEL] - X.mean(0), axis=1)
inc_feat = set(UNSEL[np.argsort(-far)[:N_INC]].tolist())
assert all(s.isdisjoint(SEL.tolist()) for s in (inc_random, inc_label, inc_feat))
ROWS2 = [
    ("a", "Missing mechanisms", f"open: missing a view ({N_INC} of {N} in each)",
     [("random", inc_random, "independent of the data"),
      ("label-dependent", inc_label, "more often in some classes"),
      ("feature-dependent", inc_feat, "more often far from the centre")]),
    ("b", "Mismatch mechanisms", f"ringed: the {len(SEL)} selected instances",
     [("uniform shuffling", ("pairs", P_UNIF), "random pairs"),
      ("nearest neighbour", ("pairs", P_NEAR), "neighbours at rank $k$"),
      ("subgroup permutation", ("cycles", CYCLES), "cycles within clusters")])]
top = FH
for letter, title, note, cols in ROWS2:
    hb = top - 3.6
    panel_head(fig, 0.6 / FW, hb / FH, letter, title)
    T(LBW, hb, note, ha="right", va="baseline", fontsize=FS_NOTE, color=GREY, style="italic")
    sb = hb - 5.2
    toy_top = sb - 1.4
    for j, (name, what, sub) in enumerate(cols):
        xc = j * CW + CW / 2
        T(xc, sb, name, ha="center", va="baseline", fontweight="bold")
        ax = toy_axes(fig, [(j * CW + 0.8) / FW, (toy_top - TOYH) / FH, TOYW / FW, TOYH / FH])
        if letter == "a":
            draw_points(ax, hollow=what)
        else:
            draw_points(ax, ring=SEL, faded=True)
            (draw_pairs if what[0] == "pairs" else draw_cycles)(ax, what[1])
        T(xc, toy_top - TOYH - 3.0, sub, ha="center", va="baseline", fontsize=FS_NOTE,
          color=GREY, style="italic")
    top = toy_top - TOYH - 5.2
    if letter == "a":
        hrule(fig, 0.6 / FW, LBW / FW, (top + 0.6) / FH)
vrule(fig, (LBW + 3.0) / FW, 3.0 / FH, (FH - 1.5) / FH)

CX0 = LBW + 5.4
panel_head(fig, CX0 / FW, (FH - 3.6) / FH, "c", "Cells of the main grid")
axc = fig.add_axes([CX0 / FW, 0, (FW - CX0) / FW, 1])
axc.set_xlim(CX0, FW); axc.set_ylim(0, FH); axc.axis("off")
RL = CX0 + 15.6
GX = [CX0 + 20.4 + j * 13.0 for j in range(3)]
GY = [FH - 22.0 - i * 7.3 for i in range(5)]
H1, H2 = FH - 14.0, FH - 17.0
T((GX[0] + GX[2]) / 2, FH - 9.4, "missing mechanism", ha="center", va="baseline",
  fontsize=FS_NOTE, color=GREY, fontweight="bold")
axc.plot([GX[0] - 4.2, GX[2] + 5.4], [FH - 10.6] * 2, color=GREY, lw=0.5)
for x, (l1, l2) in zip(GX, [(None, "random"), ("label-", "dependent"),
                            ("feature-", "dependent")]):
    if l1:
        T(x, H1, l1, ha="center", va="baseline", fontweight="bold")
    T(x, H2, l2, ha="center", va="baseline", fontweight="bold")
T(CX0 + 0.5, H1, "mismatch", va="baseline", fontsize=FS_NOTE, color=GREY, fontweight="bold")
T(CX0 + 0.5, H2, "mechanism", va="baseline", fontsize=FS_NOTE, color=GREY,
  fontweight="bold")
ROWS_C = ["uniform"] + [rf"$\mathbfit{{k}}\mathbf{{\,=\,{k}}}$" for k in (1, 5, 25)] + ["subgroup"]
for y, lab in zip(GY, ROWS_C):
    T(RL, y, lab, ha="right", va="center_baseline", fontweight="bold")
bx = CX0 + 3.6
axc.plot([bx + 1.0, bx, bx, bx + 1.0], [GY[1] + 2.4, GY[1] + 2.4, GY[3] - 2.4, GY[3] - 2.4],
         color=GREY, lw=0.5)
T(bx - 1.2, GY[2], "nearest neighbour", ha="center", va="center", rotation=90,
  fontsize=FS_NOTE, color=GREY, fontweight="bold")
REF_C = "#123E6B"
M_REF = dict(marker="o", ms=11.5, mfc=REF_C, mec="white", mew=0.8, ls="none", zorder=4)
M_ONE = dict(marker="o", ms=8.5, mfc=COOL, mec="white", mew=0.8, ls="none", zorder=4)
M_BOTH = dict(marker="o", ms=8.5, mfc=COOL, mec=COOL, mfcalt="white", fillstyle="left",
              mew=0.9, ls="none", zorder=4)
M_NOT = dict(marker="o", ms=3.2, mfc=LGREY, mec="none", ls="none", zorder=4)
ARM = dict(color=COOL_LIGHT, lw=2.2, solid_capstyle="round", zorder=2)
axc.plot([GX[0], GX[2]], [GY[0]] * 2, **ARM)
axc.plot([GX[0]] * 2, [GY[0], GY[4]], **ARM)
for i in range(5):
    for j in range(3):
        st_ = (M_REF if (i, j) == (0, 0) else M_ONE if i == 0 or j == 0
               else M_BOTH if i == 1 else M_NOT)
        axc.plot(GX[j], GY[i], **st_)
KEYS_C = [(M_REF, None, "reference cell, the setting of the literature"),
          (M_ONE, ARM, "one mechanism changed"),
          (M_BOTH, None, "both mechanisms changed"),
          (M_NOT, None, "combination not run")]
ky = GY[4] - 6.0
for st_, line, lab in KEYS_C:
    if line:
        axc.plot([CX0 + 0.6, CX0 + 4.6], [ky] * 2, **line)
    axc.plot(CX0 + 2.6, ky, **st_)
    T(CX0 + 6.6, ky, lab, va="center_baseline", fontweight="bold")
    ky -= 3.7
T(CX0 + 0.5, ky - 1.8, "Every cell keeps the missing rate, the number of\n"
  "missing entries per view and the number of wrong\npairs of the reference cell.", va="top",
  fontsize=FS_NOTE, color=INK, linespacing=1.25)
embolden(fig)
inside(fig, FW, FH)
fig.savefig(OUT / "Figure_generator.pdf"); fig.savefig(OUT / "Figure_generator.png", dpi=300)
plt.close(fig)

FW, FH = 160.0, 82.0
fig = plt.figure(figsize=(FW * MM, FH * MM))
T = lambda *a, **k: ftext(fig, *a, FW, FH, **k)
CELLS = [("true pairs", None, "Z0_M0_nomis", "reference"),
         ("uniform shuffling", P_UNIF, "G0_M0_N0", "grid cell"),
         ("nearest neighbour", P_NEAR, "G4_M0_N1", "grid cell"),
         ("class-matched random", P_CMRAND, "X1_M0_CMrand", "diagnostic"),
         ("near cross-class", P_XNEAR, "X2_M0_XNN", "diagnostic"),
         ("random cross-class", P_XRAND, "X3_M0_Xrand", "diagnostic"),
         ("near same-class", P_SNEAR, "X5_M0_SNN", "diagnostic"),
         ("random same-class", P_SRAND, "X4_M0_Srand", "diagnostic")]
PW = FW / 4
TW3 = PW - 3.0
TH3 = TW3 * 3.75 / 4.9
ROW_H = 37.0
for idx, (name, pr, cell, tag) in enumerate(CELLS):
    r_, c_ = divmod(idx, 4)
    x0 = c_ * PW
    top = FH - r_ * ROW_H
    tb = top - 3.4
    T(x0 + 1.0, tb, name, va="baseline", fontweight="bold")
    T(x0 + PW - 1.6, tb, tag, ha="right", va="baseline", fontsize=FS_NOTE, color=GREY,
      style="italic")
    ax = toy_axes(fig, [(x0 + 1.5) / FW, (tb - 1.2 - TH3) / FH, TW3 / FW, TH3 / FH])
    draw_points(ax, ring=SEL, faded=True, ms=3.2)
    if pr is not None:
        draw_pairs(ax, pr, ms=3.2)
    d = DESC[cell]
    txt = ("no wrong pairs" if pr is None else
           f"cross-class {d['cross_class_fraction']:.2f}    "
           f"distance {d['relative_partner_distance']:.2f}")
    T(x0 + PW / 2, tb - 1.2 - TH3 - 3.0, txt, ha="center", va="baseline")
LY = 2.0
rend = fig.canvas.get_renderer()
width = lambda t: t.get_window_extent(rend).width / fig.bbox.width
left = T(1.0, LY, "Numbers: measured on Scene15; drawings are schematic", va="baseline",
         fontsize=FS_NOTE, color=GREY, style="italic")
keys = [T(0, LY, s, va="baseline", fontweight="bold")
        for s in ("exchange between two classes", "exchange within a class")]
KL, KG, KS = 0.036, 0.007, 0.025
fig.canvas.draw()
span = sum(KL + KG + width(k) for k in keys) + KS
x = (FW - 1.6) / FW - span
assert x > 1.0 / FW + width(left) + 0.02, "legend strip too wide"
for k, col in zip(keys, (WARM, COOL)):
    yl = (LY + 0.9) / FH
    fig.lines.append(plt.Line2D([x, x + KL], [yl, yl], transform=fig.transFigure, color=col,
                                lw=1.3, ls="-" if col == WARM else KEEP_LS))
    k.set_x(x + KL + KG)
    x += KL + KG + width(k) + KS
embolden(fig)
inside(fig, FW, FH)
fig.savefig(OUT / "Figure_pairings.pdf"); fig.savefig(OUT / "Figure_pairings.png", dpi=300)
plt.close(fig)

print("toy pairings: cross-class fraction",
      {k: round(frac_cross(v), 2) for k, v in [("uniform", P_UNIF), ("near", P_NEAR),
       ("cm-random", P_CMRAND), ("x-near", P_XNEAR), ("x-rand", P_XRAND),
       ("s-near", P_SNEAR), ("s-rand", P_SRAND)]})
print("schematics done")
