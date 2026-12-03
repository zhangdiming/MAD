import pathlib
exec(open(pathlib.Path(__file__).with_name("figures_common.py")).read())

MM = 1 / 25.4
house_style()

fig, ax = plt.subplots(figsize=(100 * MM, 44 * MM)); ax.grid(False)
cols = ["N0\nuniform", "N1\n$k{=}1$", "N1\n$k{=}5$", "N1\n$k{=}25$", "N2\nsubgroup"]
rows = ["M2 feature-dependent", "M1 label-dependent", "M0 random"]
run = {(2, 0): "G0", (2, 1): "G4", (2, 2): "C1", (2, 3): "C2", (2, 4): "G5",
       (1, 0): "G1", (1, 1): "G6", (0, 0): "G2", (0, 1): "G7"}
for i in range(len(rows)):
    for j in range(len(cols)):
        ref = (i, j) == (2, 0)
        if (i, j) in run:
            ax.add_patch(FancyBboxPatch((j + 0.05, i + 0.06), 0.80, 0.70,
                         boxstyle="round,pad=0,rounding_size=0.08",
                         facecolor=C["blue"] if ref else C["vlgrey"], edgecolor="none", lw=0))
            ax.text(j + 0.45, i + 0.41, run[(i, j)], ha="center", va="center", fontsize=8.0,
                    fontweight="bold", color="white" if ref else C["ink"])
        else:
            ax.add_patch(FancyBboxPatch((j + 0.05, i + 0.06), 0.80, 0.70,
                         boxstyle="round,pad=0,rounding_size=0.08",
                         facecolor="none", edgecolor=C["lgrey"], lw=0.5, ls=(0, (1.2, 1.5))))
ax.set_xticks([j + 0.45 for j in range(len(cols))])
ax.set_xticklabels(cols, fontsize=7.0, color=C["grey"])
ax.set_yticks([i + 0.41 for i in range(len(rows))])
ax.set_yticklabels(rows, fontsize=7.0, color=C["grey"])
ax.set_xlim(-0.05, len(cols) - 0.05); ax.set_ylim(-0.05, len(rows) - 0.05)
ax.tick_params(length=0)
ax.set_xlabel("mismatch mechanism", fontsize=8.0)
ax.set_ylabel("missing mechanism", fontsize=8.0)
for s in ("left", "bottom"):
    ax.spines[s].set_visible(False)
fig.savefig(OUT/"Figure_01_protocol.pdf"); plt.close(fig)

house_style()
_SUPP_RC = {"savefig.bbox": "standard"}

with plt.rc_context(_SUPP_RC):
    fig = plt.figure(figsize=(120 * MM, 66 * MM))
    ax = fig.add_axes([13.0 / 120, 11.5 / 66, 104.5 / 120, 52.0 / 66])
    r = np.linspace(0, 0.75, 400); q = 0.5
    ax.axvspan(0.414, 0.75, color="#F0F0F0", lw=0, zorder=0)
    ax.plot(r, (1 - r)**2, color=INK, lw=1.2, label="co-observed, independent masking")
    ax.plot(r, np.maximum(0, 1 - 2 * r), ls=(0, (1.2, 1.4)), color=INK, lw=1.3,
            label="co-observed, worst case")
    ax.plot(r, q * (1 - r)**2, ls=(0, (4, 2)), color=GREY, lw=1.0,
            label="mismatches needed, $q=0.5$")
    ax.axvline(0.414, color=INK, lw=0.6)
    ax.text(0.424, 1.27, "$r = 0.414$", fontsize=FS_TEXT, color=INK, ha="left", va="top")
    ax.text(0.424, 1.18, "beyond it: no worst-case\nguarantee", fontsize=FS_NOTE, color=GREY,
            ha="left", va="top", style="italic", linespacing=1.15)
    fV = lambda V: 1 - (1 - 1/V)**(V - 1)
    spans = [(r"$\rho=0.5$", [0.5*fV(4), 0.5*fV(6), 0.5/2]),
             (r"$\rho=0.7$, $0.9$", [0.7*fV(4), 0.7*fV(6), 0.9/2])]
    for lab, vals in spans:
        lo, hi = min(vals), max(vals)
        ax.add_patch(Rectangle((lo, 0.0), hi - lo, 0.045, fc="#8C8C8C", ec="none", zorder=3))
        ax.text(lo - 0.006, 0.0225, lab, ha="right", va="center", fontsize=FS_NOTE,
                color=INK, zorder=5)
        print(f"Figure S1: reported {lab} -> per-view {lo:.3f}-{hi:.3f}")
    ax.set_xlim(0, 0.75); ax.set_ylim(0, 1.29); ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.spines["left"].set_bounds(0, 1.0)
    ax.set_xlabel("per-view missing rate $r$")
    ax.set_ylabel("fraction of instances")
    leg = ax.legend(loc="upper left", bbox_to_anchor=(0.03, 1.0), handlelength=2.4,
                    borderaxespad=0.2, labelspacing=0.3)
    leg.set_zorder(6)
    leg.get_frame().set_facecolor("white")
    embolden(fig)
    fig.savefig(OUT/"Figure_S1_coobservation.pdf"); plt.close(fig)

with plt.rc_context(_SUPP_RC):
    fig = plt.figure(figsize=(128 * MM, 56 * MM))
    ax = fig.add_axes([14.0 / 128, 11.0 / 56, 112.0 / 128, 43.5 / 56])
    xs = np.arange(len(CELLS9))
    for j, c in enumerate(CELLS9):
        if c.split("_")[1] != "M0":
            ax.axvspan(j - 0.45, j + 0.45, color="#EFEFEF", lw=0, zorder=0)
    DODGE = {"Scene15": -0.16, "LandUse21": 0.0, "Reuters": 0.16}
    for ds in DS:
        s_ = DSTY[ds]
        ax.plot(xs + DODGE[ds], [SC[(ds, c, "I_miss")] for c in CELLS9], ls="",
                marker=s_["marker"], ms=4.4 if s_["marker"] != "^" else 4.8,
                mfc=s_["color"], mec="white", mew=0.5, label=ds, zorder=3)
    ax.axhline(0.5, color=GREY, lw=0.6, ls=(0, (2, 1.6)), zorder=1)
    ax.text(3.5, 0.503, "chance", fontsize=FS_NOTE, color=GREY, ha="center", va="bottom",
            style="italic")
    ax.set_xticks(xs); ax.set_xticklabels([SHORT[c] for c in CELLS9])
    ax.tick_params(axis="x", length=0)
    ax.set_xlabel("cell (shaded: label- or feature-dependent missingness)")
    ax.set_ylabel(r"$\mathbfit{I}_{\mathbf{miss}}$"); ax.set_ylim(0.47, 0.665); ax.set_xlim(-0.6, 8.6)
    ax.set_yticks([0.50, 0.55, 0.60, 0.65]); ax.set_yticklabels(["0.50", "0.55", "0.60", "0.65"])
    ax.legend(loc="upper right", handletextpad=0.3, borderaxespad=0.2, ncol=3,
              columnspacing=1.2)
    embolden(fig)
    fig.savefig(OUT/"Figure_S2_imiss.pdf"); plt.close(fig)

fig = plt.figure(figsize=(TW - 9.5 / 72.27, 5.45))
gs2 = fig.add_gridspec(2, 3, height_ratios=[1.0, 1.18], hspace=0.62, wspace=0.30)
axes = [fig.add_subplot(gs2[0, i]) for i in range(3)]
seen = {}
for ax, ds in zip(axes, DS):
    for j,c in enumerate(CELLS9):
        if c.split("_")[1] != "M0":
            band(ax, j, C["tint_warm"])
    floor = []
    for c in CELLS9:
        v = [am(ds,m,c)[0] for m in REF if am(ds,m,c)[0] is not None]
        floor.append(max(v) if v else np.nan)
    lo = min(floor) - 7.0
    ax.fill_between(np.arange(9), lo, floor, color=C["vlgrey"], lw=0, zorder=1)
    ax.plot(np.arange(9), floor, color=C["grey"], lw=0.9, zorder=2)
    seen["signal-free floor"] = plt.Line2D([],[],color=C["grey"],lw=0.9)
    hi = max(floor)
    for m in METH[ds]:
        mu=[am(ds,m,c)[0] for c in CELLS9]; sd=[am(ds,m,c)[1] for c in CELLS9]
        if any(x is None for x in mu): continue
        hi = max(hi, max(a+b for a,b in zip(mu,sd)))
        sty = dict(MSTY[m]); col = sty["color"]
        ax.errorbar(np.arange(9),mu,yerr=sd,capsize=0,elinewidth=0.5,
                    ecolor=matplotlib.colors.to_rgba(col, 0.40), zorder=3, **sty)
        seen[m] = plt.Line2D([],[],**MSTY[m])
        for j,(a,f) in enumerate(zip(mu,floor)):
            if a < f:
                ax.plot([j],[a],marker="o",ms=8.5,mfc="none",mec=C["red"],mew=0.9,zorder=6,ls="")
    ax.set_ylim(lo, hi + 1.5); ax.set_xlim(-0.55, 8.55)
    ax.yaxis.set_major_locator(plt.MaxNLocator(integer=True, nbins=6))
    ax.set_xticks(np.arange(9))
    ax.set_xticklabels([SHORT[c] if i % 2 == 0 else "\n" + SHORT[c] for i, c in enumerate(CELLS9)], fontsize=7.0, rotation=0)
    ptitle(ax, "abc"[DS.index(ds)], ds + "\naccuracy (%)")
axes[0].set_ylabel("")
axes[1].set_xlabel("degradation cell")
seen["below the floor"] = plt.Line2D([],[],ls="",marker="o",ms=6.5,mfc="none",mec=C["red"],mew=0.9)
leg = axes[1].legend(list(seen.values()), list(seen.keys()), fontsize=7.0, frameon=False,
               ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.27),
               handlelength=1.8, columnspacing=1.2)
ax = fig.add_subplot(gs2[1, :]); ax.grid(False); ax.grid(True, axis="x")
bars = []
for blk, getter, meths, tag in [(0, am, METH, "$r=0.4$"), (1, am0, METH0, "$r=0$")]:
    for ds in DS:
        for m in meths.get(ds, []):
            v = [getter(ds, m, c)[0] for c in NCELLS]
            v = [x for x in v if x is not None]
            if len(v) < len(NCELLS): continue
            bars.append((blk, m, ds, max(v) - min(v)))
bars.sort(key=lambda b: (b[0], -b[3]))
nsplit = sum(1 for b in bars if b[0] == 0)
ypos = np.array([len(bars) - i + (0 if i < nsplit else -1.0) for i in range(len(bars))])
for yp, (blk, m, ds, sw) in zip(ypos, bars):
    col = DSTY[ds]["color"]
    if blk == 0:
        ax.barh(yp, sw, height=0.62, color=col, edgecolor="none", lw=0, zorder=3)
    else:
        ax.barh(yp, sw, height=0.62, color="white", edgecolor=col, lw=0.7,
                hatch="////", zorder=3)
    ax.text(sw + 0.16, yp, f"{sw:.1f}", va="center", fontsize=7.0, color=C["ink"])
ax.set_yticks(ypos); ax.set_yticklabels([f"{m} ({ds})" for _, m, ds, _ in bars], fontsize=7.0)
ax.set_xlabel("accuracy swing across the five N-axis cells at M0 (points)")
xmax = max(b[3] for b in bars) * 1.16
ax.set_xlim(0, xmax); ax.set_ylim(ypos.min() - 0.9, ypos.max() + 1.5)
ax.text(xmax, ypos[0] + 0.75, "main block, $r=0.4$", ha="right", fontsize=7.0,
        style="italic", color=C["grey"])
ax.text(xmax, ypos[nsplit] + 0.60, "no-missing block, $r=0$  (hatched)", ha="right",
        fontsize=7.0, style="italic", color=C["grey"])
h2 = [plt.Line2D([], [], ls="", marker="s", color=DSTY[d]["color"], ms=5, mec="none") for d in DS
      if any(b[2] == d for b in bars)]
tidy_legend(ax, handles=h2, labels=[d for d in DS if any(b[2] == d for b in bars)],
            loc="lower right", ncol=3, handletextpad=0.3, columnspacing=0.9)
ax.spines["left"].set_visible(False); ax.tick_params(axis="y", length=0)
ptitle(ax, "d", "the mismatch mechanism alone moves accuracy")
fig.savefig(OUT/"Figure_02_landscape.pdf"); plt.close(fig)
print("figures 1 and 2 done")
