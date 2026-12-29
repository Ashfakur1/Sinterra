#!/usr/bin/env python3
"""
generate_readme_gifs.py
=======================
Generates the six animated GIFs used by the README, straight from the
repository's own result files:

    docs/graphics/parity_animated.gif      <- data/parity_data.csv
    docs/graphics/correlation_flip.gif     <- data/input_output_correlation{,_experimental_only}.csv
    docs/graphics/composition_space.gif    <- data/dataset.csv
    docs/graphics/importance_race.gif      <- data/feature_importances.csv
    docs/graphics/stripplot_animated.gif   <- data/dataset.csv (Mann-Whitney U via scipy)
    docs/graphics/pdp_morph.gif            <- models/forward_model.joblib + data/dataset.csv
    docs/graphics/model_comparison.gif     <- manuscript Table 4 (leakage-free LOO-CV skills)
    docs/graphics/validation_panel.gif     <- manuscript Table 5 (targets, error ranges)

Usage (from the repo root):
    python scripts/generate_readme_gifs.py

Dark-neon styling matches the README header gradient
(violet #8A2BE2 -> pink #FE428E -> rose #FF6B9D), so the GIFs read as
self-contained "video cards" on both light and dark GitHub themes.
Each animation loops forever; no audio.
"""

from pathlib import Path

import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D

# ── Repo paths ──────────────────────────────────────────────────────────────
BASE = Path(__file__).resolve().parent.parent
OUT = BASE / "docs" / "graphics"
OUT.mkdir(parents=True, exist_ok=True)

# ── Theme (GitHub-dark + Sinterra neon) ─────────────────────────────────────
BG = "#0D1117"      # page
PANEL = "#161B27"   # axes panel
FG = "#E6EDF3"
MUT = "#8B949E"
GRID = "#21262D"
EDGE = "#30363D"
VIOLET, PINK, CYAN, GREEN, AMBER = "#A78BFA", "#FE428E", "#58E6D9", "#7EE787", "#FFB86C"
ERR_CMAP = LinearSegmentedColormap.from_list("err", [GREEN, AMBER, PINK])
CORR_CMAP = LinearSegmentedColormap.from_list("corr", [PINK, "#1C2333", CYAN])

plt.rcParams.update({
    "figure.facecolor": BG, "axes.facecolor": PANEL, "savefig.facecolor": BG,
    "text.color": FG, "axes.labelcolor": FG,
    "xtick.color": MUT, "ytick.color": MUT,
    "axes.edgecolor": EDGE, "font.size": 9,
    "axes.titlesize": 10.5, "axes.titleweight": "bold",
})

FPS = 12


def ease(t):
    """Smoothstep easing 0->1."""
    t = np.clip(t, 0.0, 1.0)
    return 0.5 - 0.5 * np.cos(np.pi * t)


def ease_out(t):
    t = np.clip(t, 0.0, 1.0)
    return 1.0 - (1.0 - t) ** 3


# ═══════════════════════════════════════════════════════════════════════════
# 1. Parity plot — points rain in, regression line draws, skill badge fades in
# ═══════════════════════════════════════════════════════════════════════════
def make_parity():
    df = pd.read_csv(BASE / "data" / "parity_data.csv")
    n = len(df)

    props = [
        ("MOR_MPa", "MOR (MPa)", "+0.59", PINK),
        ("WA_pct", "Water absorption (%)", "+0.57", CYAN),
        ("Shrinkage_pct", "Fired shrinkage (%)", "+0.58", VIOLET),
    ]

    F_SET, F_PTS, F_REG, F_BDG, F_HOLD = 10, 42, 12, 10, 18
    NFR = F_SET + F_PTS + F_REG + F_BDG + F_HOLD

    fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.6), dpi=100)
    fig.subplots_adjust(left=.08, right=.985, top=.76, bottom=.13, wspace=.32)

    panels = []
    for ax, (col, label, skill, color) in zip(axes, props):
        yt = df[f"y_true_{col}"].to_numpy()
        yp = df[f"y_pred_{col}"].to_numpy()
        lo = min(yt.min(), yp.min())
        hi = max(yt.max(), yp.max())
        pad = (hi - lo) * .08
        lo, hi = lo - pad, hi + pad

        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.grid(True, ls="--", lw=.6, color=GRID)
        ax.set_title(label, pad=8)
        ax.set_xlabel("measured", fontsize=8, color=MUT)
        ax.set_ylabel("predicted", fontsize=8, color=MUT)

        (idline,) = ax.plot([lo, hi], [lo, hi], ls=(0, (4, 4)), lw=1.2,
                            color=MUT, alpha=0)

        b1, b0 = np.polyfit(yt, yp, 1)
        (regline,) = ax.plot([lo, hi], [b0 + b1 * lo, b0 + b1 * hi],
                             color=color, lw=2.4, alpha=0)

        err = np.abs(yp - yt)
        norm = plt.Normalize(0, err.max())
        sc = ax.scatter([], [], s=17, c=[], cmap=ERR_CMAP,
                        vmin=0, vmax=1, edgecolor="none", zorder=3)

        badge = ax.text(.5, .96, f"LOO skill {skill}", ha="center", va="top",
                        fontsize=10, fontweight="bold", color=color, alpha=0,
                        bbox=dict(boxstyle="round,pad=0.35", fc=BG,
                                  ec=color, lw=1.2))
        panels.append((sc, yt, yp, err, norm, idline, regline, badge,
                       np.column_stack([yt, yp]), b0, b1, lo, hi))

    fig.text(.5, .945, "Out-of-fold parity — production Random Forest",
             ha="center", fontsize=12.5, fontweight="bold", color=FG)
    fig.text(.5, .885, f"{n} out-of-fold predictions · colour = |error|",
             ha="center", fontsize=8.5, color=MUT)

    def update(i):
        arts = []
        for (sc, yt, yp, err, norm, idline, regline, badge,
             pts, b0, b1, lo, hi) in panels:
            if i < F_SET:
                idline.set_alpha(.85 * ease((i + 1) / F_SET))
            elif i < F_SET + F_PTS:
                k = int(ease((i - F_SET + 1) / F_PTS) * n)
                k = max(k, 1)
                sc.set_offsets(pts[:k])
                sc.set_facecolors(ERR_CMAP(norm(err[:k])))
            elif i < F_SET + F_PTS + F_REG:
                regline.set_alpha(ease_out((i - F_SET - F_PTS + 1) / F_REG))
            elif i < F_SET + F_PTS + F_REG + F_BDG:
                badge.set_alpha(ease_out(
                    (i - F_SET - F_PTS - F_REG + 1) / F_BDG))
            arts += [idline, regline, badge, sc]
        return arts

    anim = FuncAnimation(fig, update, frames=NFR, blit=False)
    anim.save(OUT / "parity_animated.gif", writer=PillowWriter(fps=FPS))
    plt.close(fig)
    print(f"[parity]    {NFR} frames -> {OUT/'parity_animated.gif'}")


# ═══════════════════════════════════════════════════════════════════════════
# 2. Correlation heatmap — morphs full dataset <-> experimental only,
#    highlighting the AG98 / PotashF sign reversals
# ═══════════════════════════════════════════════════════════════════════════
def make_correlation():
    full = pd.read_csv(BASE / "data" / "input_output_correlation.csv",
                       index_col=0)
    exp = pd.read_csv(
        BASE / "data" / "input_output_correlation_experimental_only.csv",
        index_col=0)

    pretty_rows = {"Crushing_wtpct": "Crushed tile", "ETP_wtpct": "ETP"}
    rows = [pretty_rows.get(ix, ix.replace("_wtpct", "")) for ix in full.index]
    cols = ["MOR", "WA", "Shrink."]
    A, B = full.to_numpy(), exp.to_numpy()

    F_A, F_M, F_B, F_MB, F_A2 = 14, 26, 32, 26, 14
    NFR = F_A + F_M + F_B + F_MB + F_A2

    fig, ax = plt.subplots(figsize=(6.8, 5.6), dpi=100)
    fig.subplots_adjust(left=.175, right=.965, top=.78, bottom=.13)
    im = ax.imshow(A, cmap=CORR_CMAP, vmin=-1, vmax=1, aspect="auto")

    ax.set_xticks(range(3), cols, fontsize=9.5)
    ax.set_yticks(range(len(rows)), rows, fontsize=9.5)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)

    # white value labels with a soft dark halo for readability
    cell_texts = [[ax.text(j, i, "", ha="center", va="center", fontsize=9.5,
                           fontweight="bold", color=FG,
                           path_effects=[pe.withStroke(linewidth=2.4,
                                                       foreground=BG + "CC")])
                   for j in range(3)] for i in range(len(rows))]

    # pulsing outlines on the two sign-reversal rows (AG98, PotashF)
    rev_rows = [0, full.index.get_loc("PotashF_wtpct")]
    rev_rects = []
    for r in rev_rows:
        rect = plt.Rectangle((-0.5, r - .5), 3, 1, fill=False,
                             edgecolor=PINK, lw=2.4, alpha=0, zorder=4)
        ax.add_patch(rect)
        rev_rects.append(rect)

    t_full = fig.text(.5, .90, "Full dataset (n = 248)", ha="center",
                      fontsize=12.5, fontweight="bold", color=VIOLET)
    t_exp = fig.text(.5, .90, "Experimental only (n = 48)", ha="center",
                     fontsize=12.5, fontweight="bold", color=CYAN, alpha=0)
    t_chip = fig.text(.5, .84, "", ha="center", fontsize=8.5, color=MUT)
    t_rev = fig.text(.5, .045,
                     "AG98: +0.26 → −0.81 · PotashF: −0.28 → +0.81 "
                     "— compositional-closure sign reversals",
                     ha="center", fontsize=8.6, fontweight="bold",
                     color=PINK, alpha=0)

    def set_matrix(C):
        for i in range(len(rows)):
            for j in range(3):
                cell_texts[i][j].set_text(f"{C[i, j]:+.2f}")
        im.set_data(C)

    def update(i):
        if i < F_A:
            set_matrix(A)
            t_full.set_alpha(1); t_exp.set_alpha(0)
            t_chip.set_text(f"synthetic-augmented · n = {248}")
            t_rev.set_alpha(0)
            for r in rev_rects:
                r.set_alpha(0)
        elif i < F_A + F_M:
            t = ease((i - F_A + 1) / F_M)
            set_matrix((1 - t) * A + t * B)
            t_full.set_alpha(1 - t); t_exp.set_alpha(t)
            t_chip.set_text(
                f"morphing · n = {int(round((1 - t) * 248 + t * 48))}")
        elif i < F_A + F_M + F_B:
            j = i - F_A - F_M
            set_matrix(B)
            t_full.set_alpha(0); t_exp.set_alpha(1)
            t_chip.set_text(f"48 lab batches only — closure flips the signs")
            t_rev.set_alpha(min(1, j / 6))
            pulse = .55 + .45 * np.sin(2 * np.pi * j / 10)
            for r in rev_rects:
                r.set_alpha(pulse)
        elif i < F_A + F_M + F_B + F_MB:
            t = ease((i - F_A - F_M - F_B + 1) / F_MB)
            set_matrix(t * A + (1 - t) * B)
            t_full.set_alpha(t); t_exp.set_alpha(1 - t)
            t_rev.set_alpha(max(0, 1 - 2 * t))
            for r in rev_rects:
                r.set_alpha(max(0, 1 - 2 * t))
            t_chip.set_text(
                f"morphing · n = {int(round(t * 248 + (1 - t) * 48))}")
        else:
            set_matrix(A)
            t_full.set_alpha(1); t_exp.set_alpha(0)
            t_chip.set_text(f"synthetic-augmented · n = {248}")
        return [im]

    anim = FuncAnimation(fig, update, frames=NFR, blit=False)
    anim.save(OUT / "correlation_flip.gif", writer=PillowWriter(fps=FPS))
    plt.close(fig)
    print(f"[corr]      {NFR} frames -> {OUT/'correlation_flip.gif'}")


# ═══════════════════════════════════════════════════════════════════════════
# 3. 3-D composition space — the two most important materials vs MOR,
#    lab batches (pink) inside the synthetic cloud (violet), rotating
# ═══════════════════════════════════════════════════════════════════════════
def make_space():
    ds = pd.read_csv(BASE / "data" / "dataset.csv")
    lab = ds[ds["source"] == "lab_batch"]
    syn = ds[ds["source"] == "synthetic"]
    NFR = 72

    fig = plt.figure(figsize=(6.1, 4.9), dpi=100)
    ax = fig.add_subplot(projection="3d")
    fig.subplots_adjust(left=.02, right=.96, top=.84, bottom=.06)

    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_pane_color((0.086, 0.106, 0.153, 1.0))   # PANEL
        axis.pane.set_edgecolor((0.19, 0.21, 0.24, 0.6))
        axis._axinfo["grid"].update(color=MUT, linewidth=.4, alpha=.25)

    ax.scatter(syn["AG98_wtpct"], syn["AG23_wtpct"], syn["MOR_MPa"],
               s=13, c=VIOLET, alpha=.35, depthshade=True, lw=0)
    ax.scatter(lab["AG98_wtpct"], lab["AG23_wtpct"], lab["MOR_MPa"],
               s=46, c=PINK, edgecolor="white", lw=.6, depthshade=False)

    ax.set_xlabel("AG98 (wt%)", fontsize=8.5, labelpad=2)
    ax.set_ylabel("AG23 (wt%)", fontsize=8.5, labelpad=2)
    ax.set_zlabel("MOR (MPa)", fontsize=8.5, labelpad=2)
    ax.tick_params(labelsize=7, pad=1, colors=MUT)
    ax.view_init(elev=20, azim=0)

    fig.text(.5, .955, "The training space, rotating",
             ha="center", fontsize=12.5, fontweight="bold", color=FG)
    fig.text(.5, .905, "48 lab batches (pink) + 200 synthetic (violet)\n"
             "two most important raw materials vs MOR",
             ha="center", fontsize=8, color=MUT, linespacing=1.4)

    def update(i):
        ax.view_init(elev=20 + 6 * np.sin(2 * np.pi * i / NFR),
                     azim=360 * i / NFR)
        return []

    anim = FuncAnimation(fig, update, frames=NFR, blit=False)
    anim.save(OUT / "composition_space.gif", writer=PillowWriter(fps=FPS))
    plt.close(fig)
    print(f"[space]     {NFR} frames -> {OUT/'composition_space.gif'}")


# ═══════════════════════════════════════════════════════════════════════════
# 4. Feature-importance race — bars grow, values count up
# ═══════════════════════════════════════════════════════════════════════════
def make_importance():
    imp = (pd.read_csv(BASE / "data" / "feature_importances.csv")
           .sort_values("importance", ascending=True).reset_index(drop=True))
    labels = list(imp["label"])
    vals = imp["importance"].to_numpy()
    n = len(imp)

    short = {"Potash Feldspar": "Potash Feld.", "Soda Feldspar": "Soda Feld.",
             "Na-Silicate": "Na-Silicate", "ETP Clay": "ETP Clay"}
    labels = [short.get(l, l) for l in labels]

    F_GROW, F_HOLD = 36, 26
    NFR = F_GROW + F_HOLD

    fig, ax = plt.subplots(figsize=(7.4, 4.3), dpi=100)
    fig.subplots_adjust(left=.24, right=.90, top=.82, bottom=.09)

    colors = []
    for idx in range(n):
        if idx == n - 1:
            colors.append(PINK)
        elif idx == n - 2:
            colors.append(VIOLET)
        elif idx == n - 3:
            colors.append(CYAN)
        else:
            colors.append("#3D4451")

    y = np.arange(n)
    bars = ax.barh(y, np.zeros(n), height=.62, color=colors,
                   edgecolor=BG, lw=.8)
    texts = [ax.text(0, yi, "", va="center", fontsize=9, fontweight="bold",
                     color=FG) for yi in y]
    ax.set_yticks(y, labels, fontsize=9)
    ax.set_xlim(0, vals.max() * 1.16)
    ax.set_xticks([])
    ax.grid(True, axis="x", ls="--", lw=.6, color=GRID)
    for s in ax.spines.values():
        s.set_visible(False)

    fig.text(.5, .94, "Which raw materials matter? — RF importances",
             ha="center", fontsize=12.5, fontweight="bold", color=FG)
    fig.text(.5, .875, "share of total importance · AG98 and AG23 dominate",
             ha="center", fontsize=8.5, color=MUT)

    def update(i):
        t = 1.0 if i >= F_GROW else ease_out(i / F_GROW)
        for b, v, tx in zip(bars, vals, texts):
            b.set_width(v * t)
            tx.set_x(v * t + vals.max() * .015)
            tx.set_text(f"{v * t * 100:4.1f}%" if t > .02 else "")
        return bars

    anim = FuncAnimation(fig, update, frames=NFR, blit=False)
    anim.save(OUT / "importance_race.gif", writer=PillowWriter(fps=FPS))
    plt.close(fig)
    print(f"[importance] {NFR} frames -> {OUT/'importance_race.gif'}")


# ═══════════════════════════════════════════════════════════════════════════
# 5. Synthetic vs experimental stripplot — points settle in, group means
#    draw, Mann-Whitney U p-values fade up (Fig. 3 of the paper)
# ═══════════════════════════════════════════════════════════════════════════
def make_stripplot():
    from scipy.stats import mannwhitneyu

    ds = pd.read_csv(BASE / "data" / "dataset.csv")
    syn = ds[ds["source"] == "synthetic"]
    lab = ds[ds["source"] == "lab_batch"]

    props = [("MOR_MPa", "Firing MOR (MPa)"),
             ("WA_pct", "Water absorption (%)"),
             ("Shrinkage_pct", "Fired shrinkage (%)")]
    pvals = [mannwhitneyu(syn[p], lab[p]).pvalue for p, _ in props]

    rng = np.random.default_rng(7)
    jit_syn = rng.uniform(-0.17, 0.17, len(syn))
    jit_lab = rng.uniform(-0.17, 0.17, len(lab))
    order_syn = rng.permutation(len(syn))
    order_lab = rng.permutation(len(lab))

    F_SYN, F_EXP, F_MEAN, F_BADGE, F_HOLD = 26, 16, 12, 10, 14
    NFR = F_SYN + F_EXP + F_MEAN + F_BADGE + F_HOLD

    fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.6), dpi=100)
    fig.subplots_adjust(left=.075, right=.985, top=.76, bottom=.14, wspace=.30)

    panels = []
    for ax, (col, label), pv in zip(axes, props, pvals):
        ys_s = syn[col].to_numpy()
        ys_l = lab[col].to_numpy()
        lo = min(ys_s.min(), ys_l.min())
        hi = max(ys_s.max(), ys_l.max())
        pad = (hi - lo) * .09
        ax.set_xlim(-.55, 1.55)
        ax.set_ylim(lo - pad, hi + pad)
        ax.set_xticks([0, 1], ["Synthetic\n(n=200)", "Experimental\n(n=48)"],
                      fontsize=8.5)
        ax.grid(True, axis="y", ls="--", lw=.6, color=GRID)
        ax.set_title(label, pad=8)
        for s in ax.spines.values():
            s.set_color(EDGE)

        sc = ax.scatter([], [], s=14, c=VIOLET, alpha=.55, lw=0, zorder=3)
        st = ax.scatter([], [], s=52, c=PINK, marker="*", edgecolor="white",
                         lw=.5, zorder=4)

        m_s = syn[col].mean()
        m_l = lab[col].mean()
        (ls,) = ax.plot([], [], ls=(0, (5, 4)), lw=1.6, color=VIOLET, alpha=0)
        (ll,) = ax.plot([], [], ls=(0, (5, 4)), lw=1.6, color=PINK, alpha=0)

        badge = ax.text(.985, .16, f"MWU p = {pv:.3f}", ha="right", va="bottom",
                        fontsize=9.5, fontweight="bold", color=CYAN, alpha=0,
                        bbox=dict(boxstyle="round,pad=0.32", fc=BG,
                                  ec=CYAN, lw=1.1))
        # Text.set_alpha does NOT drive the bbox patch, so hide it too
        # or an empty cyan box is visible long before the badge fades in.
        badge.get_bbox_patch().set_alpha(0)
        panels.append((sc, st, ls, ll, m_s, m_l, ys_s, ys_l, badge))

    fig.text(.5, .945, "Synthetic vs experimental — same distributions",
             ha="center", fontsize=12.5, fontweight="bold", color=FG)
    fig.text(.5, .885, "Mann-Whitney U per property · augment leaves the "
             "distributions untouched",
             ha="center", fontsize=8.5, color=MUT)

    def update(i):
        for (sc, st, ls, ll, m_s, m_l, ys_s, ys_l, badge) in panels:
            if i < F_SYN:
                k = max(1, int(ease((i + 1) / F_SYN) * len(ys_s)))
                sel = order_syn[:k]
                sc.set_offsets(np.column_stack([jit_syn[sel], ys_s[sel]]))
            elif i < F_SYN + F_EXP:
                k = max(1, int(ease((i - F_SYN + 1) / F_EXP) * len(ys_l)))
                sel = order_lab[:k]
                st.set_offsets(np.column_stack([1 + jit_lab[sel], ys_l[sel]]))
            elif i < F_SYN + F_EXP + F_MEAN:
                t = ease_out((i - F_SYN - F_EXP + 1) / F_MEAN)
                ls.set_alpha(.85 * t)
                ls.set_xdata(np.array([-.4, -.4 + .85 * t]))
                ls.set_ydata(np.array([m_s, m_s]))
                ll.set_alpha(.9 * t)
                ll.set_xdata(np.array([.15, .15 + .85 * t]))
                ll.set_ydata(np.array([m_l, m_l]))
            elif i < F_SYN + F_EXP + F_MEAN + F_BADGE:
                a = ease_out((i - F_SYN - F_EXP - F_MEAN + 1) / F_BADGE)
                badge.set_alpha(a)
                badge.get_bbox_patch().set_alpha(a)

    anim = FuncAnimation(fig, update, frames=NFR, blit=False)
    anim.save(OUT / "stripplot_animated.gif", writer=PillowWriter(fps=FPS))
    plt.close(fig)
    print(f"[stripplot] {NFR} frames -> {OUT/'stripplot_animated.gif'}")
    print(f"            MWU p-values: " +
          ", ".join(f"{p:.3f}" for p in pvals))


# ═══════════════════════════════════════════════════════════════════════════
# 6. Partial dependence — 8 raw-material panels × 3 targets; curves draw
#    themselves marginalised over the synthetic set, then morph into the
#    48-batch experimental marginalisation (Figs. 8 & 9 of the paper)
# ═══════════════════════════════════════════════════════════════════════════
def make_pdp():
    import json
    import joblib

    ds = pd.read_csv(BASE / "data" / "dataset.csv")
    cols = json.loads((BASE / "models" / "feature_cols.json").read_text())
    model = joblib.load(BASE / "models" / "forward_model.joblib")
    syn = ds[ds["source"] == "synthetic"]
    lab = ds[ds["source"] == "lab_batch"]

    mats = ["AG98", "AG22", "AG23", "SodaF", "PotashF",
            "Crushing", "ETP", "NaSil"]
    labels = {"AG98": "AG98", "AG22": "AG22", "AG23": "AG23",
              "SodaF": "Soda feld.", "PotashF": "Potash feld.",
              "Crushing": "Crushed tile", "ETP": "ETP clay",
              "NaSil": "Na-silicate"}
    tcols = ["MOR_MPa", "WA_pct", "Shrinkage_pct"]
    tnames = ["MOR", "WA", "Shrinkage"]
    tcolors = [PINK, CYAN, VIOLET]
    NGRID = 24

    grids = {m: np.linspace(ds[m + "_wtpct"].min(),
                            ds[m + "_wtpct"].max(), NGRID)
             for m in mats}

    def pdp_curves(bg):
        """{mat: (GRID, 3)} mean predictions per grid value."""
        out = {}
        for m in mats:
            cur = bg[cols].copy()
            ys = np.empty((NGRID, 3))
            for gi, v in enumerate(grids[m]):
                cur[m + "_wtpct"] = v
                ys[gi] = model.predict(cur).mean(axis=0)
            # min-max normalise each (mat, target) curve to [0, 1]
            for t in range(3):
                y = ys[:, t]
                span = y.max() - y.min()
                ys[:, t] = (y - y.min()) / span if span > 1e-12 else .5
            out[m] = ys
        return out

    Y_syn = pdp_curves(syn)
    Y_exp = pdp_curves(lab)

    F_DRAW, F_M1, F_H1, F_M2, F_H2 = 46, 26, 16, 26, 8
    NFR = F_DRAW + F_M1 + F_H1 + F_M2 + F_H2

    fig, axes = plt.subplots(2, 4, figsize=(9.4, 5.4), dpi=100)
    fig.subplots_adjust(left=.05, right=.985, top=.72, bottom=.075,
                       hspace=.44, wspace=.22)

    panels = {}
    for idx, (m, ax) in enumerate(zip(mats, axes.flat)):
        ax.set_title(labels[m], fontsize=9, pad=4)
        ax.set_ylim(-.07, 1.1)
        ax.set_yticks([])
        x = grids[m]
        ax.set_xticks([x[0], x[-1]])
        ax.set_xticklabels([f"{x[0]:.1f}", f"{x[-1]:.1f}"])
        ax.tick_params(labelsize=6.5, pad=1)
        ax.grid(True, ls="--", lw=.5, color=GRID)
        for s in ax.spines.values():
            s.set_color(EDGE)
        lines = []
        for t in range(3):
            (ln,) = ax.plot([], [], lw=1.8, color=tcolors[t])
            lines.append(ln)
        panels[m] = (lines, idx)

    fig.text(.5, .955, "Partial dependence — production Random Forest",
             ha="center", fontsize=12.5, fontweight="bold", color=FG)
    fig.text(.5, .915, "each response min–max normalised · x = raw-material wt%",
             ha="center", fontsize=8.5, color=MUT)
    t_s = fig.text(.5, .82, "marginalised over the 200 synthetic compositions",
                   ha="center", fontsize=10, fontweight="bold", color=VIOLET)
    t_e = fig.text(.5, .82, "marginalised over the 48 lab batches",
                   ha="center", fontsize=10, fontweight="bold", color=CYAN,
                   alpha=0)
    fig.legend(handles=[Line2D([], [], color=c, lw=1.8)
                         for c in tcolors], labels=tnames,
               loc="center", bbox_to_anchor=(.5, .87),
               ncol=3, frameon=False, fontsize=8.5,
               handlelength=1.4, columnspacing=1.2)

    def update(i):
        for m, (lines, idx) in panels.items():
            x = grids[m]
            if i < F_DRAW:
                # staggered draw: subplot idx starts at idx*3, each curve
                # adds a further 3-frame delay, 15 frames of drawing
                for t, ln in enumerate(lines):
                    p = np.clip((i - idx * 3 - t * 3) / 15, 0, 1)
                    k = int(ease_out(p) * (NGRID - 1)) + 1
                    ln.set_xdata(x[:k])
                    ln.set_ydata(Y_syn[m][:k, t])
            elif i < F_DRAW + F_M1:
                t = ease((i - F_DRAW + 1) / F_M1)
                for l, ln in enumerate(lines):
                    ln.set_xdata(x)
                    ln.set_ydata((1 - t) * Y_syn[m][:, l]
                                 + t * Y_exp[m][:, l])
                # swap the two labels quickly instead of crossfading,
                # so no ghost of both is ever visible at once
                t_s.set_alpha(max(0, 1 - 2 * t))
                t_e.set_alpha(max(0, 2 * t - 1))
            elif i < F_DRAW + F_M1 + F_H1:
                for l, ln in enumerate(lines):
                    ln.set_ydata(Y_exp[m][:, l])
            elif i < F_DRAW + F_M1 + F_H1 + F_M2:
                t = ease((i - F_DRAW - F_M1 - F_H1 + 1) / F_M2)
                for l, ln in enumerate(lines):
                    ln.set_ydata(t * Y_syn[m][:, l]
                                 + (1 - t) * Y_exp[m][:, l])
                t_s.set_alpha(max(0, 2 * t - 1))
                t_e.set_alpha(max(0, 1 - 2 * t))
            else:
                for l, ln in enumerate(lines):
                    ln.set_ydata(Y_syn[m][:, l])

    anim = FuncAnimation(fig, update, frames=NFR, blit=False)
    anim.save(OUT / "pdp_morph.gif", writer=PillowWriter(fps=FPS))
    plt.close(fig)
    print(f"[pdp]       {NFR} frames -> {OUT/'pdp_morph.gif'}")




# ═══════════════════════════════════════════════════════════════════════════
# 7. Forward-model comparison — mean LOO skill race across the screened
#    architectures, with the production pick fading in
def make_model_comparison():
    # leakage-free nested LOO-CV skills (manuscript Table 4)
    models = [("Random Forest", 0.578, "selected"),
              ("CatBoost",     0.578, "tied"),
              ("LightGBM",     0.553, None),
              ("XGBoost",      0.537, None),
              ("Linear reg.",  0.430, None),
              ("MLP",          0.410, None)]

    F_GROW, F_BDG, F_HOLD = 34, 12, 22
    NFR = F_GROW + F_BDG + F_HOLD

    fig, ax = plt.subplots(figsize=(8.4, 4.5), dpi=100)
    fig.subplots_adjust(left=.24, right=.92, top=.78, bottom=.16)

    names = [m[0] for m in models]
    vals = np.array([m[1] for m in models])
    tags = [m[2] for m in models]
    colors = [PINK if t == "selected" else
              (CYAN if t == "tied" else "#3D4451") for t in tags]

    y = np.arange(len(models))[::-1]
    bars = ax.barh(y, np.zeros(len(models)), height=.62, color=colors,
                   edgecolor=BG, lw=.8)
    texts = [ax.text(0, yi, "", va="center", fontsize=9.5, fontweight="bold",
                     color=FG) for yi in y]

    badge = ax.text(0, y[0], "SELECTED", va="center", fontsize=9,
                    fontweight="bold", color=BG, alpha=0,
                    bbox=dict(boxstyle="round,pad=0.32", fc=PINK, ec="none"))

    ax.set_yticks(y, names, fontsize=10)
    ax.tick_params(axis="x", labelsize=8.5, colors=MUT)
    ax.set_xlim(0, 0.72)
    ax.set_xlabel("mean LOO skill  (1 − MAE / MAE of a composition-blind baseline)",
                  fontsize=8.5, color=MUT)
    ax.grid(True, axis="x", ls="--", lw=.6, color=GRID)
    for sp in ax.spines.values():
        sp.set_visible(False)

    fig.text(.5, .94, "The architectures screened — the pick",
             ha="center", fontsize=12.5, fontweight="bold", color=FG)
    fig.text(.5, .885,
             "leakage-free nested LOO-CV on the 48 experimental batches · "
             "mean of the three targets",
             ha="center", fontsize=8.5, color=MUT)
    fig.text(.5, .055,
             "RF vs linear: MOR MAE −28.6% (p = 2.3×10⁻⁴) · shrinkage −35.1% · "
             "WA −9.5% (n.s.) — non-linearity's benefit is target-dependent",
             ha="center", fontsize=8, color=MUT)

    def update(i):
        t = 1.0 if i >= F_GROW else ease_out(i / F_GROW)
        for b, v, tx in zip(bars, vals, texts):
            b.set_width(v * t)
            tx.set_x(v * t + 0.012)
            tx.set_text(f"+{v * t:.3f}" if t > .05 else "")
        if i >= F_GROW:
            badge.set_alpha(ease_out(min(1, (i - F_GROW + 1) / F_BDG)))

    anim = FuncAnimation(fig, update, frames=NFR, blit=False)
    anim.save(OUT / "model_comparison.gif", writer=PillowWriter(fps=FPS))
    plt.close(fig)
    print(f"[comparison] {NFR} frames -> {OUT/'model_comparison.gif'}")


# 8. Validation panel — 6 target cards appear, per-property max-error bars
#    grow with counting labels, benchmark badges fade up (manuscript Table 5)
def make_validation():
    targets = [("V-1a", 54.0, 0.64, 10.80), ("V-1b", 50.1, 0.58, 11.00),
               ("V-2a", 57.7, 1.22, 11.80), ("V-2b", 60.6, 0.98, 11.30),
               ("V-3a", 63.1, 0.97, 12.00), ("V-3b", 69.7, 0.53, 10.30)]
    # (label, unit, min, max, color, fmt)
    ranges = [("MOR", "MPa", 0.120, 3.878, PINK, "{:.3f}"),
              ("Water abs.", "pp", 0.013, 0.328, CYAN, "{:.3f}"),
              ("Shrinkage", "pp", 0.000, 0.908, VIOLET, "{:.3f}")]

    F_TGT, F_BAR, F_BDG, F_HOLD = 30, 26, 12, 16
    NFR = F_TGT + F_BAR + F_BDG + F_HOLD

    fig, ax = plt.subplots(figsize=(9.6, 4.7), dpi=100)
    fig.subplots_adjust(left=.03, right=.985, top=.76, bottom=.13)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4.7)
    ax.axis("off")

    fig.text(.5, .95, "18 recipes fabricated & tested",
             ha="center", fontsize=12.5, fontweight="bold", color=FG)
    fig.text(.5, .89,
             "6 targets × 3 strategies · absolute errors — bar = worst case, "
             "dot = best case (own scale per property)",
             ha="center", fontsize=8.5, color=MUT)

    # left: 6 target cards (2 cols x 3 rows)
    cards = []
    for k, (name, mor, wa, shr) in enumerate(targets):
        col, row = k % 2, k // 2
        x0 = .18 + col * 1.62
        y0 = 3.9 - row * .98
        r = plt.Rectangle((x0, y0 - .62), 1.5, .82,
                          fc=PANEL, ec=EDGE, lw=1.2, alpha=0)
        ax.add_patch(r)
        t1 = ax.text(x0 + .09, y0 - .16, name, fontsize=10.5,
                     fontweight="bold", color=FG, alpha=0)
        t2 = ax.text(x0 + .09, y0 - .46,
                    f"{mor:.1f} · {wa:.2f} · {shr:.1f}",
                    fontsize=9, color=MUT, alpha=0)
        cards.append((r, t1, t2))
    ax.text(.2, 4.42, "target  MOR · WA · Shrink", fontsize=8.5, color=MUT)

    # right: 3 max-error bars, each on its own full scale
    x_left, x_right = 4.05, 9.55
    bars = []
    for j, (label, unit, lo, hi, color, fmt) in enumerate(ranges):
        yb = 3.7 - j * 1.06
        ax.text(x_left - .1, yb + .34, label, fontsize=9.5,
                fontweight="bold", color=color)
        ax.hlines(yb, x_left, x_right, colors=EDGE, lw=5)
        bar = ax.hlines(yb, x_left, x_left, colors=color, lw=5)
        dot = ax.plot([], [], marker="D", ms=7, color=color,
                      markeredgecolor=BG, markeredgewidth=.8)[0]
        lab = ax.text(x_left + (x_right - x_left) / 2, yb + .34, "",
                      fontsize=9, fontweight="bold", color=color)
        best = ax.text(0, 0, "", fontsize=7.5, color=MUT, ha="center")
        bars.append((bar, dot, lab, best, hi, lo, fmt, unit, yb))

    # bottom badges
    b1 = ax.text(4.6, .5, "17/18 within the ~4.7% MOR benchmark",
                fontsize=9.5, fontweight="bold", color=GREEN, alpha=0,
                ha="center")
    b2 = ax.text(7.6, .5, "cost ↓ 10/12", fontsize=9.5, fontweight="bold",
                 color=CYAN, alpha=0, ha="center")
    b3 = ax.text(9.0, .5, "CO₂ ↓ 6/12", fontsize=9.5, fontweight="bold",
                 color=VIOLET, alpha=0, ha="center")

    def set_bar(bar, w):
        segs = np.asarray(bar.get_segments()).copy()
        segs[0, 1, 0] = x_left + w   # x-coordinate of the 2nd point only
        bar.set_segments(segs)

    def update(i):
        # target cards
        for k, (r, t1, t2) in enumerate(cards):
            a = np.clip((i - k * 4 + 1) / 7, 0, 1) if i < F_TGT else 1
            r.set_alpha(.95 * a)
            t1.set_alpha(a)
            t2.set_alpha(a)
        # error bars
        for j, (bar, dot, lab, best, hi, lo, fmt, unit, yb) in enumerate(bars):
            t = (np.clip((i - F_TGT - j * 5 + 1) / 14, 0, 1)
                 if i >= F_TGT else 0)
            w = ease_out(t) * (x_right - x_left)
            set_bar(bar, w)
            lab.set_text(fmt.format(hi * t) + f" {unit} max" if t > .1 else "")
            if t >= 1:
                dot.set_data([x_left + (x_right - x_left) * lo / hi], [yb])
                best.set_position((x_left + (x_right - x_left) * lo / hi,
                                   yb - .3))
                best.set_text(f"best {fmt.format(lo)}")
            else:
                dot.set_data([], [])
                best.set_text("")
        # badges
        if i >= F_TGT + F_BAR:
            a = ease_out((i - F_TGT - F_BAR + 1) / F_BDG)
            b1.set_alpha(a); b2.set_alpha(a); b3.set_alpha(a)

    anim = FuncAnimation(fig, update, frames=NFR, blit=False)
    anim.save(OUT / "validation_panel.gif", writer=PillowWriter(fps=FPS))
    plt.close(fig)
    print(f"[validation] {NFR} frames -> {OUT/'validation_panel.gif'}")


if __name__ == "__main__":
    make_parity()
    make_correlation()
    make_space()
    make_importance()
    make_stripplot()
    make_pdp()
    make_model_comparison()
    make_validation()
    print("done.")
