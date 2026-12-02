r"""
The two figures of the XX experiments, read from the pickles only.  Every experiment
is drawn the same way: the error above, the cost below, on a shared x axis.

candidate_search.png   candidate_search.py: ours / solomonik / open_tt at m = 2 N_A, on
        the sizes N_A = 5, 10, ... for which all three candidates have all their runs.
        Error: marker = mean of the runs, box = the runs.  Cost: of one run.
        ours and open_tt have the same cost, so open_tt is drawn dashed with hollow
        markers on top of ours.  Dotted: the theoretical cost of ours (the bound of
        lem:mpop-cost with the constants of its proof), a polynomial of degree 4 in N_A.
param_sweeps.png       exp_param_sweeps.py, ours only: six experiments, one row per
        parameter (N_A, K, eta), left = fixed m, right = m by the theorem's rule.
        Error: marker = mean of the runs, band = +- one standard deviation.  Cost: of
        one sample.  The two error panels of a row share their y axis, and so do the
        two cost panels.

OUTPUT  results/paper_figures/
"""
import os
import pickle
import collections

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker

CANDIDATE = os.path.join("results", "candidate_search",
                         "xx_chi3_m2N_K4_M1000_reps10_rademacher_seed0")
SWEEPS = os.path.join("results", "param_sweeps",
                      "xx_chi3_N8_K4_m16_M1000_reps10_rademacher_seed0")
OUT = os.path.join("results", "paper_figures")

INK, MUTED, GRID = "#0b0b0b", "#52514e", "#d9d8d4"
BLUE = "#2a78d6"
# per candidate: the line + marker style, the same in the error and the cost panel
LOOK = {"ours": {"color": "#2a78d6", "marker": "o", "ms": 6, "lw": 2.2, "zorder": 2},
        "solomonik": {"color": "#eb6834", "marker": "s", "ms": 6, "lw": 1.6, "zorder": 2},
        "open_tt": {"color": "#1baf7a", "marker": "^", "ms": 10, "lw": 1.5, "ls": "--",
                    "markerfacecolor": "none", "markeredgewidth": 1.7, "zorder": 3}}


def load(root):
    recs = []
    for dirpath, _, files in os.walk(root):
        for name in files:
            if name.endswith(".pkl"):
                with open(os.path.join(dirpath, name), "rb") as f:
                    rec = pickle.load(f)
                if rec["done"]:
                    recs.append(rec)
    return recs


def style(ax):
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=9)


plt.rcParams.update({"font.size": 10, "axes.titlesize": 10.5, "axes.labelsize": 10,
                     "axes.labelcolor": INK, "axes.titlecolor": INK})
os.makedirs(OUT, exist_ok=True)

# ======================================================================================
# figure 1: candidate search, error above, cost below
# ======================================================================================
recs = load(CANDIDATE)
runs = collections.defaultdict(list)
for r in recs:
    runs[(r["x"], r["algo"])].append(r)
reps = max(len(v) for v in runs.values())
sizes = [x for x in range(5, 1000, 5)
         if all(len(runs.get((x, a), [])) == reps for a in LOOK)]
fig, (ax_e, ax_c) = plt.subplots(2, 1, figsize=(9, 8.5), sharex=True)
width = 0.8 * 5 / len(LOOK)
for i, (algo, look) in enumerate(LOOK.items()):
    col = look["color"]
    errs = [[r["rel_err"] for r in runs[(x, algo)]] for x in sizes]
    pos = [x + (i - (len(LOOK) - 1) / 2) * width for x in sizes]
    ax_e.boxplot(errs, positions=pos, widths=0.8 * width, patch_artist=True,
                 manage_ticks=False,
                 boxprops={"facecolor": col, "alpha": 0.22, "edgecolor": col},
                 medianprops={"color": col}, whiskerprops={"color": col},
                 capprops={"color": col},
                 flierprops={"marker": ".", "markersize": 4, "markeredgecolor": col})
    ax_e.plot(pos, [np.mean(e) for e in errs], label=algo, **look)
    ax_c.plot(sizes, [runs[(x, algo)][0]["cost"] for x in sizes], label=algo, **look)
# theoretical cost of ours: the bound of lem:mpop-cost with the constants of its proof.  One
# replica costs at most N loop iterations of 2 d D m^3 + d^2 D^2 m^2 each, the K blocks are
# then multiplied at (K - 1) m^3; times the M samples of a run.  With m = 2 N_A this is a
# polynomial of degree 4 in N_A.
theory = []
for x in sizes:
    r = runs[(x, "ours")][0]
    d, D, K, m = 2, max(r["bonds"]), r["K"], r["m"]
    theory.append(r["n_estimates"] * (K * x * (2 * d * D * m ** 3 + d ** 2 * D ** 2 * m ** 2)
                                      + (K - 1) * m ** 3))
ax_c.plot(sizes, theory, color=INK, ls=":", lw=1.8, zorder=1,
          label=r"theoretical cost of ours, $O(N_A^{4})$ at $m = 2N_A$")
# error axis: a run with error above 1 does not set the limit; it is written at the top
every = [r["rel_err"] for x in sizes for a in LOOK for r in runs[(x, a)]]
top = 1.12 * max(v for v in every if v <= 1.0)
ax_e.set_ylim(0, top)
for i, algo in enumerate(LOOK):
    for x in sizes:
        for r in runs[(x, algo)]:
            if r["rel_err"] > top:
                ax_e.annotate(f"one {algo} run at {r['rel_err']:.2f}",
                              (x + (i - (len(LOOK) - 1) / 2) * width, top),
                              textcoords="offset points", xytext=(6, -11), ha="left",
                              fontsize=8.5, color=MUTED)
ax_e.set_ylabel(f"relative error\n(marker: mean of {reps} runs, box: the runs)")
ax_e.set_title(r"XX chain  |  $m = 2N_A$  |  $K = 4$  |  $D = 9$  |  Rademacher",
               loc="left")
ax_e.legend(frameon=False, fontsize=9.5, loc="upper left")
ax_c.set_yscale("log")
ax_c.set_xticks(sizes)
ax_c.set_xlabel("sites $N_A$")
ax_c.set_ylabel("total contraction cost of one run")
ax_c.legend(frameon=False, fontsize=9.5, loc="lower right",
            title="ours and open_tt cost the same", title_fontsize=9)
style(ax_e); style(ax_c)
fig.tight_layout()
path = os.path.join(OUT, "candidate_search.png")
fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white"); plt.close(fig)
print(f"saved {path}   sizes used: {sizes}")

# ======================================================================================
# figure 2: parameter sweeps (ours): six experiments, each error above and cost below
# ======================================================================================
recs = load(SWEEPS)
rows = [("sites", "sites $N_A$", r"$K = 4$, $D = 9$"),
        ("K", "power $K$", r"$N_A = 8$, $D = 9$"),
        ("eta", r"$\eta = \mathrm{Tr}(A)/\|A\|_K$", r"$N_A = 5$, $K = 4$, $D = 25$")]
# linear x axis, like the candidate figure (a logarithmic x axis was tried and dropped,
# 2026-11-25: the quantity of interest is m, written at the points, not the x value)
for xscale, fname in (("linear", "param_sweeps.png"),):
    fig = plt.figure(figsize=(13, 17.5))
    outer = fig.add_gridspec(3, 2, hspace=0.24, wspace=0.24)
    letters = iter("abcdef")
    for row, (param, xlabel, fixed) in enumerate(rows):
        stats = {}
        for mode in ("fixed_m", "theorem_m"):
            by_x = collections.defaultdict(list)
            for r in recs:
                if r["sweep"] == param and r["mode"] == mode:
                    by_x[r["x"]].append(r)
            xs = sorted(by_x)
            vals = [[r["rel_err"] for r in by_x[x]] for x in xs]
            stats[mode] = {"xs": xs, "vals": vals,
                           "mean": np.array([np.mean(v) for v in vals]),
                           "std": np.array([np.std(v, ddof=1) for v in vals]),
                           "m": [by_x[x][0]["m"] for x in xs],
                           "cost": [by_x[x][0]["cost_per_sample"] for x in xs]}
        # one error axis and one cost axis for the two experiments of the row; a point whose
        # band is blown up by a single run (std > 1.5 mean) does not set the error limit
        tops = []
        for s in stats.values():
            calm = s["std"] <= 1.5 * s["mean"]
            tops += [s["mean"].max(), (s["mean"] + s["std"])[calm].max()]
        top = 1.12 * max(tops)
        costs = stats["fixed_m"]["cost"] + stats["theorem_m"]["cost"]
        cost_lim = (min(costs) / 3.0, max(costs) * 6.0)
        ticks = stats["fixed_m"]["xs"]
        tick_labels = [f"{t:.2f}" if param == "eta" else f"{t:g}" for t in ticks]
        for col, mode in enumerate(("fixed_m", "theorem_m")):
            s = stats[mode]
            inner = outer[row, col].subgridspec(2, 1, hspace=0.07, height_ratios=[1.15, 1])
            ax_e = fig.add_subplot(inner[0])
            ax_c = fig.add_subplot(inner[1], sharex=ax_e)
            # ---- error (above)
            ax_e.fill_between(s["xs"], np.clip(s["mean"] - s["std"], 0, None),
                              s["mean"] + s["std"], color=BLUE, alpha=0.18, lw=0,
                              label=r"$\pm$ one standard deviation")
            ax_e.plot(s["xs"], s["mean"], marker="o", ms=5.5, lw=1.8, color=BLUE,
                      label=f"mean of {len(s['vals'][0])} runs")
            for x, mu, sd, v in zip(s["xs"], s["mean"], s["std"], s["vals"]):
                if sd > 1.5 * mu:
                    ax_e.text(0.03, 0.96, f"at {x:g}: one run at {max(v):.1f} (band cut off)",
                              transform=ax_e.transAxes, ha="left", va="top", fontsize=8.5,
                              color=MUTED)
            ax_e.set_ylim(0, top)
            ax_e.set_ylabel("relative error")
            m_txt = f"fixed $m = {s['m'][0]}$" if mode == "fixed_m" else "$m$ by the theorem's rule"
            ax_e.set_title(f"({next(letters)})  {xlabel},  {m_txt}", loc="left")
            plt.setp(ax_e.get_xticklabels(), visible=False)
            if row == 0 and col == 0:
                ax_e.legend(frameon=False, fontsize=9, loc="upper left")
            style(ax_e)
            # ---- cost (below)
            ax_c.plot(s["xs"], s["cost"], marker="o", ms=5.5, lw=1.8, color=BLUE)
            if mode == "theorem_m":
                for x, c, m in zip(s["xs"], s["cost"], s["m"]):
                    ax_c.annotate(f"$m$={m}", (x, c), textcoords="offset points",
                                  xytext=(0, 7), ha="center", fontsize=8, color=MUTED)
            ax_c.set_yscale("log")
            ax_c.set_ylim(*cost_lim)
            ax_c.set_xscale(xscale)                      # shared with the error panel
            ax_c.set_xticks(ticks); ax_c.set_xticklabels(tick_labels)
            ax_c.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
            ax_c.set_xlabel(f"{xlabel}    ({fixed})"
                            + ("    [log scale]" if xscale == "log" else ""))
            ax_c.set_ylabel("cost of one sample")
            style(ax_c)
    path = os.path.join(OUT, fname)
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white"); plt.close(fig)
    print(f"saved {path}")
