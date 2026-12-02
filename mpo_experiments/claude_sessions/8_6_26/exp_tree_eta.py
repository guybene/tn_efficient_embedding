# %% [markdown]
# TREE ETA -- alg:trace on the general tree operator: error and cost vs eta
# ===================================================================================
r"""
Our sketch only (TREE_REGISTRY["tree"]) on the general tree operator of sketches.py
(TreeOp), whose nonzero eigenvalues are an INPUT.  The spectrum has CONFIG
"eigenvalues" entries,

    [1, t, t, ..., t],      t from CONFIG "t_list",

so a small t is a spiked spectrum and t = 1 is the flat one.  The x value of a point
is the eta of that spectrum, eta = Tr(A) / ||A||_K (Schatten-K): 1 for rank one,
r^(1 - 1/K) for the flat spectrum with r eigenvalues.  Everything else is fixed.

One RUN = M single estimates of Tr(A^K) averaged into one estimate; every point is
run `reps` times independently (own seed per run).  Two MODES:
  fixed_m     m stays at CONFIG "m"
  theorem_m   m = CONFIG "m" * max{1, eta^2 eps}, the dependence of the sketch size of
              cor:k-gaussian on eta: no dependence while eta^2 eps <= 1, then like
              eta^2.  eps = CONFIG "eps" is the accuracy that enters the rule.
The figure draws each mode as the error above (mean of the runs, +- one standard
deviation band) and the cost of one sample below (the exact _ec tally).

The block of the tree holds an m^4 chi^2 d intermediate per sample, so m cannot follow
a large eta without the max: with 16 eigenvalues and K = 8, m = 4 eta^2 would reach 512.

FOLDER  results/tree_eta/<tag>/
  vs_eta/<mode>/t=<t>/m=<m>/rep=<i>.pkl     one pickle per run (skipped if done)
  plots/tree_eta.png, plots/summary.json, config.json
"""

# %% [1] imports -------------------------------------------------------------------------
import os
import json
import time

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sketches import TreeOp, TREE_REGISTRY, estimate_cost
from exp_general_tn import (single_estimates, seed_for, load_pkl, save_pkl, load_units,
                            _lp, peak_rss_mb, DEVICE)

# %% [2] CONFIG --------------------------------------------------------------------------
CONFIG = {
    "d": 4,                     # physical legs; isometric cores need chi <= d
    "chi": 4,                   # bonds; the eigenvalues need eigenvalues <= chi^2
    "eigenvalues": 16,
    "op_seed": 0,
    "dist": "rademacher",
    "seed": 0,

    "K": 8,
    "m": 4,                     # the fixed sketch size, and the base of the rule
    "eps": 1 / 20,              # theorem_m: m = m * max{1, eta^2 eps}
    "t_list": [0.01, 0.125, 0.245, 0.385, 1.0],   # spectrum [1, t, ..., t]: spiked -> flat
                                # (eta = 1.15, 2.87, 4.67, 6.77, 11.31 at K = 8)
    "modes": ["fixed_m", "theorem_m"],
    "M": 1000,                  # single estimates averaged into ONE estimate = one run
    "reps": 10,                 # independent runs per point

    "mem_gb": 4.0,              # per batch, for the block's m^4 chi^2 d complex intermediate
    "out_root": os.path.join("results", "tree_eta"),
}


# %% [3] eta of a spectrum ---------------------------------------------------------------
def eta_of(spectrum, K):
    """eta = Tr(A) / ||A||_K (Schatten-K), from the input spectrum."""
    s = np.asarray(spectrum, dtype=float)
    return float(s.sum() / (s ** K).sum() ** (1.0 / K))


# %% [4] one unit = one run at one point -------------------------------------------------
def run_unit(cfg, path, op, K, m, context):
    """M single estimates at sketch size m; est = their mean (one run's estimate)."""
    rec = load_pkl(path)
    if rec is not None and rec["done"]:
        return rec
    t0 = time.time()
    seed_for(cfg, path)
    sk = TREE_REGISTRY["tree"](m, d=op.d, dist=cfg["dist"], device=DEVICE)
    c = max(1, int(cfg["mem_gb"] * 1e9) // (16 * m ** 4 * op.chi ** 2 * op.d))
    sk.chunk = lambda K, c=c: c
    tv = op.true_pk(K)
    pool = single_estimates(sk, op, K, cfg["M"])
    est = pool.mean().item()
    rec = {**context, "K": K, "m": m, "d": op.d, "chi": op.chi,
           "spectrum": op.spectrum.cpu().numpy(), "true": tv,
           "n_estimates": cfg["M"], "pool": pool.numpy(), "est": est,
           "rel_err": abs(est - tv) / abs(tv),
           "cost_per_sample": estimate_cost(sk, op, K),
           "seconds": time.time() - t0, "peak_rss_mb": peak_rss_mb(), "done": True}
    save_pkl(path, rec)
    return rec


def run(cfg, folder):
    K = cfg["K"]
    for mode in cfg["modes"]:
        for t in cfg["t_list"]:
            spectrum = [1.0] + [t] * (cfg["eigenvalues"] - 1)
            eta = eta_of(spectrum, K)
            op = TreeOp(spectrum, d=cfg["d"], chi=cfg["chi"], seed=cfg["op_seed"],
                        device=DEVICE)
            m = cfg["m"]
            if mode == "theorem_m":
                m = round(cfg["m"] * max(1.0, eta ** 2 * cfg["eps"]))
            for rep in range(cfg["reps"]):
                path = os.path.join(folder, "vs_eta", mode, f"t={t}", f"m={m}",
                                    f"rep={rep}.pkl")
                rec = run_unit(cfg, path, op, K, m,
                               {"sweep": "eta", "mode": mode, "t": t, "x": eta,
                                "rep": rep})
                print(f"  [vs eta {mode}] t={t:<5} eta={eta:5.2f} m={m:3d} rep={rep}  "
                      f"rel_err={rec['rel_err']:.3f}  cost/sample="
                      f"{rec['cost_per_sample']:.2e}  ({rec['seconds']:.0f}s)", flush=True)


# %% [5] plot: per mode the error above and the cost of one sample below -------------------
def plot(cfg, folder):
    plots = os.path.join(folder, "plots")
    os.makedirs(_lp(plots), exist_ok=True)
    ink, muted, grid, blue = "#0b0b0b", "#52514e", "#d9d8d4", "#2a78d6"
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 10.5, "axes.labelsize": 10,
                         "axes.labelcolor": ink, "axes.titlecolor": ink})
    recs = load_units(os.path.join(folder, "vs_eta"))
    stats, summary = {}, {}
    for mode in cfg["modes"]:
        runs = {}                                     # eta -> the runs at that spectrum
        for r in recs:
            if r["mode"] == mode:
                runs.setdefault(r["x"], []).append(r)
        if not runs:
            continue
        xs = sorted(runs)
        vals = [[r["rel_err"] for r in runs[x]] for x in xs]
        stats[mode] = {"xs": xs, "vals": vals,
                       "mean": np.array([np.mean(v) for v in vals]),
                       "std": np.array([np.std(v, ddof=1) if len(v) > 1 else 0.0
                                        for v in vals]),
                       "m": [runs[x][0]["m"] for x in xs],
                       "cost": [runs[x][0]["cost_per_sample"] for x in xs]}
        summary[mode] = [{"eta": x, "t": runs[x][0]["t"], "m": m, "runs": len(v),
                          "rel_err_mean": float(mu), "rel_err_std": float(sd),
                          "rel_errs": v, "cost_per_sample": c}
                         for x, m, v, mu, sd, c in zip(xs, stats[mode]["m"], vals,
                                                       stats[mode]["mean"],
                                                       stats[mode]["std"],
                                                       stats[mode]["cost"])]
    if not stats:
        return
    # one error axis and one cost axis for the two modes
    top = 1.12 * max((s["mean"] + s["std"]).max() for s in stats.values())
    costs = [c for s in stats.values() for c in s["cost"]]
    cost_lim = (min(costs) / 3.0, max(costs) * 6.0)
    xlabel = r"$\eta = \mathrm{Tr}(A)/\|A\|_K$"
    fig = plt.figure(figsize=(6.5 * len(stats), 6.2))
    outer = fig.add_gridspec(1, len(stats), wspace=0.24)
    for col, (mode, s) in enumerate(stats.items()):
        inner = outer[0, col].subgridspec(2, 1, hspace=0.07, height_ratios=[1.15, 1])
        ax_e = fig.add_subplot(inner[0])
        ax_c = fig.add_subplot(inner[1], sharex=ax_e)
        ax_e.fill_between(s["xs"], np.clip(s["mean"] - s["std"], 0, None),
                          s["mean"] + s["std"], color=blue, alpha=0.18, lw=0,
                          label=r"$\pm$ one standard deviation")
        ax_e.plot(s["xs"], s["mean"], marker="o", ms=5.5, lw=1.8, color=blue,
                  label=f"mean of {len(s['vals'][0])} runs")
        ax_e.set_ylim(0, top)
        ax_e.set_ylabel("relative error")
        m_txt = f"fixed $m = {s['m'][0]}$" if mode == "fixed_m" else "$m$ by the theorem's rule"
        ax_e.set_title(f"({'ab'[col]})  {xlabel},  {m_txt}", loc="left")
        plt.setp(ax_e.get_xticklabels(), visible=False)
        if col == 0:
            ax_e.legend(frameon=False, fontsize=9, loc="upper left")
        ax_c.plot(s["xs"], s["cost"], marker="o", ms=5.5, lw=1.8, color=blue)
        if mode == "theorem_m":
            for x, c, m in zip(s["xs"], s["cost"], s["m"]):
                ax_c.annotate(f"$m$={m}", (x, c), textcoords="offset points",
                              xytext=(0, 7), ha="center", fontsize=8, color=muted)
        ax_c.set_yscale("log")
        ax_c.set_ylim(*cost_lim)
        ax_c.set_xticks(s["xs"]); ax_c.set_xticklabels([f"{x:.2f}" for x in s["xs"]])
        ax_c.set_xlabel(f"{xlabel}    (tree operator, {cfg['eigenvalues']} eigenvalues, "
                        f"$K = {cfg['K']}$)")
        ax_c.set_ylabel("cost of one sample")
        for ax in (ax_e, ax_c):
            ax.grid(True, color=grid, lw=0.6)
            ax.set_axisbelow(True)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            for side in ("left", "bottom"):
                ax.spines[side].set_color(muted)
            ax.tick_params(colors=muted, labelsize=9)
    path = os.path.join(plots, "tree_eta.png")
    fig.savefig(_lp(path), dpi=200, bbox_inches="tight", facecolor="white"); plt.close(fig)
    print(f"  saved {path}")
    with open(_lp(os.path.join(plots, "summary.json")), "w") as f:
        json.dump(summary, f, indent=2, default=str)


# %% [6] main ------------------------------------------------------------------------------
def main(cfg=None):
    cfg = dict(CONFIG if cfg is None else cfg)
    tag = (f"tree_d{cfg['d']}_chi{cfg['chi']}_eig{cfg['eigenvalues']}_K{cfg['K']}"
           f"_m{cfg['m']}_M{cfg['M']}_reps{cfg['reps']}_{cfg['dist']}_seed{cfg['seed']}")
    folder = os.path.join(cfg["out_root"], tag)
    os.makedirs(_lp(folder), exist_ok=True)
    json.dump(cfg, open(_lp(os.path.join(folder, "config.json")), "w"), indent=2, default=str)
    t0 = time.time()
    run(cfg, folder)
    plot(cfg, folder)
    print(f"\ndone in {time.time() - t0:.0f}s  ->  {os.path.abspath(folder)}")


if __name__ == "__main__":
    main()
