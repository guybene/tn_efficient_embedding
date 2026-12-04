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

The block of the tree holds an m^4 chi^2 d intermediate per sample and its cost grows
like m^4, so the constant eps of the rule is chosen by run time (CONFIG).

The whole experiment is run once per K of CONFIG "K_list", on the SAME spectra; the eta
of a spectrum depends on K, so every K has its own x values, its own m and its own folder.

FOLDER  results/tree_eta/<tag>/          (one per K; the tag carries K)
  vs_eta/<mode>/t=<t>/m=<m>/rep=<i>.pkl     one pickle per run (skipped if done)
  spectra.json                               per point: t, eta, the eigenvalues, m per mode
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
    "d": 6,                     # physical legs; isometric cores need chi <= d
    "chi": 6,                   # bonds; the eigenvalues need eigenvalues <= chi^2
    "eigenvalues": 36,
    "op_seed": 0,
    "dist": "rademacher",
    "seed": 0,

    "K_list": [4, 8],           # the whole experiment once per K, K = 4 first; own folder each
    "m": 4,                     # the fixed sketch size, and the base of the rule
    "eps": 1 / 90,              # theorem_m: m = m * max{1, eta^2 eps}.  The constant is set
                                # by run time: the largest m (flat spectrum, K = 8) is 24,
                                # ~21 server hours; 1/105 gives a largest m of 20, ~11 hours
    # spectrum [1, t, ..., t]: spiked -> flat, ten points evenly spaced in the eta of K = 8
    #   K = 8: eta = 1.17 3.60 6.03 8.45 10.88 13.30 15.73 18.15 20.58 23.00
    #          theorem_m gives m = 4 4 4 4 5 8 11 15 19 24
    #   K = 4: eta = 1.17 3.60 6.00 8.31 10.35 11.96 13.09 13.83 14.31 14.70
    #          theorem_m gives m = 4 4 4 4 5 6 8 9 9 10
    # (the first run, 2026-12-02: d = chi = 4, 16 eigenvalues, K = 8, eps = 1/20,
    #  t = 0.01, 0.125, 0.245, 0.385, 1.0, m = 4, 4, 4, 9, 26)
    "t_list": [0.005, 0.0743, 0.1436, 0.2129, 0.2822, 0.3518, 0.4227, 0.4982, 0.591, 1.0],
    "modes": ["fixed_m", "theorem_m"],
    "M": 1000,                  # single estimates averaged into ONE estimate = one run
    "reps": 10,                 # independent runs per point

    "mem_gb": 8.0,              # per batch, for the block's m^4 chi^2 d complex intermediate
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
    spectra = []                # the points of the sweep; saved as spectra.json
    for t in cfg["t_list"]:
        spectrum = [1.0] + [t] * (cfg["eigenvalues"] - 1)
        eta = eta_of(spectrum, K)
        spectra.append({"t": t, "eta": eta, "eigenvalues": spectrum,
                        "m": {"fixed_m": cfg["m"],
                              "theorem_m": round(cfg["m"] * max(1.0, eta ** 2 * cfg["eps"]))}})
    with open(_lp(os.path.join(folder, "spectra.json")), "w") as f:
        json.dump(spectra, f, indent=2)
    for mode in cfg["modes"]:
        for point in spectra:
            t, eta, m = point["t"], point["eta"], point["m"][mode]
            op = TreeOp(point["eigenvalues"], d=cfg["d"], chi=cfg["chi"],
                        seed=cfg["op_seed"], device=DEVICE)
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
    t0 = time.time()
    for K in (CONFIG if cfg is None else cfg)["K_list"]:
        cfg_K = {**(CONFIG if cfg is None else cfg), "K": K}
        tag = (f"tree_d{cfg_K['d']}_chi{cfg_K['chi']}_eig{cfg_K['eigenvalues']}_K{K}"
               f"_m{cfg_K['m']}_M{cfg_K['M']}_reps{cfg_K['reps']}_{cfg_K['dist']}"
               f"_seed{cfg_K['seed']}_t{cfg_K['t_list'][0]}-{cfg_K['t_list'][-1]}"
               f"_eps1over{round(1 / cfg_K['eps'])}")
        folder = os.path.join(cfg_K["out_root"], tag)
        os.makedirs(_lp(folder), exist_ok=True)
        json.dump(cfg_K, open(_lp(os.path.join(folder, "config.json")), "w"), indent=2,
                  default=str)
        run(cfg_K, folder)
        plot(cfg_K, folder)
        print(f"\nK = {K} done at {time.time() - t0:.0f}s  ->  {os.path.abspath(folder)}",
              flush=True)
    print(f"\ndone in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
