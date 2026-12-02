# %% [markdown]
# EPS DELTA -- the smallest sketch size of alg:mpop that reaches (eps, delta)
# ===================================================================================
r"""
Our sketch only (alg:mpop, XX_REGISTRY["ours"]) on rho_A of the XX ground state at ONE
fixed point (CONFIG sites, K, chi_max).  ONE ESTIMATE = the mean of M samples of E_K.
For a sketch size m, `estimates` independent estimates are drawn and

    fail(m) = the fraction of them with |estimate - Tr(A^K)| > eps Tr(A^K).

m reaches (eps, delta) iff fail(m) <= delta.  THE SEARCH returns the smallest such m:
  1. it starts at the m of the theory, the sketch size of lem:mpop-correct
         max{1, eta^2 eps} / eps^2 * (N log d + log(K / delta)),
     scaled so that the FIRST point of the sweep starts at CONFIG "m_start";
  2. from there m is multiplied by CONFIG "grow" while it fails (divided while it
     passes) until a failing m and a passing m enclose the answer;
  3. binary search between the two.
Every (point, run) is its own search with its own samples; every point is searched
`reps` times.

TWO SWEEPS, everything else fixed:
  delta   delta = 1/2, 1/4, 1/8, 1/16, 1/32  at eps = 1/10     expected  m ~ log(1/delta)
  eps     eps = 1/2, 1/3, 1/4, 1/5, 1/6      at delta = 1/8    expected  m ~ 1/eps^2
The figure: per sweep, a box of the runs' smallest m at every point and their mean as
the marker.  The x axis of the delta sweep is linear in log(1/delta) and the one of
the eps sweep is linear in 1/eps^2, so both expectations are straight lines.

FOLDER  results/eps_delta/<tag>/
  vs_<sweep>/<sweep>=1_<n>/rep=<i>.pkl   one pickle per search, rewritten after every
                                          evaluated m (a rerun resumes the search)
  plots/eps_delta.png, plots/summary.json, config.json
"""

# %% [1] imports -------------------------------------------------------------------------
import os
import json
import math
import time

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sketches import XX_REGISTRY, build_xx_mps
from exp_xx import (cost_formula, single_estimates, seed_for, load_pkl, save_pkl,
                    load_units, _lp, peak_rss_mb, DEVICE)

# %% [2] CONFIG --------------------------------------------------------------------------
CONFIG = {
    "dist": "rademacher",
    "seed": 0,

    "sites": 5,                 # N_A (L = 2 N_A)
    "K": 4,
    "chi_max": 3,               # MPO bond D = chi_max^2 = 9

    "M": 100,                   # samples of E_K averaged into ONE estimate
    "estimates": 100,           # estimates per sketch size: fail(m) is a fraction of these
    "reps": 10,                 # independent searches per point

    "sweeps": ["eps", "delta"],             # run order: the cheap sweep first
    "inv_delta_list": [2, 4, 8, 16, 32],    # delta = 1/2 ... 1/32,
    "inv_eps": 10,                          #   at eps = 1/10
    "inv_eps_list": [2, 3, 4, 5, 6],        # eps = 1/2 ... 1/6,
    "inv_delta": 8,                         #   at delta = 1/8

    # the search: start of the FIRST point of each sweep (the other points start at the
    # theory's size relative to it), the factor of the enclosing step, the largest m
    "m_start": {"eps": 5, "delta": 13},
    "grow": 1.5,
    "m_max": 200,

    "chunk_budget": 1_000_000,  # samples per batch = budget // (m^2 chi), >= 4
    "out_root": os.path.join("results", "eps_delta"),
}


# %% [3] the sketch size of the theory ---------------------------------------------------
def theory_size(op, K, inv_eps, inv_delta):
    """The sketch size of lem:mpop-correct up to its constant, as a function of eps and
    delta: max{1, eta^2 eps} / eps^2 * (N log d + log(K / delta))."""
    eta = float(op.spectrum.sum() / (op.spectrum ** K).sum() ** (1.0 / K))
    return (max(1.0, eta ** 2 / inv_eps) * inv_eps ** 2
            * (op.n_sites * math.log(op.d) + math.log(K * inv_delta)))


# %% [4] one unit = one search of the smallest m at one point ------------------------------
def run_unit(cfg, path, op, bonds, inv_eps, inv_delta, start, context):
    """Smallest m in [1, m_max] with fail(m) <= delta (None if even m_max fails).  Every
    evaluated m is written to the pickle before the next one starts."""
    rec = load_pkl(path)
    if rec is not None and rec["done"]:
        return rec
    K, n_est, M = cfg["K"], cfg["estimates"], cfg["M"]
    if rec is None:
        rec = {**context, "sites": op.n_sites, "K": K, "bonds": bonds,
               "inv_eps": inv_eps, "inv_delta": inv_delta, "M": M, "estimates": n_est,
               "true": op.true_pk(K), "m_start": start, "evals": {}, "m_star": None,
               "cost_per_sample": None, "seconds": 0.0, "peak_rss_mb": None,
               "done": False}

    def passes(m):
        if m not in rec["evals"]:
            t0 = time.time()
            seed_for(cfg, path, m)
            sk = XX_REGISTRY["ours"](op.n_sites, op.chi, m, cfg["dist"], DEVICE)
            c = max(4, cfg["chunk_budget"] // (m ** 2 * op.chi))
            sk.chunk = lambda K, c=c: c
            pool = single_estimates(sk, op, K, n_est * M)
            means = (pool.reshape(n_est, M).mean(dim=1) / rec["true"]).numpy()
            n_fail = int((np.abs(means - 1.0) * inv_eps > 1.0).sum())
            rec["evals"][m] = {"means": means, "n_fail": n_fail,
                               "seconds": time.time() - t0}
            rec["seconds"] += time.time() - t0
            rec["peak_rss_mb"] = peak_rss_mb()
            save_pkl(path, rec)
            print(f"      m={m:4d}  fail={n_fail}/{n_est}  "
                  f"({rec['evals'][m]['seconds']:.0f}s)", flush=True)
        return rec["evals"][m]["n_fail"] * inv_delta <= n_est

    lo, hi = None, None                       # lo: a failing m, hi: a passing m
    if passes(start):
        hi = start
        while hi > 1:                         # divide while it passes
            m = max(1, min(hi - 1, int(hi / cfg["grow"])))
            if passes(m):
                hi = m
            else:
                lo = m
                break
        if lo is None:                        # m = 1 passes
            lo = 0
    else:
        lo = start
        while lo < cfg["m_max"]:              # multiply while it fails
            m = min(cfg["m_max"], max(lo + 1, math.ceil(lo * cfg["grow"])))
            if passes(m):
                hi = m
                break
            lo = m
    if hi is not None:
        while hi - lo > 1:                    # binary search between lo and hi
            mid = (lo + hi) // 2
            if passes(mid):
                hi = mid
            else:
                lo = mid
        rec["m_star"] = hi
        rec["cost_per_sample"] = cost_formula("ours", bonds, op.d, hi, 1, K)
    rec["done"] = True
    save_pkl(path, rec)
    return rec


def run(cfg, folder):
    op = build_xx_mps(cfg["sites"], cfg["chi_max"], device=DEVICE)
    bonds = [c.shape[0] for c in op.mpo_cores] + [op.mpo_cores[-1].shape[3]]
    print(f"  [xx NA={cfg['sites']}] chi={op.chi}  bonds={bonds}  "
          f"spectrum={[round(v, 4) for v in op.spectrum.tolist()]}")
    for rep in range(cfg["reps"]):
        for sweep in cfg["sweeps"]:
            if sweep == "eps":
                points = [(n, cfg["inv_delta"]) for n in cfg["inv_eps_list"]]
            else:
                points = [(cfg["inv_eps"], n) for n in cfg["inv_delta_list"]]
            first = theory_size(op, cfg["K"], *points[0])
            for inv_eps, inv_delta in points:
                n = inv_eps if sweep == "eps" else inv_delta
                start = max(1, round(cfg["m_start"][sweep]
                                     * theory_size(op, cfg["K"], inv_eps, inv_delta) / first))
                print(f"  [rep {rep}  vs {sweep} = 1/{n}]  eps=1/{inv_eps}  "
                      f"delta=1/{inv_delta}  start m={start}", flush=True)
                path = os.path.join(folder, f"vs_{sweep}", f"{sweep}=1_{n}",
                                    f"rep={rep}.pkl")
                rec = run_unit(cfg, path, op, bonds, inv_eps, inv_delta, start,
                               {"sweep": sweep, "inv": n, "rep": rep})
                print(f"    -> smallest m = "
                      f"{'above m_max' if rec['m_star'] is None else rec['m_star']}  "
                      f"({len(rec['evals'])} sizes tried, {rec['seconds']:.0f}s)", flush=True)


# %% [5] plot: per sweep a box of the runs at every point, the mean as the marker ----------
def plot(cfg, folder):
    plots = os.path.join(folder, "plots")
    os.makedirs(_lp(plots), exist_ok=True)
    ink, muted, grid, blue = "#0b0b0b", "#52514e", "#d9d8d4", "#2a78d6"
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 10.5, "axes.labelsize": 10,
                         "axes.labelcolor": ink, "axes.titlecolor": ink})
    panels = {"delta": (lambda n: math.log2(n),
                        rf"$\delta$ sweep at $\varepsilon = 1/{cfg['inv_eps']}$",
                        r"$\delta$    (axis linear in $\log(1/\delta)$)"),
              "eps": (lambda n: n ** 2,
                      rf"$\varepsilon$ sweep at $\delta = 1/{cfg['inv_delta']}$",
                      r"$\varepsilon$    (axis linear in $1/\varepsilon^{2}$)")}
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    summary = {}
    for ax, letter, (sweep, (pos_of, title, xlabel)) in zip(axes, "ab", panels.items()):
        runs = {}                                     # the swept integer -> its searches
        for r in load_units(os.path.join(folder, f"vs_{sweep}")):
            runs.setdefault(r["inv"], []).append(r)
        if runs:
            ns = sorted(runs)
            pos = [pos_of(n) for n in ns]
            found = [[r["m_star"] for r in runs[n] if r["m_star"] is not None] for n in ns]
            summary[f"vs_{sweep}"] = [
                {sweep: f"1/{n}", "runs": len(runs[n]), "m_star": v,
                 "above_m_max": len(runs[n]) - len(v),
                 "mean": float(np.mean(v)) if v else None,
                 "std": float(np.std(v, ddof=1)) if len(v) > 1 else 0.0,
                 "m_start": runs[n][0]["m_start"],
                 "seconds": float(sum(r["seconds"] for r in runs[n]))}
                for n, v in zip(ns, found)]
            width = 0.5 * min([b - a for a, b in zip(pos, pos[1:])] or [1.0])
            shown = [(p, v) for p, v in zip(pos, found) if v]
            ax.boxplot([v for _, v in shown], positions=[p for p, _ in shown],
                       widths=width, patch_artist=True, manage_ticks=False,
                       boxprops={"facecolor": blue, "alpha": 0.22, "edgecolor": blue},
                       medianprops={"color": blue}, whiskerprops={"color": blue},
                       capprops={"color": blue},
                       flierprops={"marker": ".", "markersize": 4,
                                   "markeredgecolor": blue})
            ax.plot([p for p, _ in shown], [np.mean(v) for _, v in shown], marker="o",
                    ms=6, lw=2.0, color=blue)
            for n, p, v in zip(ns, pos, found):
                if len(v) < len(runs[n]):
                    ax.annotate(f"{len(runs[n]) - len(v)} runs above $m$ = {cfg['m_max']}",
                                (p, 1.0), xycoords=("data", "axes fraction"),
                                textcoords="offset points", xytext=(0, -11), ha="center",
                                fontsize=8, color=muted)
            ax.set_xticks(pos); ax.set_xticklabels([f"1/{n}" for n in ns])
            ax.set_xlim(pos[0] - width, pos[-1] + width)
        ax.set_ylim(bottom=0)
        ax.set_title(f"({letter})  {title}", loc="left")
        ax.set_xlabel(xlabel)
        ax.set_ylabel(r"smallest $m$ reaching $(\varepsilon,\delta)$" + "\n"
                      f"(marker: mean of {cfg['reps']} runs, box: the runs)")
        ax.grid(True, color=grid, lw=0.6)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(muted)
        ax.tick_params(colors=muted, labelsize=9)
    fig.suptitle(rf"XX chain  |  $N_A = {cfg['sites']}$  |  $K = {cfg['K']}$  |  "
                 rf"$D = {cfg['chi_max'] ** 2}$  |  one estimate = mean of "
                 rf"$M = {cfg['M']}$ samples  |  {cfg['dist'].capitalize()}",
                 x=0.07, ha="left", fontsize=10.5, color=ink)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    path = os.path.join(plots, "eps_delta.png")
    fig.savefig(_lp(path), dpi=200, bbox_inches="tight", facecolor="white"); plt.close(fig)
    print(f"  saved {path}")
    with open(_lp(os.path.join(plots, "summary.json")), "w") as f:
        json.dump(summary, f, indent=2, default=str)


# %% [6] main ------------------------------------------------------------------------------
def main(cfg=None):
    cfg = dict(CONFIG if cfg is None else cfg)
    tag = (f"xx_chi{cfg['chi_max']}_N{cfg['sites']}_K{cfg['K']}_M{cfg['M']}"
           f"_est{cfg['estimates']}_reps{cfg['reps']}_{cfg['dist']}_seed{cfg['seed']}")
    folder = os.path.join(cfg["out_root"], tag)
    os.makedirs(_lp(folder), exist_ok=True)
    json.dump(cfg, open(_lp(os.path.join(folder, "config.json")), "w"), indent=2, default=str)
    t0 = time.time()
    run(cfg, folder)
    plot(cfg, folder)
    print(f"\ndone in {time.time() - t0:.0f}s  ->  {os.path.abspath(folder)}")


if __name__ == "__main__":
    main()
