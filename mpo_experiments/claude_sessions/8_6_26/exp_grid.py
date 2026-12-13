# %% [markdown]
# EXP GRID -- ours (alg:trace) vs Kronecker on a 2D grid operator, error and cost vs H (or K)
# ==========================================================================================
r"""
THE OPERATOR.  The two site tensors A, B of Crone & Corboz, Phys. Rev. B 101, 115143
(2020), Sec. III A, Eqs. (6)-(7) and Fig. 3: Q[x,y,z] = 1 iff x + y + z is even,
delta[x,y,i] = 1 iff x = y = i, and (leg order: up, left, down, right, i)
    A = Q(up, left, .) - delta(., ., i) - Q(., down, right)
    B = Q(up, right, .) - delta(., ., i) - Q(., left, down),
placed A B A B / B A B A (A where row + column is even) on a grid of H rows of H/2
nodes.  Every bond leg that sticks out at the edge of the grid is SUMMED (it stays as
a leg of dimension 1).  No boundary tensors.  The contraction of this grid is a vector
psi with one leg i per node.

Every node is paired with its transposed copy and keeps BOTH i legs: node (r, c) of the
operator is T (x) T with legs (up, left, down, right, i, i'), bond D = 4 (2 from each
copy).  So the operator is rho = psi psi^T, PSD of rank one, and
    Tr(rho^K) = (psi^T psi)^K          (the exact value),
where psi^T psi is the same grid with every i leg joined to i', contracted row by row.
Every node is divided by one constant so that psi^T psi = 1 (fp32 range).

OURS = alg:trace on this network, contraction path = the nodes row by row, each row
left to right.  Every contraction of the path joins the running tensor W with one
node, both carry a dangling row leg and a dangling column leg, so every contraction
gets one row sketch tensor and one column sketch tensor: S_1 (d, d, m) at the first
contraction (nodes 1 and 2), S_n (m, d, m) afterwards.  The four tensors of a
contraction {W, node, S_row, S_col} are contracted in the order returned by
opt_einsum's optimal search (oe.contract_path, optimize="optimal"), node by node.

KRONECKER = one +-1 vector per node and per side, folded onto the nodes first, then the
same row-by-row sweep.  One of its samples is much cheaper than one of ours, so it
averages  M * m^3 / 3  samples against the M of ours (leading cost ratio per node:
2 d m^3 / D^2 = m^3 / 4), which makes its total cost a little above ours.

Each point: `reps` independent runs; a run averages its samples into ONE estimate.
Figure: two panels with a shared x-axis, the relative error (marker = mean of the runs,
box = the runs) and the total contraction cost of one run (exact _ec tally x samples).

FOLDER  results/exp_grid/<tag>/
  vs_<param>/<param>=<x>/<algo>/m=<m>/rep=<i>.pkl     one pickle per run (skipped if done)
  plots/exp_grid_vs_<param>.png, plots/summary.json, config.json
"""

# %% [1] imports -------------------------------------------------------------------------
import os
import json
import math
import time

import numpy as np
import torch
import opt_einsum as oe
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sketches import _ec, estimate_cost
from exp_xx import (single_estimates, seed_for, load_pkl, save_pkl, load_units, subdirs,
                    _lp, peak_rss_mb)

DTYPE = torch.float32          # the algorithms; the exact value is computed in float64

# %% [2] CONFIG --------------------------------------------------------------------------
CONFIG = {
    "dist": "gaussian",
    "seed": 0,
    "device": "cpu",

    "base": {"H": 6, "K": 4},         # the fixed parameter of each sweep
    "race_params": ["H", "K"],
    "H_list": [4, 6, 8],              # grid of H rows of H/2 nodes
    "K_list": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    "algos": ["ours", "kron"],
    "m_factor": 2,              # m = m_factor * nodes at every point
    "M": 500,                   # samples of ours averaged into ONE estimate = one run;
                                # kron averages ceil(M * m^3 / 3)
    "reps": 10,                 # independent runs per point
    "chunk_budget": 100_000_000,   # numbers held per batch tensor: samples per batch =
                                   # budget // (size of one sample's running tensor)

    "out_root": os.path.join("results", "exp_grid"),
}


# %% [3] the operator ----------------------------------------------------------------------
class GridOp:
    """The rank-one operator rho = psi psi^T on a grid of rows x cols nodes (the
    experiment uses H rows of H/2 nodes).
    nodes[r * cols + c] = T (x) T with legs (up, left, down, right, i, i'), bonds 4
    (1 at the edge of the grid, where the leg is summed), T = A if r + c is even else B.
    Divided by one constant per node so that Tr(rho) = psi^T psi = 1."""

    def __init__(self, rows, cols, device="cpu"):
        self.rows, self.cols = rows, cols
        self.n_nodes, self.d = self.rows * self.cols, 2
        Q = torch.zeros(2, 2, 2, dtype=torch.float64)          # Eq. (6): parity
        for x in range(2):
            for y in range(2):
                Q[x, y, (x + y) % 2] = 1
        delta = torch.zeros(2, 2, 2, dtype=torch.float64)      # Eq. (7): copy
        delta[0, 0, 0] = delta[1, 1, 1] = 1
        A = torch.einsum("ula,abi,bdr->uldri", Q, delta, Q)    # Q(up,left) Q(down,right)
        B = torch.einsum("ura,abi,bld->uldri", Q, delta, Q)    # Q(up,right) Q(left,down)
        nodes = []
        for r in range(self.rows):
            for c in range(self.cols):
                T = A if (r + c) % 2 == 0 else B
                if r == 0:
                    T = T.sum(0, keepdim=True)                 # dangling edge legs: summed
                if c == 0:
                    T = T.sum(1, keepdim=True)
                if r == self.rows - 1:
                    T = T.sum(2, keepdim=True)
                if c == self.cols - 1:
                    T = T.sum(3, keepdim=True)
                pair = torch.einsum("abcdi,efghj->aebfcgdhij", T, T)
                nodes.append(pair.reshape(T.shape[0] ** 2, T.shape[1] ** 2,
                                          T.shape[2] ** 2, T.shape[3] ** 2, 2, 2))
        scale = self._joined(nodes) ** (-1.0 / self.n_nodes)   # psi^T psi -> 1
        nodes = [nd * scale for nd in nodes]
        self.trace = float(self._joined(nodes))                # Tr(rho), exact (float64)
        self.nodes = [nd.to(DTYPE).to(device) for nd in nodes]
        self.device = device

    def _joined(self, nodes):
        """psi^T psi: every i leg joined to i', the grid contracted row by row
        (float64, uncounted: this is the exact value, not an algorithm)."""
        F = "ABCDEFGH"[:self.cols]
        W = torch.einsum("ULDRii->DR", nodes[0])               # legs (col 0, right)
        for idx in range(1, self.n_nodes):
            r, c = divmod(idx, self.cols)
            have = F if r > 0 else F[:c]                       # frontier legs already in W
            new = have.replace(F[c], "z") if r > 0 else have + "z"
            W = torch.einsum(have + ("x" if c > 0 else "") + ","
                             + (F[c] if r > 0 else "q") + ("x" if c > 0 else "t") + "zyii->"
                             + new + ("y" if c < self.cols - 1 else ""), W, nodes[idx])
        return W.reshape(())

    def true_pk(self, k):
        return self.trace ** k                                 # Tr(rho^k) of a rank-one rho


def _rand(shape, dist, device):
    """Mean-0, var-1 entries in DTYPE."""
    if dist == "rademacher":
        return torch.randint(0, 2, shape, device=device, dtype=DTYPE).mul_(2).sub_(1)
    if dist == "gaussian":
        return torch.randn(shape, dtype=DTYPE, device=device)
    raise ValueError(dist)


# %% [4] the two sketches --------------------------------------------------------------------
class GridOurs:
    """alg:trace on the grid: per sample N-1 order-3 cores -- S_1 (d, d, m) merges the i
    legs of nodes 1 and 2, S_n (m, d, m) merges the running sketch leg with node n+1's
    leg.  Core std 1/sqrt(m).  At build, opt_einsum's optimal search fixes the pairwise
    order of the four tensors {W, node, S_row, S_col} of every contraction."""
    name = "ours"

    def __init__(self, op, m, dist="rademacher"):
        self.op, self.m, self.dist = op, m, dist
        w, d = op.cols, op.d
        F = "ABCDEFGH"[:w]
        # index strings of every contraction: W = (n, row sketch, col sketch, frontier
        # legs by column, [bond to the right]); node = (up, left, down, right, i, i')
        self.steps = [(["nqt" + F[0] + "xij", "rxzykl", "nikp", "njls"],
                       "nps" + F[0] + "z" + ("y" if w > 2 else ""))]
        for idx in range(2, op.n_nodes):
            r, c = divmod(idx, w)
            have = F if r > 0 else F[:c]
            new = have.replace(F[c], "z") if r > 0 else have + "z"
            self.steps.append((["nuv" + have + ("x" if c > 0 else ""),
                                (F[c] if r > 0 else "q") + ("x" if c > 0 else "t") + "zyij",
                                "nuip", "nvjs"],
                               "nps" + new + ("y" if c < w - 1 else "")))
        # the optimal pairwise order of every contraction, from the shapes alone (batch 1)
        self.paths = []
        W_shape = None
        for step, (strings, out) in enumerate(self.steps):
            if step == 0:
                shapes = [(1,) + tuple(op.nodes[0].shape), tuple(op.nodes[1].shape),
                          (1, d, d, m), (1, d, d, m)]
            else:
                shapes = [W_shape, tuple(op.nodes[step + 1].shape), (1, m, d, m), (1, m, d, m)]
            self.paths.append(oe.contract_path(",".join(strings) + "->" + out, *shapes,
                                               shapes=True, optimize="optimal")[0])
            size = {ch: n for s, sh in zip(strings, shapes) for ch, n in zip(s, sh)}
            W_shape = tuple(size[ch] for ch in out)

    def draw(self, B):
        d, m, sc = self.op.d, self.m, 1.0 / math.sqrt(self.m)
        dev = self.op.device
        cores = [_rand((B, d, d, m), self.dist, dev) * sc]                 # S_1
        cores += [_rand((B, m, d, m), self.dist, dev) * sc
                  for _ in range(self.op.n_nodes - 2)]                     # S_n
        return cores

    def M(self, fac_row, fac_col, op):
        """One block S_row rho S_col^T: the nodes row by row; at every contraction the
        four tensors are contracted pairwise in the opt_einsum-optimal order.  Node 1 is
        broadcast over the batch by hand so every sample contracts the full network."""
        B = fac_row[0].shape[0]
        W = None
        for step, (strings, out) in enumerate(self.steps):
            if step == 0:
                tensors = [op.nodes[0].unsqueeze(0).expand(B, *op.nodes[0].shape),
                           op.nodes[1], fac_row[0], fac_col[0]]
            else:
                tensors = [W, op.nodes[step + 1], fac_row[step], fac_col[step]]
            strings = list(strings)
            for i, j in self.paths[step]:
                i, j = min(i, j), max(i, j)
                sb, tb = strings.pop(j), tensors.pop(j)
                sa, ta = strings.pop(i), tensors.pop(i)
                keep = set(out).union(*strings)
                res = out if not strings else "".join(
                    ch for ch in dict.fromkeys(sa + sb) if ch in keep)
                tensors.append(_ec(sa + "," + sb + "->" + res, ta, tb))
                strings.append(res)
            W = tensors[0]
        return W.reshape(B, self.m, self.m).double()       # frontier legs are all 1 now

    def chunk(self, K):
        raise NotImplementedError                          # set per unit in Handle.make


class GridKron:
    """Kronecker probe: one +-1 vector per node and per side.  rows = 1.  All vectors
    are folded onto their nodes first, then the pure row-by-row sweep."""
    name = "kron"

    def __init__(self, op, m, dist="rademacher"):
        self.op, self.m, self.dist = op, m, dist

    def draw(self, B):
        return _rand((B, self.op.n_nodes, self.op.d), self.dist, self.op.device)

    def M(self, fac_row, fac_col, op):
        w, B = op.cols, fac_row.shape[0]
        F = "ABCDEFGH"[:w]
        ts = []
        for idx in range(op.n_nodes):                      # sketch ALL nodes first
            t = _ec("ni,ULDRij->nULDRj", fac_row[:, idx], op.nodes[idx])
            ts.append(_ec("nj,nULDRj->nULDR", fac_col[:, idx], t))
        W = ts[0][:, 0, 0]                                 # legs (n, col 0, right)
        for idx in range(1, op.n_nodes):                   # then the row-by-row sweep
            r, c = divmod(idx, w)
            have = F if r > 0 else F[:c]
            new = have.replace(F[c], "z") if r > 0 else have + "z"
            W = _ec("n" + have + ("x" if c > 0 else "") + ",n"
                    + (F[c] if r > 0 else "q") + ("x" if c > 0 else "t") + "zy->n"
                    + new + ("y" if c < w - 1 else ""), W, ts[idx])
        return W.reshape(B, 1, 1).double()

    def chunk(self, K):
        raise NotImplementedError                          # set per unit in Handle.make


# %% [5] the operator handle + sketch factory -------------------------------------------------
class Handle:
    """The grid operator at one H (built once, cached)."""

    def __init__(self, cfg, H):
        self.cfg, self.H = cfg, H
        self.op = GridOp(H, H // 2, device=cfg["device"])
        print(f"  [grid H={H}] {self.op.rows} x {self.op.cols} = {self.op.n_nodes} nodes  "
              f"Tr(rho)={self.op.trace:.12f}")

    def make(self, name, m):
        op = self.op
        if name == "ours":      # one sample's running tensor: m^2 * 4^(cols+1) * d numbers
            sk = GridOurs(op, m, self.cfg["dist"])
            c = max(1, self.cfg["chunk_budget"] // (m ** 2 * 4 ** (op.cols + 1) * op.d))
        else:                   # one sample's running tensor: 4^(cols+3) numbers
            sk = GridKron(op, m, self.cfg["dist"])
            c = max(1, self.cfg["chunk_budget"] // 4 ** (op.cols + 3))
        sk.chunk = lambda K, c=c: c
        return sk


def get_handle(cfg, H, _cache={}):
    if H not in _cache:
        _cache[H] = Handle(cfg, H)
    return _cache[H]


# %% [6] one unit = one run of (param, x, algo, m) --------------------------------------------
def run_unit(cfg, path, h, K, algo, m, context):
    rec = load_pkl(path)
    if rec is not None and rec["done"]:
        return rec
    t0 = time.time()
    seed_for(cfg, path)
    sk = h.make(algo, m)
    tv = h.op.true_pk(K)
    n = cfg["M"] if algo == "ours" else math.ceil(cfg["M"] * m ** 3 / 3)
    pool = single_estimates(sk, h.op, K, n)
    est = pool.mean().item()
    per_sample = estimate_cost(sk, h.op, K)                # the exact _ec tally of one sample
    rec = {**context, "K": K, "algo": algo, "m": m, "true": tv, "n_estimates": n,
           "est": est, "rel_err": abs(est - tv) / abs(tv),
           "cost_per_sample": per_sample, "cost": n * per_sample,
           "seconds": time.time() - t0, "peak_rss_mb": peak_rss_mb(), "done": True}
    if algo == "ours":
        rec["pool"] = pool.numpy()                         # kron's pool is too large to keep
    save_pkl(path, rec)
    return rec


def run(cfg, folder):
    base = cfg["base"]
    for param in cfg["race_params"]:
        for x in cfg[f"{param}_list"]:
            H = x if param == "H" else base["H"]
            K = x if param == "K" else base["K"]
            h = get_handle(cfg, H)
            m = cfg["m_factor"] * h.op.n_nodes
            for algo in cfg["algos"]:
                for rep in range(cfg["reps"]):
                    path = os.path.join(folder, f"vs_{param}", f"{param}={x}", algo,
                                        f"m={m}", f"rep={rep}.pkl")
                    rec = run_unit(cfg, path, h, K, algo, m,
                                   {"sweep": param, "x": x, "H": H, "rep": rep})
                    print(f"  [vs {param}={x}] {algo:5s} m={m:3d} rep={rep}  "
                          f"n={rec['n_estimates']}  rel_err={rec['rel_err']:.3f}  "
                          f"cost={rec['cost']:.2e}  ({rec['seconds']:.0f}s)")


# %% [7] plot: two panels, shared x -----------------------------------------------------------
def plot(cfg, folder):
    plots = os.path.join(folder, "plots")
    os.makedirs(_lp(plots), exist_ok=True)
    look = {"ours": ("tab:blue", "o"), "kron": ("tab:orange", "s")}
    summary = {}
    for sub in subdirs(folder):
        if not sub.startswith("vs_"):
            continue
        recs = load_units(os.path.join(folder, sub))
        if not recs:
            continue
        param = recs[0]["sweep"]
        fig, (ax_e, ax_c) = plt.subplots(2, 1, figsize=(16, 9), sharex=True)
        all_x = sorted({r["x"] for r in recs})
        step = min([b - a for a, b in zip(all_x, all_x[1:])] or [1])
        width = 0.8 * step / len(cfg["algos"])     # the algos' boxes sit side by side at each x
        for i, algo in enumerate(cfg["algos"]):
            runs = {}                              # x -> the runs of this algo at x
            for r in recs:
                if r["algo"] == algo:
                    runs.setdefault(r["x"], []).append(r)
            if not runs:
                continue
            xs = sorted(runs)
            errs = [[r["rel_err"] for r in runs[x]] for x in xs]
            means = [float(np.mean(e)) for e in errs]
            costs = [runs[x][0]["cost"] for x in xs]
            summary[f"vs_{param}/{algo}"] = [
                {"x": x, "m": runs[x][0]["m"], "n_estimates": runs[x][0]["n_estimates"],
                 "runs": len(e), "rel_err_mean": mu,
                 "rel_err_std": float(np.std(e, ddof=1)) if len(e) > 1 else 0.0,
                 "rel_errs": e, "cost": c}
                for x, e, mu, c in zip(xs, errs, means, costs)]
            col, mk = look[algo]
            pos = [x + (i - (len(cfg["algos"]) - 1) / 2) * width for x in xs]
            ax_e.boxplot(errs, positions=pos, widths=0.8 * width, patch_artist=True,
                         manage_ticks=False,
                         boxprops={"facecolor": col, "alpha": 0.25, "edgecolor": col},
                         medianprops={"color": col}, whiskerprops={"color": col},
                         capprops={"color": col},
                         flierprops={"marker": ".", "markersize": 4, "markeredgecolor": col})
            ax_e.plot(pos, means, marker=mk, ms=6, lw=1.5, color=col, label=algo)
            ax_c.plot(xs, costs, marker=mk, ms=7, lw=2, color=col, label=algo)
        ax_c.set_yscale("log")
        ax_e.set_ylim(bottom=0)
        ax_e.set_ylabel(f"relative error of one run's estimate\n"
                        f"marker: mean of {cfg['reps']} runs, box: the runs", fontsize=11)
        ax_c.set_ylabel("total contraction cost of one run", fontsize=11)
        ax_c.set_xlabel("H  (grid of H x H/2 nodes)" if param == "H" else "K", fontsize=12)
        ax_c.set_xticks(all_x)
        base = cfg["base"]
        fixed = f"K={base['K']}" if param == "H" else f"H={base['H']}"
        ax_e.set_title(f"grid  |  m = {cfg['m_factor']} x nodes  |  {fixed}  |  "
                       f"ours: M={cfg['M']} samples, kron: M m^3 / 3  |  {cfg['dist']}",
                       fontsize=11)
        for ax in (ax_e, ax_c):
            ax.grid(True, which="both", alpha=0.3)
        ax_e.legend(fontsize=10)
        fig.tight_layout()
        path = os.path.join(plots, f"exp_grid_vs_{param}.png")
        fig.savefig(_lp(path), dpi=130); plt.close(fig)
        print(f"  saved {path}")
    with open(_lp(os.path.join(plots, "summary.json")), "w") as f:
        json.dump(summary, f, indent=2, default=str)


# %% [8] main ------------------------------------------------------------------------------
def main(cfg=None):
    cfg = dict(CONFIG if cfg is None else cfg)
    tag = (f"grid_m{cfg['m_factor']}N_H{cfg['base']['H']}_K{cfg['base']['K']}_M{cfg['M']}"
           f"_reps{cfg['reps']}_{cfg['dist']}_seed{cfg['seed']}")
    folder = os.path.join(cfg["out_root"], tag)
    os.makedirs(_lp(folder), exist_ok=True)
    json.dump(cfg, open(_lp(os.path.join(folder, "config.json")), "w"), indent=2, default=str)
    t0 = time.time()
    run(cfg, folder)
    plot(cfg, folder)
    print(f"\ndone in {time.time() - t0:.0f}s  ->  {os.path.abspath(folder)}")


if __name__ == "__main__":
    main()
