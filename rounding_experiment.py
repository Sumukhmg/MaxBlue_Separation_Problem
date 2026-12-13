import math
import random
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from AR import build_AR
from CA import K, build_CA, feasible_sites, generate_instance, nearest_red_distance, solve_exact
from lp_rounding import TAU, round_lp_solution, solve_AR_lp


def run_rounding_experiment(B, R, F, k, trials=5000, seed=0, L=None):
    """
    Input: B, R, F, k, trials (how many times Phase I + II is run), seed (for the sampling),
        L (radius; None = the best radius of the exact CA model)
    Output: dict with L, OPT_LP, OPT_ILP, alpha (= tau^2 / (tau - 25) = 100), the weight of S in every trial,
        mean / min / max weight, share of empty S, OPT_LP / mean, OPT_ILP / mean, the running mean, and one
        row per site with y*_i > 0 (y*_i / alpha against the observed frequency of i in S); None if no site
        is feasible
    What it does: at one fixed radius solves the AR LP and the AR ILP once, then runs the rounding (Phase I +
        II) many times and checks whether mean weight of S >= OPT_LP / alpha and Pr(i in S) >= y*_i / alpha
    """
    if L is None:
        best = solve_exact(build_CA, B, R, F, k)
        if best is None:
            return None
        L = best["L"]
    Fp, g = feasible_sites(B, nearest_red_distance(R, F), F, L)
    ystar, opt_lp, _ = solve_AR_lp(F, Fp, g, L, k)
    mdl, _ = build_AR(F, Fp, g, L, k)
    mdl.optimize()
    opt_ilp = mdl.ObjVal
    alpha = TAU * TAU / (TAU - 25)

    rng = random.Random(seed)
    weights, hits, running, total = [], {i: 0 for i in Fp}, [], 0
    for t in range(1, trials + 1):
        S, _ = round_lp_solution(F, Fp, L, k, ystar, rng)
        w = sum(g[i] for i in S)
        weights.append(w)
        for i in S:
            hits[i] += 1
        total += w
        running.append(total / t)
    mean = total / trials
    sites = [dict(site=i, g=g[i], y_star=round(ystar[i], 4), bound=round(ystar[i] / alpha, 5),
                  observed=round(hits[i] / trials, 5), holds=hits[i] / trials >= ystar[i] / alpha)
             for i in Fp if ystar[i] > 0]
    return dict(L=L, opt_lp=opt_lp, opt_ilp=opt_ilp, alpha=alpha, trials=trials, weights=weights,
                mean=mean, min=min(weights), max=max(weights), empty=weights.count(0) / trials,
                ratio_lp=opt_lp / mean if mean else math.inf, ratio_ilp=opt_ilp / mean if mean else math.inf,
                running=running, sites=sites)


def plot_running_mean(res, fname):
    """
    Input: res (result of run_rounding_experiment), fname (file name or BytesIO)
    Output: nothing (writes the picture)
    What it does: draws the running mean weight of S over the trials against OPT_LP / alpha and
        OPT_ILP / alpha
    """
    fig, ax = plt.subplots(figsize=(7, 4))
    x = range(1, res["trials"] + 1)
    ax.plot(x, res["running"], color="tab:blue", label="mean weight of S (so far)")
    ax.axhline(res["opt_lp"] / res["alpha"], color="tab:red", ls="--",
               label=f"OPT_LP / {res['alpha']:.0f} = {res['opt_lp'] / res['alpha']:.3f}")
    ax.axhline(res["opt_ilp"] / res["alpha"], color="tab:green", ls=":",
               label=f"OPT_ILP / {res['alpha']:.0f} = {res['opt_ilp'] / res['alpha']:.3f}")
    ax.set_xscale("log")
    ax.set_xlabel("number of trials")
    ax.set_ylabel("blue points covered")
    ax.set_title(f"L = {res['L']:.3f}: OPT_ILP / mean = {res['ratio_ilp']:.1f}  (alpha = {res['alpha']:.0f})")
    ax.legend(fontsize=8)
    fig.savefig(fname, dpi=120, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else random.randrange(10**6)
    trials = int(sys.argv[2]) if len(sys.argv) > 2 else 5000
    B, R, F = generate_instance(seed)
    res = run_rounding_experiment(B, R, F, K, trials, seed)
    print(f"seed={seed}  |B|={len(B)}  |R|={len(R)}  |F|={len(F)}  k={K}  L={res['L']:.3f}  trials={trials}")
    print(f"OPT_LP={res['opt_lp']:.3f}  OPT_ILP={res['opt_ilp']:.0f}  alpha={res['alpha']:.0f}")
    print(f"weight of S: mean={res['mean']:.4f}  min={res['min']}  max={res['max']}  empty S={res['empty']:.1%}")
    print(f"mean >= OPT_LP/alpha = {res['opt_lp'] / res['alpha']:.4f}  ->",
          "holds" if res["mean"] >= res["opt_lp"] / res["alpha"] else "does NOT hold")
    print(f"observed factor: OPT_LP/mean = {res['ratio_lp']:.2f}   OPT_ILP/mean = {res['ratio_ilp']:.2f}   "
          f"(alpha = {res['alpha']:.0f})")
    for row in res["sites"]:
        print(row)
    plot_running_mean(res, f"rounding_seed{seed}.png")
    print("plot ->", f"rounding_seed{seed}.png")
