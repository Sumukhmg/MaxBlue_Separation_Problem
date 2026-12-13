import math
import random

from AR import build_AR
from CA import candidate_radii, feasible_sites, nearest_red_distance, overlapping_pairs, run_from_command_line

TAU = 50


def solve_AR_lp(F, Fp, g, L, k):
    """
    Input: F, Fp, g, L, k
    Output: ystar (dict: site -> y*_i), LP value, number of constraints
    What it does: solves the LP relaxation of the AR model (0 <= y_i <= 1)
    """
    mdl, y = build_AR(F, Fp, g, L, k)
    mdl.update()
    lp = mdl.relax()
    lp.optimize()
    ystar = {i: lp.getVarByName(y[i].VarName).X for i in Fp}
    return ystar, lp.ObjVal, mdl.NumConstrs


def round_lp_solution(F, Fp, L, k, ystar, rng, tau=TAU):
    """
    Input: F, Fp, L, k, ystar (LP solution), rng (random generator), tau (sampling divisor, 50)
    Output: S (chosen sites), steps (one row per site for display)
    What it does: Phase I orders the sites with y*_i > 0 by repeatedly taking the one whose overlapping
        neighbours still left have the smallest total y* (eta) and removing it. Phase II goes through that
        order backwards, samples each site with probability y*_i / tau and adds it to S if it overlaps no site
        in S, until |S| = k
    """
    H = {i for i in Fp if ystar[i] > 0}
    t = len(H)
    S = []
    neighbours = {i: set() for i in H}
    for i, i2 in overlapping_pairs(F, sorted(H), L):
        neighbours[i].add(i2)
        neighbours[i2].add(i)
    eta = lambda h: sum(ystar[h2] for h2 in neighbours[h] & H)

    order, steps = [], []
    for j in range(1, t + 1):
        i = min(sorted(H), key=eta)
        steps.append(dict(j=j, site=i, y_star=ystar[i], eta=eta(i), sampled=None, added=None))
        order.append(i)
        H = H - {i}

    for j in range(t, 0, -1):
        if len(S) == k:
            break
        i = order[j - 1]
        sampled = rng.random() < ystar[i] / tau
        added = sampled and all(math.dist(F[i], F[i2]) >= 2 * L for i2 in S)
        if added:
            S.append(i)
        steps[j - 1].update(sampled=sampled, added=added)
    return S, steps


def solve_by_rounding(B, R, F, k, seed=0):
    """
    Input: B, R, F, k, seed (for the random sampling)
    Output: dict best (L, obj, sites, nF, ncons, lp, steps), or None
    What it does: solves the AR LP and runs Phase I + II at every candidate radius, and keeps the S of largest
        weight (the smaller radius on ties)
    """
    rng = random.Random(seed)
    nearest = nearest_red_distance(R, F)
    best = None
    for L in candidate_radii(B, F):
        Fp, g = feasible_sites(B, nearest, F, L)
        if not Fp:
            continue
        ystar, lp, ncons = solve_AR_lp(F, Fp, g, L, k)
        S, steps = round_lp_solution(F, Fp, L, k, ystar, rng)
        value = sum(g[i] for i in S)
        if best is None or value > best["obj"]:
            best = dict(L=L, obj=value, sites=S, nF=len(Fp), ncons=ncons, lp=lp, steps=steps)
    return best


if __name__ == "__main__":
    seed, B, R, F, best = run_from_command_line(lambda B, R, F, k: solve_by_rounding(B, R, F, k), "LP_rounding")
    print(f"[LP_rounding] AR LP at L* = {best['lp']:.3f}, rounded S = {best['sites']}, weight = {best['obj']}")
