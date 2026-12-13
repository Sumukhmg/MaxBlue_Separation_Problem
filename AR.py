import math

import gurobipy as gp
from gurobipy import GRB

from CA import ENV, K, build_CA, print_result, run_from_command_line, solve_exact

EPS = 1e-9


def arrangement_vertices(F, Fp, L):
    """
    Input: F (sites), Fp (feasible sites), L (radius)
    Output: list of points where two radius-L circles around feasible sites cross
    What it does: for every pair of sites at distance at most 2L computes the one or two crossing points of
        their circles
    """
    V = []
    for a, i in enumerate(Fp):
        for i2 in Fp[a + 1:]:
            (x1, y1), (x2, y2) = F[i], F[i2]
            d = math.dist(F[i], F[i2])
            if d == 0 or d > 2 * L:
                continue
            h = math.sqrt(max(L * L - d * d / 4, 0.0))
            mx, my = (x1 + x2) / 2, (y1 + y2) / 2
            ux, uy = (y1 - y2) / d, (x2 - x1) / d
            V.append((mx + h * ux, my + h * uy))
            if h > 0:
                V.append((mx - h * ux, my - h * uy))
    return V


def build_AR(F, Fp, g, L, k):
    """
    Input: F, Fp, g, L, k
    Output: Gurobi model and its variables y
    What it does: builds the AR model: maximize sum g(i) y_i subject to, for every crossing point, the sum of
        y_i over the disks containing it is <= 1, and sum y_i <= k, with y_i binary
    """
    mdl = gp.Model("AR", env=ENV)
    y = mdl.addVars(Fp, vtype=GRB.BINARY, name="y")
    mdl.setObjective(gp.quicksum(g[i] * y[i] for i in Fp), GRB.MAXIMIZE)
    for v, p in enumerate(arrangement_vertices(F, Fp, L)):
        mdl.addConstr(gp.quicksum(y[i] for i in Fp if math.dist(p, F[i]) <= L + EPS) <= 1, f"vertex[{v}]")
    mdl.addConstr(y.sum() <= k, "at_most_k")
    return mdl, y


if __name__ == "__main__":
    seed, B, R, F, best = run_from_command_line(lambda B, R, F, k: solve_exact(build_AR, B, R, F, k), "AR")
    ca = solve_exact(build_CA, B, R, F, K)
    print_result("CA", ca, K)
    assert (ca["obj"], round(ca["L"], 9)) == (best["obj"], round(best["L"], 9)), "CA and AR disagree"
    print("OK: CA and AR give the same optimum")
