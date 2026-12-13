import gurobipy as gp
from gurobipy import GRB

from CA import ENV, K, build_CA, print_cut_summary, run_from_command_line, set_gurobi_cuts, solve_exact, \
    solve_with_cuts

EPS = 1e-4


def find_cg_cut(Fp, edges, k, ys):
    """
    Input: Fp (feasible sites), edges (overlapping pairs), k, ys (LP solution y*)
    Output: list with one cut (coefficients, right-hand side, details), or an empty list
    What it does: finds multipliers 0 <= u_ii' < 1 for the overlap constraints and 0 <= u' < 1 for the
        "at most k" constraint with a small MIP that maximizes the violation of the Chvatal-Gomory cut
        sum_i y_i (sum_{i' overlapping i} u_ii' + u') <= floor(sum u_ii' + k u') with integral coefficients;
        returns the cut if y* violates it
    """
    s = gp.Model("cg_search", env=ENV)
    u = s.addVars(len(edges), ub=1 - EPS, name="u")
    u_card = s.addVar(ub=1 - EPS, name="u_card")
    alpha = s.addVars(Fp, vtype=GRB.INTEGER, name="alpha")
    beta = s.addVar(vtype=GRB.INTEGER, lb=-GRB.INFINITY, name="beta")
    touching = {i: [] for i in Fp}
    for e, (i, i2) in enumerate(edges):
        touching[i].append(e)
        touching[i2].append(e)
    for i in Fp:
        s.addConstr(alpha[i] == gp.quicksum(u[e] for e in touching[i]) + u_card)
    s.addConstr(beta >= u.sum() + k * u_card - 1 + EPS)
    s.setObjective(gp.quicksum(ys[i] * alpha[i] for i in Fp) - beta, GRB.MAXIMIZE)
    s.optimize()
    coef = {i: round(alpha[i].X) for i in Fp if round(alpha[i].X)}
    rhs = round(beta.X)
    violation = sum(c * ys[i] for i, c in coef.items()) - rhs
    if violation < 1e-4:
        return []
    info = dict(u={edges[e]: u[e].X for e in range(len(edges))}, u_card=u_card.X,
                rhs_before_floor=sum(v.X for v in u.values()) + k * u_card.X, violation=violation)
    return [(coef, rhs, info)]


if __name__ == "__main__":
    set_gurobi_cuts(False)
    seed, B, R, F, best = run_from_command_line(lambda B, R, F, k: solve_with_cuts(find_cg_cut, B, R, F, k),
                                                "CA_CG")
    print_cut_summary("CA_CG", best)
    ref = solve_exact(build_CA, B, R, F, K)
    print(f"exact CA: covered={ref['obj']} at L={ref['L']:.3f}  ->",
          "same" if (ref["obj"], ref["L"]) == (best["obj"], best["L"]) else "DIFFERENT")
