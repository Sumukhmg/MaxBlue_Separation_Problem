from functools import partial

from CA import K, build_CA, print_cut_summary, run_from_command_line, set_gurobi_cuts, solve_exact, \
    solve_with_cuts
from cg_cuts import find_cg_cut
from clique_cuts import find_clique_cut

CUT_COUNT = dict(clique=0, cg=0)


def find_clique_or_cg_cut(F, Fp, edges, k, ys):
    """
    Input: F (site coordinates), Fp (feasible sites), edges (overlapping pairs), k, ys (LP solution y*)
    Output: list with one cut, or an empty list
    What it does: first looks for a violated clique cut; only if there is none, looks for a violated
        Chvatal-Gomory cut; counts which kind was added in CUT_COUNT
    """
    cuts = find_clique_cut(F, Fp, edges, k, ys)
    if cuts:
        CUT_COUNT["clique"] += 1
        return cuts
    cuts = find_cg_cut(Fp, edges, k, ys)
    CUT_COUNT["cg"] += len(cuts)
    return cuts


def solve_clique_then_cg(B, R, F, k):
    """
    Input: B, R, F, k
    Output: dict best of solve_with_cuts, with the number of clique and CG cuts over all radii in
        best["tot"], or None
    What it does: runs the cutting-plane loop at every radius with clique cuts first and CG cuts after them
    """
    CUT_COUNT.update(clique=0, cg=0)
    best = solve_with_cuts(partial(find_clique_or_cg_cut, F), B, R, F, k)
    if best is not None:
        best["tot"].update(clique_cuts=CUT_COUNT["clique"], cg_cuts=CUT_COUNT["cg"])
    return best


if __name__ == "__main__":
    set_gurobi_cuts(False)
    seed, B, R, F, best = run_from_command_line(solve_clique_then_cg, "CA_clique_CG")
    print_cut_summary("CA_clique_CG", best)
    print(f"[CA_clique_CG] clique cuts={best['tot']['clique_cuts']}  CG cuts={best['tot']['cg_cuts']}")
    ref = solve_exact(build_CA, B, R, F, K)
    print(f"exact CA: covered={ref['obj']} at L={ref['L']:.3f}  ->",
          "same" if (ref["obj"], ref["L"]) == (best["obj"], best["L"]) else "DIFFERENT")
