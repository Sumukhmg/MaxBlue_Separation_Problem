import math
from collections import deque
from functools import partial

from CA import K, build_CA, orientation, print_cut_summary, run_from_command_line, solve_exact, solve_with_cuts


def min_st_cut(left, right, edges, ys, M):
    """
    Input: left, right (the two sides of a bipartite graph), edges ((i, i') with i in left, i' in right),
        ys (LP solution y*, the vertex weights), M (capacity of the middle arcs)
    Output: lam (capacity of a minimum s-t cut), reach (nodes still reachable from s, s included)
    What it does: builds the flow network s -> i (capacity y*_i, i in left), i -> i' (capacity M, every
        edge), i' -> t (capacity y*_i', i' in right) and computes a maximum flow with the Edmonds-Karp
        algorithm (shortest augmenting paths); the minimum cut is read from the residual graph
    """
    cap = {"s": {}, "t": {}}
    for i in left:
        cap["s"][("+", i)] = ys[i]
        cap[("+", i)] = {}
    for i in right:
        cap[("-", i)] = {"t": ys[i]}
    for i, j in edges:
        cap[("+", i)][("-", j)] = M
    for a in list(cap):
        for b in list(cap[a]):
            cap.setdefault(b, {}).setdefault(a, 0.0)
    lam = 0.0
    while True:
        parent, queue = {"s": None}, deque(["s"])
        while queue and "t" not in parent:
            a = queue.popleft()
            for b, c in cap[a].items():
                if c > 1e-12 and b not in parent:
                    parent[b] = a
                    queue.append(b)
        if "t" not in parent:
            return lam, set(parent)
        path, b = [], "t"
        while parent[b] is not None:
            path.append((parent[b], b))
            b = parent[b]
        flow = min(cap[a][b] for a, b in path)
        for a, b in path:
            cap[a][b] -= flow
            cap[b][a] += flow
        lam += flow


def find_clique_cut(F, Fp, edges, k, ys):
    """
    Input: F (site coordinates), Fp (feasible sites), edges (overlapping pairs), k, ys (LP solution y*)
    Output: list with one cut ({i: 1 for i in C}, 1), or an empty list
    What it does: for every overlapping pair a, b of sites with y* > 0 takes the lens of sites within distance
        d(a, b) of both a and b, splits it by the line through a and b into two sides (sites on the line go to
        the first side), builds the bipartite graph of non-overlapping pairs across the line, finds a
        minimum-weight vertex cover U of it with a minimum s-t cut (M = k + 1), and returns the clique
        C = lens minus U as soon as its y*-weight is above 1
    """
    positive = [i for i in Fp if ys[i] > 1e-6]
    overlap = set(edges) | {(j, i) for i, j in edges}
    M = k + 1
    for x, a in enumerate(positive):
        for b in positive[x + 1:]:
            if (a, b) not in overlap:
                continue
            rho = math.dist(F[a], F[b])
            lens = [i for i in positive
                    if math.dist(F[i], F[a]) <= rho + 1e-9 and math.dist(F[i], F[b]) <= rho + 1e-9]
            side1 = [i for i in lens if orientation(F[a], F[b], F[i]) >= 0]
            side2 = [i for i in lens if orientation(F[a], F[b], F[i]) < 0]
            across = [(i, j) for i in side1 for j in side2 if (i, j) not in overlap]
            lam, reach = min_st_cut(side1, side2, across, ys, M)
            if sum(ys[i] for i in lens) - lam > 1 + 1e-6:
                cover = {i for i in side1 if ("+", i) not in reach} | {j for j in side2 if ("-", j) in reach}
                return [({i: 1 for i in lens if i not in cover}, 1)]
    return []


if __name__ == "__main__":
    seed, B, R, F, best = run_from_command_line(
        lambda B, R, F, k: solve_with_cuts(partial(find_clique_cut, F), B, R, F, k), "CA_clique")
    print_cut_summary("CA_clique", best)
    ref = solve_exact(build_CA, B, R, F, K)
    print(f"exact CA: covered={ref['obj']} at L={ref['L']:.3f}  ->",
          "same" if (ref["obj"], ref["L"]) == (best["obj"], best["L"]) else "DIFFERENT")
