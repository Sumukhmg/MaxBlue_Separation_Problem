import math
import random
import sys

import gurobipy as gp
from gurobipy import GRB
from scipy.spatial import Voronoi, voronoi_plot_2d

N_BLUE, N_RED, N_SITES, K = 300, 100, 200, 3
BOX = 1000.0

ENV = gp.Env(empty=True)
ENV.setParam("OutputFlag", 0)
ENV.start()


def set_gurobi_cuts(on):
    """
    Input: on (True or False)
    Output: nothing
    What it does: turns Gurobi's own Gomory, zero-half and mod-k cuts on or off for every model built
        afterwards
    """
    value = -1 if on else 0
    for param in ("GomoryPasses", "ZeroHalfCuts", "ModKCuts"):
        ENV.setParam(param, value)


def generate_instance(seed, n_blue=N_BLUE, n_red=N_RED, n_sites=N_SITES):
    """
    Input: seed, n_blue, n_red, n_sites (how many points of each kind)
    Output: B, R, F (lists of (x, y) points: blue points, red points, candidate sites)
    What it does: draws all points uniformly at random in the square [0, BOX] x [0, BOX] from one random
        stream started with the seed (blue first, then red, then sites)
    """
    rnd = random.Random(seed)
    point = lambda: (rnd.uniform(0, BOX), rnd.uniform(0, BOX))
    return ([point() for _ in range(n_blue)], [point() for _ in range(n_red)],
            [point() for _ in range(n_sites)])


def orientation(a, b, c):
    """
    Input: three points a, b, c
    Output: a number: > 0 if c is left of the line a -> b, < 0 if right of it, 0 if on it
    What it does: the standard orientation test (sign of the cross product)
    """
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


class _SearchNode:
    def __init__(self, kind, key, left=None, right=None):
        """
        Input: kind ('x', 'y' or 'leaf'), key (point, segment or trapezoid), left and right (child nodes)
        Output: nothing
        What it does: creates one node of the search structure of the trapezoidal map
        """
        self.kind, self.key, self.left, self.right = kind, key, left, right


class _Trapezoid:
    def __init__(self, top, bottom, left_point, right_point):
        """
        Input: top and bottom (bounding segments, None = bounding box), left_point and right_point
        Output: nothing
        What it does: creates one trapezoid of the trapezoidal map together with its leaf node
        """
        self.top, self.bottom, self.left_point, self.right_point = top, bottom, left_point, right_point
        self.node = _SearchNode("leaf", self)


def _locate_trapezoid(root, point, other_end=None):
    """
    Input: root (search structure), point (query point), other_end (other end of a segment being inserted,
        optional)
    Output: the trapezoid that contains the point
    What it does: walks down the search structure from the root to the leaf that contains the point
    """
    node = root
    while node.kind != "leaf":
        if node.kind == "x":
            node = node.left if point[0] < node.key[0] else node.right
        else:
            p, q, _ = node.key
            side = orientation(p, q, other_end) if point == p and other_end is not None else orientation(p, q, point)
            node = node.left if side > 0 else node.right
    return node.key


def _insert_segment(root, seg):
    """
    Input: root (search structure), seg (left end, right end, (a, b))
    Output: nothing
    What it does: adds one Voronoi edge to the trapezoidal map: finds the trapezoids it crosses, splits them
        above and below the segment and updates the search structure
    """
    p, q, _ = seg
    crossed = [_locate_trapezoid(root, p, q)]
    while q[0] > crossed[-1].right_point[0]:
        r = crossed[-1].right_point
        crossed.append(_locate_trapezoid(root, (r[0], p[1] + (q[1] - p[1]) * (r[0] - p[0]) / (q[0] - p[0]))))
    uppers, lowers, upper, lower = [], [], None, None
    for j, d in enumerate(crossed):
        wall_above = j > 0 and orientation(p, q, crossed[j - 1].right_point) > 0
        if upper is None or wall_above:
            if upper:
                upper.right_point = crossed[j - 1].right_point
            upper = _Trapezoid(d.top, seg, p if j == 0 else d.left_point, q)
        if lower is None or (j > 0 and not wall_above):
            if lower:
                lower.right_point = crossed[j - 1].right_point
            lower = _Trapezoid(seg, d.bottom, p if j == 0 else d.left_point, q)
        uppers.append(upper)
        lowers.append(lower)
    first, last = crossed[0], crossed[-1]
    before = _Trapezoid(first.top, first.bottom, first.left_point, p) if p != first.left_point else None
    after = _Trapezoid(last.top, last.bottom, q, last.right_point) if q != last.right_point else None
    for j, d in enumerate(crossed):
        node = _SearchNode("y", seg, uppers[j].node, lowers[j].node)
        if j == len(crossed) - 1 and after:
            node = _SearchNode("x", q, node, after.node)
        if j == 0 and before:
            node = _SearchNode("x", p, before.node, node)
        d.node.kind, d.node.key, d.node.left, d.node.right = node.kind, node.key, node.left, node.right


def _voronoi_edges(R, vor, far):
    """
    Input: R (red points), vor (scipy Voronoi diagram of R), far (length used to cut unbounded edges)
    Output: list of segments (left end, right end, (a, b))
    What it does: turns every edge of the Voronoi diagram of R into a segment labelled with the two red points
        a, b it separates; unbounded edges are cut at distance far
    """
    cx, cy = sum(x for x, _ in R) / len(R), sum(y for _, y in R) / len(R)
    segs = []
    for (a, b), vs in zip(vor.ridge_points, vor.ridge_vertices):
        (ax, ay), (bx, by) = R[a], R[b]
        mx, my = (ax + bx) / 2, (ay + by) / 2
        dx, dy = ay - by, bx - ax
        h = math.hypot(dx, dy)
        dx, dy = dx / h, dy / h
        if (mx - cx) * dx + (my - cy) * dy < 0:
            dx, dy = -dx, -dy
        ends = [tuple(map(float, vor.vertices[v])) for v in vs if v >= 0]
        if len(ends) == 2:
            e1, e2 = ends
        elif len(ends) == 1:
            e1, e2 = ends[0], (ends[0][0] + far * dx, ends[0][1] + far * dy)
        else:
            e1, e2 = (mx - far * dx, my - far * dy), (mx + far * dx, my + far * dy)
        segs.append((min(e1, e2), max(e1, e2), (int(a), int(b))))
    return segs


def nearest_red_distance(R, F):
    """
    Input: R (red points, at least 3), F (candidate sites)
    Output: list: distance from every site to its nearest red point
    What it does: builds the Voronoi diagram of the red points and a trapezoidal-map point-location structure
        on it, then finds the Voronoi cell of every site in O((n + s) log n) time
    """
    assert len(R) >= 3, "at least 3 red points are needed to build the Voronoi diagram"
    pts = list(R) + list(F)
    span = max(max(x for x, _ in pts) - min(x for x, _ in pts), max(y for _, y in pts) - min(y for _, y in pts))
    segs = _voronoi_edges(R, Voronoi(R), 1e3 * span)
    xs = [e[0] for s in segs for e in s[:2]] + [x for x, _ in F]
    ys = [e[1] for s in segs for e in s[:2]] + [y for _, y in F]
    root = _Trapezoid(None, None, (min(xs) - 1, min(ys) - 1), (max(xs) + 1, max(ys) + 1)).node
    random.Random(0).shuffle(segs)
    for s in segs:
        _insert_segment(root, s)
    out = []
    for f in F:
        t = _locate_trapezoid(root, f)
        s = t.top or t.bottom
        assert s, "trapezoid touches no Voronoi edge; increase `far`"
        a, b = s[2]
        out.append(min(math.dist(f, R[a]), math.dist(f, R[b])))
    return out


def candidate_radii(B, F):
    """
    Input: B (blue points), F (candidate sites)
    Output: sorted list of all distances between a site and a blue point
    What it does: lists every radius at which some disk starts to cover a new blue point
    """
    return sorted({math.dist(f, b) for f in F for b in B})


def feasible_sites(B, nearest, F, L):
    """
    Input: B (blue points), nearest (nearest-red distance of every site), F (sites), L (radius)
    Output: Fp (sites whose radius-L disk covers no red point), g (dict: site -> number of blue points covered)
    What it does: keeps the sites whose nearest red point is farther than L and counts the blue points in each
        of their disks
    """
    Fp = [i for i in range(len(F)) if nearest[i] > L]
    g = {i: sum(math.dist(F[i], b) <= L for b in B) for i in Fp}
    return Fp, g


def overlapping_pairs(F, Fp, L):
    """
    Input: F (sites), Fp (feasible sites), L (radius)
    Output: list of pairs (i, i') with i < i' whose radius-L disks overlap (distance < 2L)
    What it does: checks every pair of feasible sites
    """
    return [(i, i2) for a, i in enumerate(Fp) for i2 in Fp[a + 1:] if math.dist(F[i], F[i2]) < 2 * L]


def build_CA(F, Fp, g, L, k, vtype=GRB.BINARY):
    """
    Input: F, Fp, g, L, k, vtype (GRB.BINARY for the ILP, GRB.CONTINUOUS for the LP relaxation)
    Output: Gurobi model and its variables y
    What it does: builds the CA model: maximize sum g(i) y_i subject to sum y_i <= k and y_i + y_i' <= 1 for
        every overlapping pair, with y_i binary (or 0 <= y_i <= 1)
    """
    mdl = gp.Model("CA", env=ENV)
    y = mdl.addVars(Fp, ub=1, vtype=vtype, name="y")
    mdl.setObjective(gp.quicksum(g[i] * y[i] for i in Fp), GRB.MAXIMIZE)
    mdl.addConstr(y.sum() <= k, "at_most_k")
    for i, i2 in overlapping_pairs(F, Fp, L):
        mdl.addConstr(y[i] + y[i2] <= 1, f"no_overlap[{i},{i2}]")
    return mdl, y


def solve_exact(build, B, R, F, k):
    """
    Input: build (build_CA or build_AR), B, R, F, k
    Output: dict best (L, obj, sites, nF, ncons, lp), or None if no site is ever feasible
    What it does: for every candidate radius (smallest first) solves the ILP on the feasible sites and keeps
        the largest objective (the smaller radius on ties); then solves the LP relaxation at that radius
    """
    best = None
    nearest = nearest_red_distance(R, F)
    for L in candidate_radii(B, F):
        Fp, g = feasible_sites(B, nearest, F, L)
        if not Fp:
            continue
        mdl, y = build(F, Fp, g, L, k)
        mdl.optimize()
        if best is None or mdl.ObjVal > best["obj"] + 1e-9:
            best = dict(L=L, obj=round(mdl.ObjVal), sites=[i for i in Fp if y[i].X > 0.5],
                        nF=len(Fp), ncons=mdl.NumConstrs)
    if best is None:
        return None
    Fp, g = feasible_sites(B, nearest, F, best["L"])
    mdl = build(F, Fp, g, best["L"], k)[0]
    mdl.update()
    lp = mdl.relax()
    lp.optimize()
    best["lp"] = lp.ObjVal
    return best


def solve_with_cuts(find_cut, B, R, F, k, trace=None):
    """
    Input: find_cut (find_cg_cut, find_clique_cut or find_clique_or_cg_cut), B, R, F, k,
        trace (optional dict with lists "rounds" and "radii" that collects every step)
    Output: dict best (L, obj, sites, nF, ncons, lp0, lp, rounds, ncuts, integral, tot), or None
    What it does: at every candidate radius solves the LP relaxation of CA; while y* is fractional asks
        find_cut for a violated cut, adds it and solves again; stops when y* is integral or no cut is found.
        The best radius is taken over the radii where y* became integral; tot holds totals over all radii
    """
    nearest = nearest_red_distance(R, F)
    best, tot = None, dict(frac=0, closed=0, cuts=0, stuck=0, stuck_lp=None)
    for L in candidate_radii(B, F):
        Fp, g = feasible_sites(B, nearest, F, L)
        if not Fp:
            continue
        edges = overlapping_pairs(F, Fp, L)
        mdl, y = build_CA(F, Fp, g, L, k, GRB.CONTINUOUS)
        lp0, rounds, ncuts = None, 0, 0
        while True:
            mdl.optimize()
            ys = {i: y[i].X for i in Fp}
            integral = all(min(v, 1 - v) < 1e-6 for v in ys.values())
            if lp0 is None:
                lp0, frac0 = mdl.ObjVal, not integral
            cuts = [] if integral else find_cut(Fp, edges, k, ys)
            if trace is not None:
                trace["rounds"].append(dict(L=L, round=rounds, lp=mdl.ObjVal, integral=integral,
                                            ystar=ys, cuts=cuts))
            if not cuts:
                break
            for coef, rhs, *_ in cuts:
                mdl.addConstr(gp.quicksum(c * y[i] for i, c in coef.items()) <= rhs, f"cut[{ncuts}]")
                ncuts += 1
            rounds += 1
        tot["frac"] += frac0
        tot["closed"] += frac0 and integral
        tot["cuts"] += ncuts
        if not integral:
            tot["stuck"] += 1
            tot["stuck_lp"] = max(tot["stuck_lp"] or 0, mdl.ObjVal)
        if trace is not None:
            trace["radii"].append(dict(L=L, nF=len(Fp), edges=len(edges), lp0=lp0, lp=mdl.ObjVal,
                                       ilp=round(mdl.ObjVal) if integral else None,
                                       rounds=rounds, ncuts=ncuts, frac0=frac0, integral=integral))
        if integral and (best is None or mdl.ObjVal > best["obj"] + 1e-9):
            best = dict(L=L, obj=round(mdl.ObjVal), sites=[i for i in Fp if ys[i] > 0.5], nF=len(Fp),
                        ncons=mdl.NumConstrs, lp0=lp0, lp=mdl.ObjVal, rounds=rounds, ncuts=ncuts,
                        integral=integral)
    if best is None:
        return None
    best["tot"] = tot
    return best


def print_cut_summary(name, best):
    """
    Input: name (method name), best (result of solve_with_cuts)
    Output: nothing (prints)
    What it does: prints the LP value before and after the cuts at the best radius, the share of the gap
        closed, the rounds and cuts, and the totals over all radii, including the radii left fractional
    """
    b, t = best, best["tot"]
    gap = b["lp0"] - b["obj"]
    closed = 100.0 if gap < 1e-9 else 100 * (b["lp0"] - b["lp"]) / gap
    print(f"[{name}] at L*: LP before cuts={b['lp0']:.3f}  after cuts={b['lp']:.3f}  ILP={b['obj']}  "
          f"gap closed={closed:.1f}%  rounds={b['rounds']}  cuts={b['ncuts']}  LP integral after cuts={b['integral']}")
    print(f"[{name}] over all radii: fractional LPs={t['frac']}  made integral by cuts={t['closed']}  "
          f"total cuts={t['cuts']}")
    print(f"[{name}] radii left fractional (no violated cut found)={t['stuck']}  "
          f"largest LP value there={t['stuck_lp']}")


def verify_solution(best, B, R, F, k):
    """
    Input: best (a result), B, R, F, k
    Output: nothing (raises AssertionError if something is wrong)
    What it does: checks by brute force the nearest-red distances, at most k disks, no red point covered,
        no two disks overlapping, and that the number of blue points covered equals the objective
    """
    L, S = best["L"], best["sites"]
    nearest = nearest_red_distance(R, F)
    assert all(abs(nearest[i] - min(math.dist(f, r) for r in R)) < 1e-9 for i, f in enumerate(F)), \
        "nearest red distance wrong"
    assert len(S) <= k
    assert all(math.dist(F[i], r) > L for i in S for r in R), "red point covered"
    assert all(math.dist(F[a], F[b]) >= 2 * L for x, a in enumerate(S) for b in S[x + 1:]), "disks overlap"
    covered = sum(any(math.dist(F[i], b) <= L for i in S) for b in B)
    assert covered == best["obj"], (covered, best["obj"])


def plot_solution(best, B, R, F, fname, title):
    """
    Input: best, B, R, F, fname (file name or BytesIO), title
    Output: nothing (writes the picture)
    What it does: draws the blue and red points, the candidate sites, the Voronoi diagram of the red points
        and the chosen disks
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 6))
    voronoi_plot_2d(Voronoi(R), ax=ax, show_points=False, show_vertices=False,
                    line_colors="red", line_alpha=0.3, line_style="--")
    ax.set_xlim(-0.1 * BOX, 1.1 * BOX)
    ax.set_ylim(-0.1 * BOX, 1.1 * BOX)
    ax.scatter(*zip(*B), c="blue", s=18, label="blue")
    ax.scatter(*zip(*R), c="red", s=18, label="red")
    ax.scatter(*zip(*F), c="gray", marker="x", s=20, label="candidate sites")
    for i in best["sites"]:
        ax.add_patch(plt.Circle(F[i], best["L"], fill=False, color="green"))
        ax.plot(*F[i], "g*", ms=10)
    ax.set_aspect("equal")
    ax.set_title(title)
    ax.legend(loc="upper right", fontsize=7)
    fig.savefig(fname, dpi=120, bbox_inches="tight")
    plt.close(fig)


def print_result(name, best, k):
    """
    Input: name (method name), best, k
    Output: nothing (prints)
    What it does: prints the radius, blue points covered, LP value, chosen sites, number of feasible sites
        and number of constraints
    """
    print(f"[{name}] k={k}  radius L={best['L']:.3f}  blue covered={best['obj']}  "
          f"LP relaxation={best['lp']:.3f}  sites={best['sites']}  feasible sites={best['nF']}  "
          f"#constraints={best['ncons']}")


def run_from_command_line(solver, name):
    """
    Input: solver (function (B, R, F, k) -> best), name (method name); seed from the command line
    Output: seed, B, R, F, best
    What it does: makes the instance from the seed (random if none is given), solves it, verifies and prints
        the result, and saves the picture <name>_seed<seed>.png
    """
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else random.randrange(10**6)
    B, R, F = generate_instance(seed)
    print(f"seed={seed}  |B|={len(B)}  |R|={len(R)}  |F|={len(F)}")
    best = solver(B, R, F, K)
    verify_solution(best, B, R, F, K)
    print_result(name, best, K)
    fname = f"{name}_seed{seed}.png"
    plot_solution(best, B, R, F, fname, f"{name}: seed={seed}, k={K}, L={best['L']:.2f}, covered={best['obj']}")
    print("plot ->", fname)
    return seed, B, R, F, best


if __name__ == "__main__":
    run_from_command_line(lambda B, R, F, k: solve_exact(build_CA, B, R, F, k), "CA")
