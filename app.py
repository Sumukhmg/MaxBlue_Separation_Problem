import io
import random
import time
from functools import partial

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from AR import build_AR
from CA import build_CA, generate_instance, plot_solution, set_gurobi_cuts, solve_exact, solve_with_cuts, \
    verify_solution
from cg_cuts import find_cg_cut
from clique_cuts import find_clique_cut
from clique_then_cg import solve_clique_then_cg
from lp_rounding import solve_by_rounding
from rounding_experiment import plot_running_mean, run_rounding_experiment

ROUND = "LP rounding (Phase I + II)"

METHODS = {
    "CA": lambda B, R, F, k, seed: solve_exact(build_CA, B, R, F, k),
    "AR": lambda B, R, F, k, seed: solve_exact(build_AR, B, R, F, k),
    "CA + CG cuts": lambda B, R, F, k, seed: solve_with_cuts(find_cg_cut, B, R, F, k),
    "CA + clique cuts": lambda B, R, F, k, seed: solve_with_cuts(partial(find_clique_cut, F), B, R, F, k),
    "CA + clique cuts, then CG cuts": lambda B, R, F, k, seed: solve_clique_then_cg(B, R, F, k),
    ROUND: lambda B, R, F, k, seed: solve_by_rounding(B, R, F, k, seed),
}

st.set_page_config(page_title="Max-Blue Separation", layout="wide")
st.title("Max-Blue Separation with k disks")

with st.sidebar:
    st.header("Instance")
    m = st.number_input("blue points |B|", 1, 5000, 30)
    n = st.number_input("red points |R|  (at least 3)", 3, 5000, 10)
    s = st.number_input("candidate sites |F|", 1, 5000, 20)
    k = st.number_input("number of disks k", 1, 100, 3)
    use_random = st.checkbox("use a random seed")
    seed = st.number_input("seed", 0, 10**6, 42, disabled=use_random)
    if use_random:
        seed = random.randrange(10**6)
    st.header("Methods")
    chosen = st.multiselect("run these", list(METHODS), default=["CA", "AR"])
    gurobi_cuts = st.toggle("Gurobi's own CG cuts (Gomory, zero-half, mod-k)", value=False,
                            help="Off: the ILP solves use only our cuts. Applies to every method.")
    run = st.button("Run", type="primary")
    st.header("Rounding experiment")
    trials = st.number_input("trials (runs of Phase I + II)", 100, 1_000_000, 5000, step=1000)
    run_rounding = st.button("Run rounding experiment")

st.caption(f"Number of candidate radii = |F| x |B| = {m * s:,}. Large values take longer.")

if run and chosen:
    set_gurobi_cuts(gurobi_cuts)
    B, R, F = generate_instance(int(seed), int(m), int(n), int(s))
    st.write(f"**seed = {seed}**, |B| = {m}, |R| = {n}, |F| = {s}, k = {k}, "
             f"Gurobi's own CG cuts: **{'on' if gurobi_cuts else 'off'}**")
    rows, pictures, steps_at_best = [], [], None
    for name in chosen:
        with st.spinner(f"running {name} ..."):
            start = time.perf_counter()
            try:
                best = METHODS[name](B, R, F, int(k), int(seed))
            except Exception as e:
                st.error(f"{name} failed: {type(e).__name__}: {e}")
                continue
            seconds = time.perf_counter() - start
        if best is None:
            st.warning(f"{name}: no solution. Either every candidate site has a red point inside its disk at "
                       f"every radius, or (cut methods) no radius ended with an integral LP solution.")
            continue
        try:
            verify_solution(best, B, R, F, int(k))
            ok = "yes"
        except AssertionError as e:
            ok = f"NO: {e}"
        tot = best.get("tot", {})
        rows.append({
            "method": name,
            "time (s)": round(seconds, 3),
            "best radius L*": round(best["L"], 3),
            "blue covered": best["obj"],
            "LP value at L*": round(best["lp"], 3),
            "LP before cuts": round(best.get("lp0", best["lp"]), 3),
            "cuts at L*": best.get("ncuts"),
            "total cuts (all radii)": tot.get("cuts"),
            "clique cuts (all radii)": tot.get("clique_cuts"),
            "CG cuts (all radii)": tot.get("cg_cuts"),
            "radii left fractional": tot.get("stuck"),
            "largest LP value there": round(tot["stuck_lp"], 3) if tot.get("stuck_lp") else None,
            "feasible sites at L*": best["nF"],
            "#constraints at L*": best["ncons"],
            "chosen sites": str(best["sites"]),
            "solution checked": ok,
            "Gurobi CG cuts": "on" if gurobi_cuts else "off",
        })
        buf = io.BytesIO()
        plot_solution(best, B, R, F, buf, f"{name}: L = {best['L']:.2f}, covered = {best['obj']}")
        plt.close("all")
        pictures.append((name, buf))
        if "steps" in best:
            steps_at_best = (best["L"], best["steps"])

    if not rows:
        st.stop()
    st.subheader("Results")
    table = pd.DataFrame(rows)
    st.dataframe(table, hide_index=True, width="stretch")
    st.download_button("Download results (CSV)", table.to_csv(index=False),
                       file_name=f"results_seed{seed}_B{m}_R{n}_F{s}_k{k}.csv", mime="text/csv",
                       on_click="ignore")
    st.bar_chart(table, x="method", y="time (s)")
    exact = table[(table.method != ROUND) & ~(table["radii left fractional"].fillna(0) > 0)]
    if len(set(exact["blue covered"])) == 1:
        st.success("All selected exact methods found the same optimum.")
    elif len(exact):
        st.error("The exact methods found different optima.")
    if (table["radii left fractional"].fillna(0) > 0).any():
        st.info("A cut method stopped with a fractional LP at some radii (no violated cut found). There is no "
                "integer solution at those radii; the LP value there is only an upper bound. If that value is "
                "above 'blue covered', the result is not proven optimal.")

    if steps_at_best:
        L, steps = steps_at_best
        st.subheader(f"LP rounding: Phase I and Phase II at L* = {L:.3f}")
        st.caption("Phase I fills the rows from top to bottom (j = 1..t): the site taken and its eta. "
                   "Phase II goes from the bottom up (j = t..1): sampled with probability y*/50, added if "
                   "it overlaps no chosen disk. Empty = Phase II stopped before this step (|S| = k).")
        st.dataframe(pd.DataFrame(steps).rename(columns={"y_star": "y*"}), hide_index=True, width="stretch")

    st.subheader("Plots")
    columns = st.columns(min(len(pictures), 2))
    for j, (name, buf) in enumerate(pictures):
        columns[j % len(columns)].image(buf, caption=name)
elif run:
    st.warning("Select at least one method.")

if run_rounding:
    B, R, F = generate_instance(int(seed), int(m), int(n), int(s))
    with st.spinner(f"running Phase I + II {int(trials):,} times ..."):
        start = time.perf_counter()
        res = run_rounding_experiment(B, R, F, int(k), int(trials), int(seed))
        seconds = time.perf_counter() - start
    if res is None:
        st.warning("No feasible site at any radius.")
        st.stop()
    st.subheader(f"Rounding experiment at L* = {res['L']:.3f}  (seed = {seed}, {int(trials):,} trials, "
                 f"{seconds:.2f} s)")
    c = st.columns(5)
    c[0].metric("OPT_ILP", f"{res['opt_ilp']:.0f}")
    c[1].metric("OPT_LP", f"{res['opt_lp']:.3f}")
    c[2].metric("mean weight of S", f"{res['mean']:.4f}")
    c[3].metric("OPT_ILP / mean", f"{res['ratio_ilp']:.2f}", help="observed factor")
    c[4].metric("alpha", f"{res['alpha']:.0f}")
    holds = res["mean"] >= res["opt_lp"] / res["alpha"]
    (st.success if holds else st.error)(
        f"mean weight {res['mean']:.4f} {'>=' if holds else '<'} OPT_LP / {res['alpha']:.0f} = "
        f"{res['opt_lp'] / res['alpha']:.4f} (OPT_LP / mean = {res['ratio_lp']:.2f}). Empty S in "
        f"{res['empty']:.1%} of the trials; weight of S between {res['min']} and {res['max']}.")
    buf = io.BytesIO()
    plot_running_mean(res, buf)
    st.image(buf)
    st.markdown("**Per site:** y\\*ᵢ / alpha against the observed frequency of the site in S")
    st.dataframe(pd.DataFrame(res["sites"]).rename(columns={"y_star": "y*", "bound": "y*/alpha",
                                                            "observed": "observed Pr(i in S)",
                                                            "holds": "observed >= y*/alpha"}),
                 hide_index=True, width="stretch")
    st.bar_chart(pd.Series(res["weights"]).value_counts().sort_index().rename("trials"),
                 x_label="weight of S", y_label="number of trials")
