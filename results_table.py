import csv
import multiprocessing as mp
import os
import queue
import random
import sys
import time

from AR import build_AR
from CA import build_CA, generate_instance, set_gurobi_cuts, solve_exact
from clique_then_cg import solve_clique_then_cg

INSTANCES = [
    (40, 8, 30, 5, 1),
    (40, 8, 30, 5, 18),
    (80, 12, 30, 4, 5),
    (40, 4, 40, 5, 5),
    (60, 15, 45, 6, 4),
    (40, 4, 40, 5, 18),
    (40, 4, 40, 5, 16),
    (40, 4, 40, 5, 6),
    (40, 4, 40, 5, 1),
    (40, 4, 40, 5, 26),
] + [(60, 15, 30, 5, None)] * 10

TIME_LIMIT = 600
SLOW_FILE = "slow_instances.csv"
RESULTS_FILE = "results_table.csv"

HEADER = ["B", "R", "SITES", "K", "seed",
          "CA: obj", "CA: LP", "CA: time",
          "AR: obj", "AR: LP", "AR: time",
          "GC-CG: obj", "GC-CG: LP", "GC-CG: #clique", "GC-CG: #CG", "GC-CG: time"]


def timed(run):
    """
    Input: run (function with no arguments)
    Output: (result of run, seconds taken)
    What it does: runs the function and measures its wall-clock time
    """
    t0 = time.perf_counter()
    out = run()
    return out, round(time.perf_counter() - t0, 3)


def solve_generated_instance(n_blue, n_red, n_sites, k, seed):
    """
    Input: n_blue, n_red, n_sites, k, seed
    Output: one table row (list of values) in the order of HEADER
    What it does: generates the instance from the seed and solves it with CA, AR and clique-then-CG cuts
    """
    B, R, F = generate_instance(seed, n_blue, n_red, n_sites)
    return solve_instance(B, R, F, k, [n_blue, n_red, n_sites, k, seed])


def solve_instance(B, R, F, k, head):
    """
    Input: B, R, F (points), k, head (first five table values: B, R, SITES, K, seed)
    Output: one table row (list of values) in the order of HEADER
    What it does: solves the point set with CA, AR and clique-then-CG cuts and collects objective, LP value,
        time and cut counts
    """
    ca, t_ca = timed(lambda: solve_exact(build_CA, B, R, F, k))
    ar, t_ar = timed(lambda: solve_exact(build_AR, B, R, F, k))
    set_gurobi_cuts(False)
    gc, t_gc = timed(lambda: solve_clique_then_cg(B, R, F, k))
    set_gurobi_cuts(True)
    r = lambda v: round(v, 4)
    if ca is None:
        return head + ["no feasible site"] + [""] * (len(HEADER) - 6)
    out = head + [ca["obj"], r(ca["lp"]), t_ca, ar["obj"], r(ar["lp"]), t_ar]
    if gc is None:
        return out + ["no radius became integral", "", "", "", t_gc]
    return out + [gc["obj"], r(gc["lp"]), gc["tot"]["clique_cuts"], gc["tot"]["cg_cuts"], t_gc]


def _worker(result_queue, instance):
    """
    Input: result_queue (queue for the result), instance (B, R, SITES, K, seed)
    Output: nothing (puts the table row, or a FAILED row, into the queue)
    What it does: solves one instance inside a separate process so that it can be stopped at the time limit
    """
    try:
        result_queue.put(solve_generated_instance(*instance))
    except Exception as e:
        result_queue.put(list(instance) + [f"FAILED: {e}"])


def run_with_time_limit(instance, limit):
    """
    Input: instance (B, R, SITES, K, seed), limit (seconds, or None for no limit)
    Output: the table row, or None if the instance did not finish within the limit
    What it does: runs _worker in a new process and stops it if it takes longer than the limit
    """
    result_queue = mp.Queue()
    proc = mp.Process(target=_worker, args=(result_queue, instance))
    proc.start()
    try:
        out = result_queue.get(timeout=limit)
    except queue.Empty:
        out = None
        proc.terminate()
    proc.join()
    return out


def append_row(path, header, values):
    """
    Input: path (CSV file), header (column names), values (one row)
    Output: nothing
    What it does: appends the row to the CSV file, writing the header first if the file does not exist yet
    """
    new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(header)
        w.writerow(values)


def run_batch(instances, limit, path=RESULTS_FILE):
    """
    Input: instances (list of (B, R, SITES, K, seed); seed None = random), limit (seconds per instance, or
        None for no limit), path (output CSV)
    Output: nothing (appends one row per finished instance to path, and every instance that hits the limit
        to SLOW_FILE)
    What it does: solves every instance with CA, AR and clique-then-CG cuts; an instance that takes longer
        than the limit is stopped and saved to SLOW_FILE so it can be run later without a limit
    """
    for n_blue, n_red, n_sites, k, seed in instances:
        seed = random.randrange(10**6) if seed is None else seed
        print(f"=== B={n_blue} R={n_red} SITES={n_sites} K={k} seed={seed}", flush=True)
        out = run_with_time_limit((n_blue, n_red, n_sites, k, seed), limit)
        if out is None:
            print(f"    TIMEOUT after {limit} s -> {SLOW_FILE}", flush=True)
            append_row(SLOW_FILE, ["B", "R", "SITES", "K", "seed"], [n_blue, n_red, n_sites, k, seed])
        else:
            append_row(path, HEADER, out)
    print("done:", path)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        with open(sys.argv[1]) as f:
            todo = [tuple(map(int, row)) for row in list(csv.reader(f))[1:] if row]
        run_batch(todo, None)
    else:
        run_batch(INSTANCES, TIME_LIMIT)
