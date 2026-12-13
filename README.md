# Maximum Separation of Blue Points from Red Points Using 𝒌 Congruent Disks

## Files

| File | What it does |
|---|---|
| `CA.py` | Shared code: instance generation, nearest-red distances (Voronoi diagram + point location), feasible sites, the **CA** model (pairwise overlap constraints), the exact solver over all radii, the cutting-plane loop, solution check and plot |
| `AR.py` | The **AR** model (one constraint per crossing point of two circles); compares its optimum with CA |
| `cg_cuts.py` | Chvatal-Gomory cut search, and CA + CG cuts |
| `clique_cuts.py` | Clique cut search (lens, bipartite graph, minimum s-t cut), and CA + clique cuts |
| `clique_then_cg.py` | CA with clique cuts first, then CG cuts when no clique cut is found (**GC-CG**) |
| `lp_rounding.py` | AR LP relaxation followed by randomized rounding (Phase I + Phase II) |
| `rounding_experiment.py` | Runs the rounding many times at one radius and compares the mean weight with the LP value |
| `app.py` | Streamlit app to run any of the methods on one instance and download the results |
| `results_table.py` | Runs CA, AR and GC-CG on a list of instances and writes one CSV table |

All files import the shared code from `CA.py`, so keep them in the same folder.

## Setup

Python 3.9 or newer and a Gurobi licence are needed. Run every command from inside the project
folder.

### 1. Create a virtual environment (once)

macOS / Linux:

```bash
python3 -m venv .venv
```

Windows (PowerShell or the VS Code terminal):

```powershell
python -m venv .venv
```

### 2. Activate it (every time you open a new terminal)

macOS / Linux:

```bash
source .venv/bin/activate
```

Windows (PowerShell or the VS Code terminal):

```powershell
.venv\Scripts\Activate.ps1
```

If Windows refuses with "running scripts is disabled", run this once and activate again:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

The prompt now starts with `(.venv)`. Inside the environment `python` and `pip` work the same on every
system.

### 3. Install the packages (once)

```bash
pip install -r requirements.txt
```

### 4. Check Gurobi

```bash
python -c "import gurobipy; print(gurobipy.gurobi.version())"
```

To leave the environment later: `deactivate`.

## Instances

Every instance is generated from five numbers: `B` (blue points), `R` (red points, at least 3), `SITES`
(candidate sites), `K` (maximum number of disks) and a `seed`. All points are drawn uniformly at random in the
square [0, 1000] x [0, 1000] from one random stream (blue first, then red, then sites). The same five numbers
give exactly the same instance on every machine. Changing any size changes all points.

## 1. The app (one instance at a time)

```bash
streamlit run app.py
```

A browser tab opens.

1. In the sidebar set `|B|`, `|R|`, `|F|`, `k` and the seed (or tick **use a random seed**).
2. Under **Methods** choose what to run:
   - **CA** - exact, pairwise overlap model
   - **AR** - exact, crossing-point model
   - **CA + CG cuts** - LP of CA with Chvatal-Gomory cuts
   - **CA + clique cuts** - LP of CA with clique cuts
   - **CA + clique cuts, then CG cuts** - GC-CG
   - **LP rounding (Phase I + II)** - AR LP followed by randomized rounding
3. Press **Run**. The page shows a results table (radius, blue covered, LP values, cut counts, time, a check
   that the solution is valid), a time chart and a picture of each solution.
4. **Download results (CSV)** saves the table.

**Rounding experiment** (bottom of the sidebar): set the number of trials and press **Run rounding
experiment** to repeat the rounding many times at the best radius and see the mean weight, the per-site
frequencies and a running-mean plot.

The switch **Gurobi's own CG cuts** turns Gurobi's built-in Gomory, zero-half and mod-k cuts on or off.

## 2. The results table (many instances, one CSV)

Edit the list at the top of `results_table.py`; each line is `(B, R, SITES, K, seed)`, and `None` as the
seed means a random seed:

```python
INSTANCES = [
    (40, 8, 30, 5, 1),
    (60, 15, 30, 5, None),
]
```

To repeat one size with many random seeds:

```python
INSTANCES = [(40, 4, 40, 5, None)] * 50 + [(60, 15, 30, 5, None)] * 50
```

Run:

```bash
python results_table.py
```

- One row per instance is added to **`results_table.csv`** as soon as it finishes. The file is never
  overwritten, so earlier rows are kept.
- Every instance has a time limit of 10 minutes (`TIME_LIMIT = 600` seconds at the top of the file). An
  instance that runs longer is stopped, written to **`slow_instances.csv`**, and the run goes on.
- Run the slow instances later without a time limit; their rows are added to the same table:

  ```bash
  python results_table.py slow_instances.csv
  ```

  Delete `slow_instances.csv` afterwards, or the next run of this command repeats them.

### Columns

| Column | Meaning |
|---|---|
| `B`, `R`, `SITES`, `K`, `seed` | the instance |
| `CA: obj`, `AR: obj`, `GC-CG: obj` | blue points covered by the best solution |
| `CA: LP`, `AR: LP` | LP relaxation value at the best radius |
| `GC-CG: LP` | LP value at the best radius after the cuts (equal to its obj, because a radius is accepted only once its LP is integral) |
| `GC-CG: #clique`, `GC-CG: #CG` | clique cuts and CG cuts added, summed over all radii |
| `... time` | seconds |

### Long runs

- macOS: `caffeinate -i python results_table.py > batch.log 2>&1 &`
- Windows (PowerShell): `python results_table.py *> batch.log`, and keep the PC awake with
  `powercfg /change standby-timeout-ac 0`
- Progress: `tail -f batch.log` (macOS) or `Get-Content batch.log -Wait` (Windows)
- Stop: Ctrl+C. Finished rows stay in `results_table.csv`.

## 3. Single methods from the command line

Each method file can also run on its own with the default sizes (`B = 300`, `R = 100`, `SITES = 200`,
`K = 3`, set at the top of `CA.py`) and an optional seed:

```bash
python CA.py 42
python AR.py 42
python cg_cuts.py 42
python clique_cuts.py 42
python clique_then_cg.py 42
python lp_rounding.py 42
python rounding_experiment.py 42 5000
```

Each prints the result and saves a picture `<method>_seed<seed>.png`. The cut methods also print whether
their optimum is the same as exact CA.
