# Data_Algo_Final
# Adaptive Hybrid Heuristic (AHH) for Dynamic TSP

A trigger-response architecture for solving the Travelling Salesman Problem in **dynamic environments** — where new nodes arrive mid-route, edges get severed by no-fly zones, and edge weights change in real time. Built for the DSA final project.

The system combines:

- **Reactive tier** — cheapest insertion + localised 2-opt for low-latency response to events
- **Global tier** — MAX-MIN Ant System (ACO) running in the background for asymptotic optimality
- **Adaptive switching** — only swap to a global solution when improvement exceeds a threshold, preventing thrashing in volatile environments

## Project Structure

```
src_pkg/
├── kdtree.py           Spatial index for fast nearest-neighbour queries
├── union_find.py       Disjoint-set for tour connectivity checks
├── tour.py             Tour data structure + reactive heuristics
├── aco.py              Ant Colony Optimisation (global tier)
├── lk_baseline.py      Lin-Kernighan-style baseline (or-opt + 3-opt)
├── ahh.py              AHH controller — orchestrates everything
├── tsplib_loader.py    Loader for TSPLIB benchmark instances
├── experiments.py      Experimental harness (E1–E5)
└── plot_results.py     Generates all figures from CSV outputs
```

## File Descriptions

### Core data structures

**`kdtree.py`** — 2D KD-Tree supporting `O(log n)` nearest-neighbour queries. Used by the AHH controller to find the cheapest insertion point when a new distress node arrives, avoiding an `O(n²)` distance-matrix rebuild.

**`union_find.py`** — Disjoint-Set Union (DSU) with path compression and union-by-rank, giving `O(α(n))` find/union. Tracks edge presence so the controller can verify connectivity after no-fly zones sever edges and decide whether a reroute is needed.

**`tour.py`** — Core `Tour` class with the reactive-tier heuristics: greedy nearest-neighbour construction (`O(n log n)`), cheapest insertion for new nodes (`O(k log n)`), and a localised 2-opt restricted to a `k`-NN subgraph (`O(k·n)` per pass).

### Optimisation engines

**`aco.py`** — Ant Colony Optimisation using the MAX-MIN Ant System (MMAS) variant for stable convergence. Runs as the global tier — invoked periodically from a background thread. The AHH controller decides whether to adopt its solution based on the optimality gap.

**`lk_baseline.py`** — Near-optimal TSP baseline used as a Lin-Kernighan proxy. Provides two complementary local-search improvers: `or_opt` (relocate a chain of consecutive nodes) and `three_opt` (remove three non-adjacent edges and reconnect optimally). Used as the near-optimal reference tour in Experiment 6.

### Controller

**`ahh.py`** — The Adaptive Hybrid Heuristic controller. Orchestrates the trigger-response loop:

| Trigger | Response |
|---|---|
| New distress node arrives | Cheapest insertion + localised 2-opt |
| No-fly zone severs an edge | Union-Find integrity check → repair / reroute |
| Timer fires (global) | ACO refinement in a background thread |

Adaptive switching only pushes a global solution when the relative improvement exceeds `SWITCH_THRESHOLD` (default 2%) to prevent thrashing in volatile environments.

### Evaluation & benchmarks

**`tsplib_loader.py`** — Loads TSPLIB benchmark instances with verified known-optimal tour lengths, allowing rigorous evaluation against the true optimum rather than another heuristic. Embedded instances cover `n=51` to `n=101` (berlin52, eil51/76/101, st70, pr76).

**`experiments.py`** — Experimental harness covering five experiments:
- **E1** — KD-Tree construction and query time vs `n`
- **E2** — Reactive latency under node insertion (cheapest-insert + 2-opt)
- **E3** — Optimality gap: reactive vs ACO baseline vs greedy-NN
- **E4** — Scalability: tour-length degradation under increasing volatility
- **E5** — Adaptive switching: measured benefit of global updates

Results are written as CSVs to `../results/`.

**`plot_results.py`** — Reads the CSVs produced by `experiments.py` and produces all figures for the final report. Outputs to `../results/figures/`.

## Setup

Requires Python 3.9+ (uses PEP 604 type hints and `from __future__ import annotations`).

Install dependencies:

```bash
pip install numpy matplotlib
```

The remaining modules — `kdtree`, `union_find`, `tour`, `aco`, `ahh`, `tsplib_loader`, `lk_baseline` — are all in this package and import each other directly. Make sure `src_pkg/` is your working directory or on `PYTHONPATH`.

## Running the experiments

From inside `src_pkg/`:

```bash
# Run all five experiments — writes CSVs to ../results/
python experiments.py

# Generate all figures from the CSVs — writes PNGs to ../results/figures/
python plot_results.py

# Sanity-check the TSPLIB loader on its embedded instances
python tsplib_loader.py
```

The expected directory layout is:

```
project_root/
├── src_pkg/         (this folder)
└── results/
    └── figures/     (created automatically)
```

## AI Usage

Generative AI was used as a development aid during this project. Specifically:

- **Code review and refactoring** — used to suggest cleaner abstractions for the controller's event dispatch, and to identify edge cases in the 3-opt reconnection logic.
- **Documentation** — module-level docstrings, inline comments explaining algorithmic invariants, and this README were drafted with AI assistance and then reviewed and edited for accuracy.
- **Debugging** — used to help diagnose subtle bugs (e.g. a stale-edge issue in the Union-Find integrity check after node removal) by walking through hypotheses.

All AI-generated code was reviewed, tested against the experiments and TSPLIB benchmarks, and modified where needed before being committed. The algorithmic design (the trigger-response architecture, the choice of MMAS for the global tier, the adaptive-switching threshold) was authored manually; AI assistance was confined to implementation, documentation, and debugging support.

No AI was used to generate experimental results or to fabricate any data reported in the final write-up.
