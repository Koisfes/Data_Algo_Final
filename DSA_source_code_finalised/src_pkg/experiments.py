"""
experiments.py
--------------
Experimental harness for the DSA final project.

Covers:
  E1 — KD-Tree construction + query time vs n
  E2 — Reactive latency (cheapest-insert + 2-opt) under node insertion
  E3 — Optimality gap: reactive vs ACO baseline vs greedy-NN
  E4 — Scalability: tour length degradation under increasing volatility
  E5 — Adaptive switching: benefit of global updates

Run:  python experiments.py
Results are saved to ../results/ as CSV files.
"""

from __future__ import annotations
import os, sys, time, csv, random, math, statistics
sys.path.insert(0, os.path.dirname(__file__))

from kdtree import KDTree, euclidean
from tour import Tour, tour_length
from aco import ACO
from ahh import (AHHController, NodeInsertEvent, NodeRemoveEvent,
                 EdgeRemoveEvent, EdgeWeightEvent)

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

RNG = random.Random(573)   # reproducible


# ======================================================================
# Dataset generators
# ======================================================================

def random_coords(n: int, seed: int = 0,
                  bounds: tuple = (0, 100)) -> list[tuple[float, float]]:
    r = random.Random(seed)
    lo, hi = bounds
    return [(r.uniform(lo, hi), r.uniform(lo, hi)) for _ in range(n)]


def houston_coords(n: int) -> list[tuple[float, float]]:
    """
    Synthetic dataset mimicking Houston, TX geographic spread.
    Latitude  : 29.5 – 30.1  (roughly 66 km N-S)
    Longitude : -95.8 – -95.0 (roughly 70 km E-W)
    """
    r = random.Random(42)
    return [(r.uniform(29.5, 30.1), r.uniform(-95.8, -95.0)) for _ in range(n)]


# ======================================================================
# Experiment 1 — KD-Tree build + query time scaling
# ======================================================================

def exp1_kdtree_scaling(sizes=(50, 100, 200, 500, 1000, 2000),
                        n_queries: int = 500,
                        runs: int = 5) -> str:
    """
    Measures:
      - build time  O(n log n)
      - single nearest-neighbour query time  O(log n)
    Compares against naive O(n) linear scan.
    """
    print("\n=== E1: KD-Tree Scaling ===")
    rows = []

    for n in sizes:
        kd_build_times, kd_query_times, lin_query_times = [], [], []

        for run in range(runs):
            pts = random_coords(n, seed=run)

            # KD-Tree build
            t0 = time.perf_counter()
            kd = KDTree()
            kd.build(pts, list(range(n)))
            kd_build_times.append(time.perf_counter() - t0)

            # KD-Tree queries
            queries = random_coords(n_queries, seed=run + 1000)
            t0 = time.perf_counter()
            for q in queries:
                kd.nearest(q)
            kd_query_times.append((time.perf_counter() - t0) / n_queries)

            # Linear scan baseline
            t0 = time.perf_counter()
            for q in queries:
                _linear_nn(pts, q)
            lin_query_times.append((time.perf_counter() - t0) / n_queries)

        rows.append({
            "n": n,
            "kd_build_mean_ms": statistics.mean(kd_build_times) * 1000,
            "kd_build_std_ms":  statistics.stdev(kd_build_times) * 1000 if runs > 1 else 0,
            "kd_query_mean_us": statistics.mean(kd_query_times) * 1e6,
            "kd_query_std_us":  statistics.stdev(kd_query_times) * 1e6 if runs > 1 else 0,
            "lin_query_mean_us": statistics.mean(lin_query_times) * 1e6,
            "speedup": statistics.mean(lin_query_times) / statistics.mean(kd_query_times),
        })
        print(f"  n={n:5d}  kd_build={rows[-1]['kd_build_mean_ms']:.2f}ms  "
              f"kd_q={rows[-1]['kd_query_mean_us']:.2f}µs  "
              f"lin_q={rows[-1]['lin_query_mean_us']:.2f}µs  "
              f"speedup={rows[-1]['speedup']:.1f}x")

    path = os.path.join(RESULTS_DIR, "e1_kdtree_scaling.csv")
    _write_csv(path, rows)
    return path


def _linear_nn(pts, query):
    best_d, best_i = math.inf, -1
    qx, qy = query
    for i, (x, y) in enumerate(pts):
        d = (x - qx) ** 2 + (y - qy) ** 2
        if d < best_d:
            best_d, best_i = d, i
    return best_i


# ======================================================================
# Experiment 2 — Reactive latency under node insertion
# ======================================================================

def exp2_reactive_latency(sizes=(50, 100, 200, 500),
                          insert_rate: float = 0.15,
                          runs: int = 5) -> str:
    """
    Measures wall-clock latency of cheapest-insertion + 2-opt
    as new distress nodes arrive.
    """
    print("\n=== E2: Reactive Insertion Latency ===")
    rows = []

    for n in sizes:
        latencies = []
        for run in range(runs):
            coords = random_coords(n, seed=run)
            n_insert = max(1, int(n * insert_rate))
            initial = list(range(n - n_insert))
            new_nodes = list(range(n - n_insert, n))

            ctrl = AHHController(coords, initial,
                                 aco_kwargs={"n_iter": 0, "time_budget": 0})
            for node in new_nodes:
                entry = ctrl.process_event(NodeInsertEvent(node))
                latencies.append(entry.reactive_ms)

        rows.append({
            "n": n,
            "insert_rate": insert_rate,
            "mean_latency_ms": statistics.mean(latencies),
            "std_latency_ms":  statistics.stdev(latencies) if len(latencies) > 1 else 0,
            "p95_latency_ms":  _percentile(latencies, 95),
            "max_latency_ms":  max(latencies),
        })
        print(f"  n={n:5d}  mean={rows[-1]['mean_latency_ms']:.3f}ms  "
              f"p95={rows[-1]['p95_latency_ms']:.3f}ms")

    path = os.path.join(RESULTS_DIR, "e2_reactive_latency.csv")
    _write_csv(path, rows)
    return path


# ======================================================================
# Experiment 3 — Optimality gap: reactive vs ACO vs greedy-NN
# ======================================================================

def exp3_optimality_gap(sizes=(50, 100, 200),
                        aco_time: float = 3.0,
                        runs: int = 3) -> str:
    """
    Compares:
      - Greedy NN tour length
      - Reactive (NN + 2-opt) tour length
      - ACO global optimum
    Reports gap = (heuristic - ACO) / ACO * 100 (%).
    """
    print("\n=== E3: Optimality Gap ===")
    rows = []

    def dist_fn(coords):
        return lambda i, j: euclidean(coords[i], coords[j])

    for n in sizes:
        nn_gaps, react_gaps = [], []
        for run in range(runs):
            coords = random_coords(n, seed=run * 17)
            active = list(range(n))
            dist = dist_fn(coords)

            # Greedy NN
            t = Tour(coords)
            nn_len = t.build_greedy_nn(active)

            # Reactive (NN + 2-opt)
            t2 = Tour(coords)
            t2.build_greedy_nn(active)
            t2.local_2opt(k_neighbours=7, time_budget=2.0)
            react_len = t2.length()

            # ACO baseline
            aco = ACO(n_ants=20, n_iter=500, time_budget=aco_time, seed=run)
            _, aco_len, _ = aco.optimise(active, dist)

            nn_gaps.append((nn_len - aco_len) / aco_len * 100)
            react_gaps.append((react_len - aco_len) / aco_len * 100)

        rows.append({
            "n": n,
            "nn_gap_pct_mean":    statistics.mean(nn_gaps),
            "nn_gap_pct_std":     statistics.stdev(nn_gaps) if runs > 1 else 0,
            "react_gap_pct_mean": statistics.mean(react_gaps),
            "react_gap_pct_std":  statistics.stdev(react_gaps) if runs > 1 else 0,
        })
        print(f"  n={n:5d}  NN_gap={rows[-1]['nn_gap_pct_mean']:.1f}%  "
              f"React_gap={rows[-1]['react_gap_pct_mean']:.1f}%")

    path = os.path.join(RESULTS_DIR, "e3_optimality_gap.csv")
    _write_csv(path, rows)
    return path


# ======================================================================
# Experiment 4 — Scalability under increasing volatility
# ======================================================================

def exp4_volatility(n: int = 200,
                    volatility_rates=(0.05, 0.10, 0.15, 0.20, 0.30),
                    runs: int = 5) -> str:
    """
    Measures how reactive-tier tour length degrades as the
    fraction of nodes replaced (removed + inserted) increases.
    """
    print("\n=== E4: Volatility Stress Test ===")
    rows = []

    for rate in volatility_rates:
        length_ratios = []
        for run in range(runs):
            coords = random_coords(n, seed=run)
            active = list(range(n))

            ctrl = AHHController(coords, active,
                                 aco_kwargs={"n_iter": 0, "time_budget": 0})
            initial_len = ctrl.tour.length()

            n_perturb = max(1, int(n * rate))
            rng = random.Random(run + 99)

            # Remove n_perturb random nodes, then insert n_perturb new ones
            to_remove = rng.sample(active, n_perturb)
            for node in to_remove:
                ctrl.process_event(NodeRemoveEvent(node))

            # Add n_perturb previously-inactive nodes (reusing coords with noise)
            for i in range(n_perturb):
                x, y = coords[to_remove[i]]
                noisy = (x + rng.gauss(0, 2), y + rng.gauss(0, 2))
                ctrl.coords.append(noisy)
                new_idx = len(ctrl.coords) - 1
                ctrl._active.add(new_idx)
                ctrl.tour.coords = ctrl.coords
                ctrl.tour._kd.insert(noisy, new_idx)
                ctrl.tour.cheapest_insertion(new_idx)

            final_len = ctrl.tour.length()
            length_ratios.append(final_len / initial_len)

        rows.append({
            "n": n,
            "volatility_rate": rate,
            "length_ratio_mean": statistics.mean(length_ratios),
            "length_ratio_std":  statistics.stdev(length_ratios) if runs > 1 else 0,
        })
        print(f"  rate={rate:.0%}  tour_ratio={rows[-1]['length_ratio_mean']:.3f} "
              f"(±{rows[-1]['length_ratio_std']:.3f})")

    path = os.path.join(RESULTS_DIR, "e4_volatility.csv")
    _write_csv(path, rows)
    return path


# ======================================================================
# Experiment 5 — Adaptive switching benefit
# ======================================================================

def exp5_adaptive_switching(n: int = 100,
                             aco_time: float = 5.0,
                             runs: int = 3) -> str:
    """
    Compares final tour quality:
      - reactive only (no global updates)
      - reactive + ACO switching (AHH)
    """
    print("\n=== E5: Adaptive Switching Benefit ===")
    rows = []

    for run in range(runs):
        coords = random_coords(n, seed=run * 31)
        active = list(range(n))

        # Reactive only
        ctrl_r = AHHController(coords, active,
                               aco_kwargs={"n_iter": 0, "time_budget": 0})
        n_insert = max(1, int(n * 0.1))
        extra_coords = random_coords(n_insert, seed=run + 500)
        for i, pt in enumerate(extra_coords):
            ctrl_r.coords.append(pt)
            nidx = len(ctrl_r.coords) - 1
            ctrl_r._active.add(nidx)
            ctrl_r.tour.coords = ctrl_r.coords
            ctrl_r.tour._kd.insert(pt, nidx)
            ctrl_r.tour.cheapest_insertion(nidx)
        reactive_len = ctrl_r.tour.length()

        # AHH: reactive + one ACO pass + switching
        ctrl_h = AHHController(coords, active,
                               aco_kwargs={"n_ants": 20, "n_iter": 300,
                                           "time_budget": aco_time, "seed": run})
        for i, pt in enumerate(extra_coords):
            ctrl_h.coords.append(pt)
            nidx = len(ctrl_h.coords) - 1
            ctrl_h._active.add(nidx)
            ctrl_h.tour.coords = ctrl_h.coords
            ctrl_h.tour._kd.insert(pt, nidx)
            ctrl_h.tour.cheapest_insertion(nidx)
        ctrl_h.run_aco_once()
        ctrl_h._maybe_switch_to_global()
        ahh_len = ctrl_h.tour.length()

        rows.append({
            "run": run,
            "n": n + n_insert,
            "reactive_len": reactive_len,
            "ahh_len": ahh_len,
            "improvement_pct": (reactive_len - ahh_len) / reactive_len * 100,
        })
        print(f"  run={run}  reactive={reactive_len:.1f}  "
              f"AHH={ahh_len:.1f}  "
              f"Δ={rows[-1]['improvement_pct']:.1f}%")

    path = os.path.join(RESULTS_DIR, "e5_switching.csv")
    _write_csv(path, rows)
    return path


# ======================================================================
# Utilities
# ======================================================================

def _write_csv(path: str, rows: list[dict]) -> None:
    if not rows:
        return
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    print(f"  → saved {path}")


def _percentile(data: list[float], p: int) -> float:
    data = sorted(data)
    idx = (len(data) - 1) * p / 100
    lo, hi = int(idx), math.ceil(idx)
    return data[lo] + (data[hi] - data[lo]) * (idx - lo)


# ======================================================================
# Entry point
# ======================================================================

if __name__ == "__main__":
    print("Running DSA Final Project Experiments")
    print("=" * 50)

    exp1_kdtree_scaling()
    exp2_reactive_latency()
    exp3_optimality_gap()
    exp4_volatility()
    exp5_adaptive_switching()

    print("\nAll experiments complete. Results in /results/")
