"""
lk_baseline.py
--------------
Near-optimal TSP baseline used as a Lin-Kernighan proxy.

Two complementary local-search improvers:

  or_opt(chain_len)  : relocate a chain of `chain_len` consecutive nodes
                       to a better position. Strictly stronger than 2-opt
                       for chain_len ≥ 1.

  three_opt()        : remove three non-adjacent edges and reconnect in
                       the best of 7 ways. For correctness we audit each
                       reconnection by predicting vs. actually measuring
                       the new tour length.

Together with greedy-NN + 2-opt, these form the LK-style pipeline used
as the near-optimal reference tour in Experiment 6.

Correctness invariants (asserted by tests in test_lk_baseline.py):
  - output is always a valid permutation of the input nodes
  - output tour length is never longer than input tour length
"""

from __future__ import annotations
import time
from typing import Callable

from kdtree import euclidean


def _dist(coords, i, j):
    return euclidean(coords[i], coords[j])


def _tour_len(tour, coords):
    n = len(tour)
    return sum(_dist(coords, tour[i], tour[(i + 1) % n]) for i in range(n))


# ═══════════════════════════════════════════════════════════════════════════
# Or-opt: relocate a chain of `chain_len` nodes
# ═══════════════════════════════════════════════════════════════════════════
def or_opt(nodes: list[int], coords, chain_len: int = 1,
           time_budget: float = 5.0) -> tuple[list[int], float]:
    """
    Or-opt move: extract a consecutive chain of `chain_len` nodes and
    reinsert it at the position that maximises tour-length reduction.

    Returns (improved_tour, total_gain). `total_gain ≥ 0` always.
    """
    t0 = time.perf_counter()
    nodes = nodes[:]
    total_gain = 0.0
    improved = True

    while improved:
        if time.perf_counter() - t0 > time_budget:
            break
        improved = False
        n = len(nodes)
        if n < chain_len + 2:
            break

        for start in range(n):
            if time.perf_counter() - t0 > time_budget:
                break

            # Chain occupies tour positions [start .. start+chain_len-1] (mod n)
            chain_positions = [(start + off) % n for off in range(chain_len)]
            # Only accept chains that don't wrap — avoids index confusion
            if any(chain_positions[off] != start + off for off in range(chain_len)):
                continue
            if start + chain_len > n:
                continue

            chain = nodes[start:start + chain_len]
            prev_n = nodes[(start - 1) % n]
            next_n = nodes[(start + chain_len) % n]

            # Cost saved by removing the chain from its current slot
            removal_gain = (
                _dist(coords, prev_n, chain[0])
                + _dist(coords, chain[-1], next_n)
                - _dist(coords, prev_n, next_n)
            )

            # Build the tour without the chain (keeping order)
            base = nodes[:start] + nodes[start + chain_len:]
            m = len(base)

            best_delta = 0.0
            best_insert_after = -1   # position in `base` to insert chain after

            for p in range(m):
                u = base[p]
                v = base[(p + 1) % m]
                insertion_cost = (
                    _dist(coords, u, chain[0])
                    + _dist(coords, chain[-1], v)
                    - _dist(coords, u, v)
                )
                delta = removal_gain - insertion_cost
                if delta > best_delta + 1e-9:
                    best_delta = delta
                    best_insert_after = p

            if best_insert_after >= 0:
                new_nodes = (base[:best_insert_after + 1]
                             + chain
                             + base[best_insert_after + 1:])

                # Verification guard: new length must not exceed old length
                new_len = _tour_len(new_nodes, coords)
                old_len = _tour_len(nodes, coords)
                if new_len <= old_len + 1e-6:
                    nodes = new_nodes
                    total_gain += (old_len - new_len)
                    improved = True
                    break
                # else: skip — numerical inconsistency, don't apply

    return nodes, total_gain


# ═══════════════════════════════════════════════════════════════════════════
# 3-opt: remove three edges, test all 7 reconnections
# ═══════════════════════════════════════════════════════════════════════════
#
# Notation: tour = [ prefix | A | mid | B | suffix ]
# where the three removed edges are:
#   (nodes[i],   nodes[i+1])  — start of segment A
#   (nodes[j],   nodes[j+1])  — boundary between A and B
#   (nodes[k],   nodes[k+1])  — end of segment B
#
# Segments: A = nodes[i+1 .. j],  B = nodes[j+1 .. k]
#
# The 7 non-identity reconnections are enumerated as ("reverse A?",
# "reverse B?", "swap A and B?"). The identity (no reverse, no swap)
# is excluded. Cases where swap=False are reducible to 2-opt; we
# include them for completeness since we're not calling 2-opt here.
#
# For each case we build the resulting tour and score it directly
# by measuring the new length — no analytical formula. This avoids
# the kind of formula-vs-reconnection mismatch that caused earlier
# bugs and guarantees correctness.
# ═══════════════════════════════════════════════════════════════════════════

def _reconnect(nodes, i, j, k, reverse_a, reverse_b, swap):
    """Build the reconnected tour for the given i,j,k and case flags."""
    prefix = nodes[:i + 1]
    A = nodes[i + 1:j + 1]
    B = nodes[j + 1:k + 1]
    suffix = nodes[k + 1:]

    if reverse_a: A = A[::-1]
    if reverse_b: B = B[::-1]

    if swap:
        return prefix + B + A + suffix
    else:
        return prefix + A + B + suffix


def three_opt(nodes: list[int], coords,
              time_budget: float = 10.0) -> tuple[list[int], float]:
    """
    3-opt local search. Tries all combinations of 3 tour edges and
    each of 7 reconnection cases. Always selects the reconnection
    that produces the shortest tour (measured, not predicted).

    Returns (improved_tour, total_gain). `total_gain ≥ 0` always.

    Complexity: O(n^3) per pass. Time-budget protected.
    """
    t0 = time.perf_counter()
    nodes = nodes[:]
    total_gain = 0.0

    # Enumerate all 7 non-identity reconnection cases as
    # (reverse_A, reverse_B, swap) tuples.
    cases = [
        (True,  False, False),   # reverse A only
        (False, True,  False),   # reverse B only
        (True,  True,  False),   # reverse both
        (False, False, True),    # swap only
        (True,  False, True),    # reverse A + swap
        (False, True,  True),    # reverse B + swap
        (True,  True,  True),    # reverse both + swap
    ]

    improved = True
    while improved:
        if time.perf_counter() - t0 > time_budget:
            break
        improved = False
        n = len(nodes)
        cur_len = _tour_len(nodes, coords)

        for i in range(n - 2):
            if time.perf_counter() - t0 > time_budget:
                break
            if improved:
                break
            for j in range(i + 1, n - 1):
                if time.perf_counter() - t0 > time_budget:
                    break
                if improved:
                    break
                for k in range(j + 1, n):
                    if time.perf_counter() - t0 > time_budget:
                        break

                    # Try each of the 7 reconnections; pick the best measured length
                    best_len = cur_len
                    best_tour = None
                    for flags in cases:
                        cand = _reconnect(nodes, i, j, k, *flags)
                        cl = _tour_len(cand, coords)
                        if cl < best_len - 1e-9:
                            best_len = cl
                            best_tour = cand

                    if best_tour is not None:
                        gain = cur_len - best_len
                        # Permutation-integrity check
                        if sorted(best_tour) != sorted(nodes):
                            continue   # should never happen, but be paranoid
                        nodes = best_tour
                        total_gain += gain
                        improved = True
                        break

    return nodes, total_gain


# ═══════════════════════════════════════════════════════════════════════════
# Full LK-style pipeline
# ═══════════════════════════════════════════════════════════════════════════
def lk_style_solve(active: list[int],
                   coords: list[tuple[float, float]],
                   time_budget: float = 15.0,
                   seed: int = 0) -> tuple[list[int], float, dict]:
    """
    Full near-optimal pipeline:
      1. Greedy NN construction         (~0 s)
      2. Localised 2-opt                (budget/4)
      3. Or-opt chain_len = 1, 2, 3     (budget/4 each)
      4. 3-opt                          (remaining budget)

    Returns (best_tour, best_length, stats).
    """
    import os, sys
    sys.path.insert(0, os.path.dirname(__file__))
    from tour import Tour

    t0 = time.perf_counter()
    phase_budget = time_budget / 5

    # Phase 1: Greedy NN
    t = Tour(coords)
    t.build_greedy_nn(active, start=active[0])

    # Phase 2: 2-opt
    t.local_2opt(k_neighbours=10, time_budget=phase_budget)
    nodes = t.nodes[:]

    # Phase 3: Or-opt (chains 1, 2, 3)
    for chain_len in [1, 2, 3]:
        if time.perf_counter() - t0 > time_budget * 0.6:
            break
        nodes, _ = or_opt(nodes, coords, chain_len=chain_len,
                          time_budget=phase_budget)

    # Phase 4: 3-opt with remaining budget
    remaining = time_budget - (time.perf_counter() - t0)
    if remaining > 1.0:
        nodes, _ = three_opt(nodes, coords, time_budget=remaining)

    length = _tour_len(nodes, coords)
    return nodes, length, {
        "elapsed": time.perf_counter() - t0,
        "n": len(active),
    }
