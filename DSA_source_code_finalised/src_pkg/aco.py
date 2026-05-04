"""
aco.py
------
Ant Colony Optimisation (ACO) — global optimisation tier of the AHH.

Runs in a background thread / periodic call; the AHH controller
decides whether to swap the active tour based on the Optimality Gap.

Uses the MAX-MIN Ant System (MMAS) variant for better convergence.
"""

from __future__ import annotations
import math
import random
import time
from typing import Callable


def _tour_length(tour: list[int],
                 dist: Callable[[int, int], float]) -> float:
    n = len(tour)
    return sum(dist(tour[i], tour[(i + 1) % n]) for i in range(n))


class ACO:
    """
    MAX-MIN Ant System for TSP.

    Parameters
    ----------
    n_ants      : number of ants per iteration
    alpha       : pheromone exponent
    beta        : heuristic (1/dist) exponent
    rho         : evaporation rate  (0 < rho < 1)
    n_iter      : maximum iterations
    time_budget : wall-clock seconds; stops early if exceeded
    """

    def __init__(self,
                 alpha: float = 1.0,
                 beta: float = 3.0,
                 rho: float = 0.1,
                 n_ants: int = 20,
                 n_iter: int = 200,
                 time_budget: float = 5.0,
                 seed: int | None = None):
        self.alpha = alpha
        self.beta = beta
        self.rho = rho
        self.n_ants = n_ants
        self.n_iter = n_iter
        self.time_budget = time_budget
        self.rng = random.Random(seed)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def optimise(self,
                 nodes: list[int],
                 dist: Callable[[int, int], float],
                 init_tour: list[int] | None = None
                 ) -> tuple[list[int], float, dict]:
        """
        Run ACO on `nodes`.

        Returns (best_tour, best_length, stats_dict).
        stats_dict contains per-iteration best lengths for plotting.
        """
        n = len(nodes)
        if n <= 3:
            return nodes[:], _tour_length(nodes, dist), {"history": []}

        # Map node indices to 0..n-1 locally
        idx_map = {node: i for i, node in enumerate(nodes)}
        rev_map = {i: node for node, i in idx_map.items()}

        def local_dist(i, j):
            return dist(rev_map[i], rev_map[j])

        # Pheromone matrix (MMAS: bounded between tau_min and tau_max)
        init_len = (_tour_length(init_tour, dist)
                    if init_tour else _greedy_nn_length(n, local_dist))
        tau_max = 1.0 / (self.rho * init_len)
        tau_min = tau_max / (2 * n)
        tau = [[tau_max] * n for _ in range(n)]

        # Heuristic matrix η = 1/dist
        eta = [[0.0] * n for _ in range(n)]
        for i in range(n):
            for j in range(n):
                if i != j:
                    d = local_dist(i, j)
                    eta[i][j] = 1.0 / d if d > 0 else 1e9

        best_tour_local = list(range(n))
        best_len = _tour_length(best_tour_local, local_dist)

        # Seed with provided initial tour if given
        if init_tour:
            mapped = [idx_map[v] for v in init_tour if v in idx_map]
            if len(mapped) == n:
                l = _tour_length(mapped, local_dist)
                if l < best_len:
                    best_tour_local, best_len = mapped, l

        history = []
        t0 = time.perf_counter()

        for iteration in range(self.n_iter):
            if time.perf_counter() - t0 > self.time_budget:
                break

            all_tours, all_lens = [], []

            for _ in range(self.n_ants):
                tour = self._construct_tour(n, tau, eta)
                length = _tour_length(tour, local_dist)
                all_tours.append(tour)
                all_lens.append(length)

                if length < best_len:
                    best_len = length
                    best_tour_local = tour[:]

            # Evaporate
            for i in range(n):
                for j in range(n):
                    tau[i][j] *= (1 - self.rho)

            # Deposit: only best-so-far ant deposits (MMAS)
            deposit = 1.0 / best_len
            t = best_tour_local
            for k in range(n):
                i, j = t[k], t[(k + 1) % n]
                tau[i][j] = min(tau_max, tau[i][j] + deposit)
                tau[j][i] = tau[i][j]

            # Clamp
            for i in range(n):
                for j in range(n):
                    tau[i][j] = max(tau_min, min(tau_max, tau[i][j]))

            history.append(best_len)

        best_tour = [rev_map[i] for i in best_tour_local]
        return best_tour, best_len, {"history": history,
                                     "iterations": len(history),
                                     "elapsed": time.perf_counter() - t0}

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------
    def _construct_tour(self, n: int, tau, eta) -> list[int]:
        start = self.rng.randint(0, n - 1)
        visited = [False] * n
        visited[start] = True
        tour = [start]
        current = start

        for _ in range(n - 1):
            probs = []
            total = 0.0
            for j in range(n):
                if not visited[j]:
                    p = (tau[current][j] ** self.alpha) * (eta[current][j] ** self.beta)
                    probs.append((j, p))
                    total += p

            if total == 0:
                # Fallback: pick random unvisited
                unvisited = [j for j in range(n) if not visited[j]]
                nxt = self.rng.choice(unvisited)
            else:
                r = self.rng.random() * total
                cumulative = 0.0
                nxt = probs[-1][0]
                for j, p in probs:
                    cumulative += p
                    if cumulative >= r:
                        nxt = j
                        break

            visited[nxt] = True
            tour.append(nxt)
            current = nxt

        return tour


def _greedy_nn_length(n: int, dist: Callable[[int, int], float]) -> float:
    """Quick greedy NN length estimate for pheromone initialisation."""
    visited = {0}
    current = 0
    length = 0.0
    for _ in range(n - 1):
        best_d, best_j = math.inf, -1
        for j in range(n):
            if j not in visited:
                d = dist(current, j)
                if d < best_d:
                    best_d, best_j = d, j
        length += best_d
        visited.add(best_j)
        current = best_j
    length += dist(current, 0)
    return length
