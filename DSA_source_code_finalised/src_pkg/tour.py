"""
tour.py
-------
Tour data structure + reactive heuristics:
  - Greedy Nearest-Neighbour construction         O(n log n)
  - Cheapest-Insertion for new nodes              O(k log n)
  - Localised 2-opt (k-NN restricted subgraph)   O(k·n) per pass
"""

from __future__ import annotations
import math
import time
from typing import Callable

from kdtree import KDTree, euclidean
from union_find import UnionFind


def tour_length(tour: list[int], dist: Callable[[int, int], float]) -> float:
    n = len(tour)
    return sum(dist(tour[i], tour[(i + 1) % n]) for i in range(n))


class Tour:
    """
    Circular tour stored as an ordered list of node indices.
    Maintains a KD-Tree for spatial queries and a Union-Find
    for O(α(n)) connectivity checks.
    """

    def __init__(self, coords: list[tuple[float, float]]):
        self.coords = coords
        self.nodes: list[int] = []
        self._kd = KDTree()
        self._uf = UnionFind(len(coords))

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------
    def build_greedy_nn(self, active: list[int],
                        start: int | None = None) -> float:
        """Greedy Nearest-Neighbour tour. Returns tour length. O(n log n)."""
        if not active:
            self.nodes = []
            return 0.0

        pts = [self.coords[i] for i in active]
        self._kd.build(pts, active)

        start = start if start is not None else active[0]
        visited = {start}
        self.nodes = [start]
        current = start

        for _ in range(len(active) - 1):
            nxt, _ = self._kd.nearest(self.coords[current], exclude=visited)
            visited.add(nxt)
            self.nodes.append(nxt)
            current = nxt

        self._uf = UnionFind(len(self.coords))
        self._uf.load_tour(self.nodes)
        return tour_length(self.nodes, self._dist)

    # ------------------------------------------------------------------
    # Dynamic insertion
    # ------------------------------------------------------------------
    def cheapest_insertion(self, new_node: int) -> tuple[int, float]:
        """
        Insert new_node at the cheapest position.
        Uses KD-Tree to restrict search to k nearest neighbours.
        O(k log n).
        """
        if not self.nodes:
            self.nodes = [new_node]
            self._kd.insert(self.coords[new_node], new_node)
            self._uf = UnionFind(len(self.coords))
            self._uf.load_tour(self.nodes)
            return 0, 0.0

        k = min(10, len(self.nodes))
        query = self.coords[new_node]
        candidates = self._kd.k_nearest(query, k)

        # Build position lookup
        pos_of = {node: i for i, node in enumerate(self.nodes)}

        best_delta = math.inf
        best_pos = 1
        n = len(self.nodes)

        for nbr_idx, _ in candidates:
            if nbr_idx not in pos_of:
                continue
            pos = pos_of[nbr_idx]
            nxt_pos = (pos + 1) % n
            u = self.nodes[pos]
            v = self.nodes[nxt_pos]
            delta = (self._dist(u, new_node)
                     + self._dist(new_node, v)
                     - self._dist(u, v))
            if delta < best_delta:
                best_delta = delta
                best_pos = nxt_pos

        self.nodes.insert(best_pos, new_node)
        self._kd.insert(self.coords[new_node], new_node)
        self._uf = UnionFind(len(self.coords))
        self._uf.load_tour(self.nodes)
        return best_pos, best_delta

    # ------------------------------------------------------------------
    # Dynamic removal
    # ------------------------------------------------------------------
    def remove_node(self, node: int) -> float:
        """Remove node from tour; reconnect its neighbours. O(n)."""
        if node not in self.nodes:
            return 0.0
        pos = self.nodes.index(node)
        n = len(self.nodes)
        prev_n = self.nodes[(pos - 1) % n]
        next_n = self.nodes[(pos + 1) % n]
        delta = (self._dist(prev_n, next_n)
                 - self._dist(prev_n, node)
                 - self._dist(node, next_n))
        self.nodes.remove(node)
        self._kd.delete(node)
        self._uf = UnionFind(len(self.coords))
        if self.nodes:
            self._uf.load_tour(self.nodes)
        return delta

    # ------------------------------------------------------------------
    # Localised 2-opt  (CORRECTED)
    # ------------------------------------------------------------------
    def local_2opt(self, k_neighbours: int = 7,
                   max_iter: int = 50,
                   time_budget: float = 0.5) -> float:
        """
        Restricted 2-opt search.

        Correctness: standard 2-opt removes edges (a,b) and (c,d) and
        reconnects as (a,c) and (b,d), reversing segment nodes[i+1..j].
        Requires i < j (no wrap-around).

        After each improving swap the position-lookup dict is stale,
        so we break BOTH the inner and outer loops and let the outer
        while-loop restart with a fresh pos_of.  Skipping the double-
        break is a classic 2-opt bug that corrupts the tour.

        Returns total improvement (positive = shorter tour).
        """
        t0 = time.perf_counter()
        n = len(self.nodes)
        if n < 4:
            return 0.0

        improvement_total = 0.0
        improved = True
        iters = 0

        while improved and iters < max_iter:
            if time.perf_counter() - t0 > time_budget:
                break
            improved = False
            iters += 1

            # Rebuild position lookup at the start of each pass O(n)
            pos_of = {node: idx for idx, node in enumerate(self.nodes)}
            swap_found = False

            for i in range(n - 1):
                if time.perf_counter() - t0 > time_budget:
                    break

                a = self.nodes[i]
                b = self.nodes[i + 1]
                ab_dist = self._dist(a, b)

                neighbours = self._kd.k_nearest(self.coords[a], k_neighbours)

                for c_idx, ac_dist in neighbours:
                    if c_idx == a or c_idx == b:
                        continue
                    if c_idx not in pos_of:
                        continue
                    j = pos_of[c_idx]
                    if j <= i + 1:
                        continue

                    c = self.nodes[j]
                    d = self.nodes[(j + 1) % n]

                    gain = (ab_dist + self._dist(c, d)
                            - ac_dist - self._dist(b, d))

                    if gain > 1e-9:
                        # Reverse segment [i+1 .. j]
                        self.nodes[i + 1:j + 1] = self.nodes[i + 1:j + 1][::-1]
                        improvement_total += gain
                        improved = True
                        swap_found = True
                        break   # break inner loop

                if swap_found:
                    break       # break outer loop → restart while with fresh pos_of

        self._uf = UnionFind(len(self.coords))
        if self.nodes:
            self._uf.load_tour(self.nodes)
        return improvement_total

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def _dist(self, i: int, j: int) -> float:
        return euclidean(self.coords[i], self.coords[j])

    def length(self) -> float:
        return tour_length(self.nodes, self._dist)

    def is_valid(self) -> bool:
        if not self.nodes:
            return True
        return (len(set(self.nodes)) == len(self.nodes)
                and self._uf.tour_is_connected(self.nodes))

    def __repr__(self) -> str:
        return f"Tour(n={len(self.nodes)}, length={self.length():.2f})"
