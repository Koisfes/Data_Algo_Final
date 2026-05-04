"""
union_find.py
-------------
Disjoint-Set (Union-Find) with path compression and union-by-rank.

Used by the AHH controller to verify tour connectivity in O(α(n))
after no-fly zones sever edges.  If two nodes fall in different
components the reactive tier must reroute before dispatching the drone.
"""

from __future__ import annotations


class UnionFind:
    """
    Standard DSU with:
      - path compression  → O(α(n)) find
      - union by rank     → O(α(n)) union

    Additionally tracks edge presence so we can:
      - add_edge   : register a valid tour edge
      - remove_edge: mark an edge severed (no-fly zone)
      - connected  : check if two nodes share a component
    """

    def __init__(self, n: int):
        self.parent: list[int] = list(range(n))
        self.rank: list[int] = [0] * n
        self.n = n
        # Adjacency set for quick edge removal / presence checks
        self._edges: set[frozenset] = set()

    # ------------------------------------------------------------------
    # Core DSU
    # ------------------------------------------------------------------
    def find(self, x: int) -> int:
        """Path-compressed find. O(α(n)) amortised."""
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]   # path splitting
            x = self.parent[x]
        return x

    def union(self, x: int, y: int) -> bool:
        """
        Merge the sets containing x and y.
        Returns True if they were in different components (merge happened).
        """
        rx, ry = self.find(x), self.find(y)
        if rx == ry:
            return False
        if self.rank[rx] < self.rank[ry]:
            rx, ry = ry, rx
        self.parent[ry] = rx
        if self.rank[rx] == self.rank[ry]:
            self.rank[rx] += 1
        return True

    def connected(self, x: int, y: int) -> bool:
        return self.find(x) == self.find(y)

    def num_components(self) -> int:
        return sum(1 for i in range(self.n) if self.find(i) == i)

    # ------------------------------------------------------------------
    # Edge tracking (for tour integrity)
    # ------------------------------------------------------------------
    def add_edge(self, u: int, v: int) -> None:
        """Register edge (u,v) as active and union the two nodes."""
        self._edges.add(frozenset((u, v)))
        self.union(u, v)

    def remove_edge(self, u: int, v: int) -> None:
        """
        Remove edge (u,v).  Because DSU does not support split,
        we rebuild from remaining edges.  Called rarely (no-fly events).
        """
        key = frozenset((u, v))
        if key not in self._edges:
            return
        self._edges.discard(key)
        self._rebuild()

    def has_edge(self, u: int, v: int) -> bool:
        return frozenset((u, v)) in self._edges

    def _rebuild(self) -> None:
        """Reset and replay all remaining edges."""
        self.parent = list(range(self.n))
        self.rank = [0] * self.n
        for edge in self._edges:
            u, v = tuple(edge)
            self.union(u, v)

    # ------------------------------------------------------------------
    # Tour-level helpers
    # ------------------------------------------------------------------
    def load_tour(self, tour: list[int]) -> None:
        """
        Initialise DSU from a complete tour (circular).
        Replaces any previously registered edges.
        """
        self._edges.clear()
        self.parent = list(range(self.n))
        self.rank = [0] * self.n
        for i in range(len(tour)):
            u, v = tour[i], tour[(i + 1) % len(tour)]
            self.add_edge(u, v)

    def tour_is_connected(self, tour: list[int]) -> bool:
        """Return True iff all nodes in tour are in the same component."""
        if len(tour) < 2:
            return True
        root = self.find(tour[0])
        return all(self.find(n) == root for n in tour[1:])
