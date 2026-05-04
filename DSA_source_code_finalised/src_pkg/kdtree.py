"""
kdtree.py
---------
2D KD-Tree for O(log n) nearest-neighbour queries.

Used by the AHH controller to find the cheapest insertion point
when a new distress node arrives mid-route, without rebuilding
an O(n^2) distance matrix.
"""

from __future__ import annotations
import math
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class KDNode:
    point: tuple[float, float]   # (x, y) / (lat, lon)
    idx: int                     # index into the master node list
    left: Optional["KDNode"] = field(default=None, repr=False)
    right: Optional["KDNode"] = field(default=None, repr=False)


class KDTree:
    """
    Balanced 2-D KD-Tree supporting:
      - build  : O(n log n)
      - nearest: O(log n) average, O(n) worst
      - insert : O(log n) average  (unbalanced insertion)
      - delete : O(log n) average  (lazy-mark + optional rebuild)

    Points are (x, y) tuples; idx identifies the node in the tour.
    """

    def __init__(self):
        self.root: Optional[KDNode] = None
        self._deleted: set[int] = set()   # lazy deletion set
        self._size: int = 0

    # ------------------------------------------------------------------
    # Build
    # ------------------------------------------------------------------
    def build(self, points: list[tuple[float, float]], indices: list[int]) -> None:
        """Build a balanced tree from a list of points. O(n log n)."""
        self._deleted.clear()
        self._size = len(points)
        items = list(zip(points, indices))
        self.root = self._build(items, depth=0)

    def _build(self, items, depth: int) -> Optional[KDNode]:
        if not items:
            return None
        axis = depth % 2
        items.sort(key=lambda t: t[0][axis])
        mid = len(items) // 2
        pt, idx = items[mid]
        node = KDNode(point=pt, idx=idx)
        node.left = self._build(items[:mid], depth + 1)
        node.right = self._build(items[mid + 1:], depth + 1)
        return node

    # ------------------------------------------------------------------
    # Insert
    # ------------------------------------------------------------------
    def insert(self, point: tuple[float, float], idx: int) -> None:
        """Insert a new point. O(log n) amortised (unbalanced)."""
        self.root = self._insert(self.root, point, idx, depth=0)
        self._size += 1

    def _insert(self, node: Optional[KDNode], point, idx, depth) -> KDNode:
        if node is None:
            return KDNode(point=point, idx=idx)
        axis = depth % 2
        if point[axis] < node.point[axis]:
            node.left = self._insert(node.left, point, idx, depth + 1)
        else:
            node.right = self._insert(node.right, point, idx, depth + 1)
        return node

    # ------------------------------------------------------------------
    # Delete (lazy)
    # ------------------------------------------------------------------
    def delete(self, idx: int) -> None:
        """Mark a node as deleted. Rebuild if load-factor drops below 50%."""
        self._deleted.add(idx)
        if len(self._deleted) > self._size // 2:
            self._rebuild()

    def _rebuild(self) -> None:
        pts, idxs = [], []
        self._collect(self.root, pts, idxs)
        self._deleted.clear()
        self._size = len(pts)
        self.root = self._build(list(zip(pts, idxs)), depth=0)

    def _collect(self, node, pts, idxs):
        if node is None:
            return
        if node.idx not in self._deleted:
            pts.append(node.point)
            idxs.append(node.idx)
        self._collect(node.left, pts, idxs)
        self._collect(node.right, pts, idxs)

    # ------------------------------------------------------------------
    # Nearest-neighbour search
    # ------------------------------------------------------------------
    def nearest(self, query: tuple[float, float],
                exclude: set[int] | None = None) -> tuple[int, float]:
        """
        Return (idx, dist) of the closest non-deleted, non-excluded point.
        O(log n) average.
        """
        exclude = exclude or set()
        best = [None, math.inf]   # [idx, dist^2]
        self._nearest(self.root, query, depth=0, best=best,
                      skip=self._deleted | exclude)
        if best[0] is None:
            raise ValueError("KD-Tree is empty or all points excluded.")
        return best[0], math.sqrt(best[1])

    def _nearest(self, node, query, depth, best, skip):
        if node is None:
            return
        if node.idx not in skip:
            d2 = _dist2(node.point, query)
            if d2 < best[1]:
                best[0] = node.idx
                best[1] = d2

        axis = depth % 2
        diff = query[axis] - node.point[axis]
        close, away = (node.left, node.right) if diff < 0 else (node.right, node.left)

        self._nearest(close, query, depth + 1, best, skip)
        if diff * diff < best[1]:          # might find something better on far side
            self._nearest(away, query, depth + 1, best, skip)

    # ------------------------------------------------------------------
    # k-nearest neighbours
    # ------------------------------------------------------------------
    def k_nearest(self, query: tuple[float, float], k: int,
                  exclude: set[int] | None = None) -> list[tuple[int, float]]:
        """Return list of (idx, dist) for k closest points."""
        import heapq
        exclude = exclude or set()
        skip = self._deleted | exclude
        heap: list[tuple[float, int]] = []   # max-heap via negation

        def _search(node, depth):
            if node is None:
                return
            if node.idx not in skip:
                d2 = _dist2(node.point, query)
                if len(heap) < k:
                    heapq.heappush(heap, (-d2, node.idx))
                elif d2 < -heap[0][0]:
                    heapq.heapreplace(heap, (-d2, node.idx))

            axis = depth % 2
            diff = query[axis] - node.point[axis]
            close, away = (node.left, node.right) if diff < 0 else (node.right, node.left)
            _search(close, depth + 1)
            if len(heap) < k or diff * diff < -heap[0][0]:
                _search(away, depth + 1)

        _search(self.root, 0)
        return sorted([(idx, math.sqrt(-neg_d2)) for neg_d2, idx in heap],
                      key=lambda t: t[1])


# ------------------------------------------------------------------
# Utility
# ------------------------------------------------------------------
def _dist2(a: tuple[float, float], b: tuple[float, float]) -> float:
    return (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2


def euclidean(a: tuple[float, float], b: tuple[float, float]) -> float:
    return math.sqrt(_dist2(a, b))
