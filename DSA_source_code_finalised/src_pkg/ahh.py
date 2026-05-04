"""
ahh.py
------
Adaptive Hybrid Heuristic (AHH) Controller.

Orchestrates the trigger-response architecture:

  Trigger                     Response
  ──────────────────────────  ──────────────────────────────────────────
  New distress node arrives   Cheapest Insertion + localised 2-opt
  No-fly zone severs edge     Union-Find integrity check → repair / reroute
  Timer fires (global)        ACO global refinement in background

  Adaptive switching: the AHH only pushes a global solution when
    Δ = (active_length - global_length) / active_length  >  SWITCH_THRESHOLD
  to prevent "thrashing" in volatile environments.
"""

from __future__ import annotations
import time
import math
import random
import threading
from dataclasses import dataclass, field
from typing import Optional

from kdtree import euclidean
from tour import Tour, tour_length
from union_find import UnionFind
from aco import ACO


# ------------------------------------------------------------------
# Configuration
# ------------------------------------------------------------------
SWITCH_THRESHOLD = 0.02   # 2% improvement before accepting global update
ACO_INTERVAL    = 10.0    # seconds between global ACO runs
K_2OPT          = 7       # neighbourhood size for localised 2-opt
TIME_BUDGET_2OPT= 0.4     # max seconds for reactive 2-opt patch


# ------------------------------------------------------------------
# Event types
# ------------------------------------------------------------------
@dataclass
class NodeInsertEvent:
    node_idx: int
    timestamp: float = field(default_factory=time.perf_counter)

@dataclass
class NodeRemoveEvent:
    node_idx: int
    timestamp: float = field(default_factory=time.perf_counter)

@dataclass
class EdgeRemoveEvent:
    u: int
    v: int
    timestamp: float = field(default_factory=time.perf_counter)

@dataclass
class EdgeWeightEvent:
    u: int
    v: int
    new_weight: float
    timestamp: float = field(default_factory=time.perf_counter)


# ------------------------------------------------------------------
# Performance log entry
# ------------------------------------------------------------------
@dataclass
class LogEntry:
    timestamp: float
    event_type: str
    tour_length_before: float
    tour_length_after: float
    reactive_ms: float
    optimality_gap: Optional[float]   # vs ACO best if available
    switched_to_global: bool = False


# ------------------------------------------------------------------
# AHH Controller
# ------------------------------------------------------------------
class AHHController:
    """
    Main controller.  Call `process_event()` for each dynamic event.
    Call `start_background_aco()` to launch periodic global refinement.
    """

    def __init__(self,
                 coords: list[tuple[float, float]],
                 initial_active: list[int],
                 aco_kwargs: dict | None = None,
                 seed: int = 42):
        self.coords = coords
        self.rng = random.Random(seed)

        # Active tour (reactive tier manages this directly)
        self.tour = Tour(coords)
        self.tour.build_greedy_nn(initial_active)

        # Union-Find over *all possible* nodes
        self.uf = UnionFind(len(coords))
        self.uf.load_tour(self.tour.nodes)

        # Best known global solution (updated by ACO)
        self._global_best: list[int] = self.tour.nodes[:]
        self._global_best_len: float = self.tour.length()

        # ACO engine
        aco_kwargs = aco_kwargs or {}
        self._aco = ACO(**aco_kwargs)

        # Performance log
        self.log: list[LogEntry] = []

        # Background ACO state
        self._aco_thread: Optional[threading.Thread] = None
        self._aco_lock = threading.Lock()
        self._stop_flag = threading.Event()

        # Active node set
        self._active: set[int] = set(initial_active)

    # ------------------------------------------------------------------
    # Event processing — reactive tier
    # ------------------------------------------------------------------
    def process_event(self, event) -> LogEntry:
        t0 = time.perf_counter()
        len_before = self.tour.length()

        if isinstance(event, NodeInsertEvent):
            entry = self._handle_insert(event, t0, len_before)
        elif isinstance(event, NodeRemoveEvent):
            entry = self._handle_remove(event, t0, len_before)
        elif isinstance(event, EdgeRemoveEvent):
            entry = self._handle_edge_remove(event, t0, len_before)
        elif isinstance(event, EdgeWeightEvent):
            entry = self._handle_weight_change(event, t0, len_before)
        else:
            raise ValueError(f"Unknown event type: {type(event)}")

        self.log.append(entry)
        return entry

    def _handle_insert(self, event: NodeInsertEvent, t0, len_before) -> LogEntry:
        self._active.add(event.node_idx)

        # 1. Cheapest insertion using KD-Tree
        _, delta = self.tour.cheapest_insertion(event.node_idx)

        # 2. Localised 2-opt patch
        self.tour.local_2opt(k_neighbours=K_2OPT, time_budget=TIME_BUDGET_2OPT)

        len_after = self.tour.length()
        reactive_ms = (time.perf_counter() - t0) * 1000

        # 3. Adaptive switching: accept global if gap exceeds threshold
        switched = self._maybe_switch_to_global()

        gap = self._optimality_gap()
        return LogEntry(
            timestamp=t0,
            event_type="insert",
            tour_length_before=len_before,
            tour_length_after=self.tour.length(),
            reactive_ms=reactive_ms,
            optimality_gap=gap,
            switched_to_global=switched,
        )

    def _handle_remove(self, event: NodeRemoveEvent, t0, len_before) -> LogEntry:
        self._active.discard(event.node_idx)
        self.tour.remove_node(event.node_idx)
        self.tour.local_2opt(k_neighbours=K_2OPT, time_budget=TIME_BUDGET_2OPT)

        reactive_ms = (time.perf_counter() - t0) * 1000
        switched = self._maybe_switch_to_global()
        return LogEntry(
            timestamp=t0,
            event_type="remove",
            tour_length_before=len_before,
            tour_length_after=self.tour.length(),
            reactive_ms=reactive_ms,
            optimality_gap=self._optimality_gap(),
            switched_to_global=switched,
        )

    def _handle_edge_remove(self, event: EdgeRemoveEvent, t0, len_before) -> LogEntry:
        """No-fly zone severs an edge — verify connectivity, reroute if needed."""
        self.uf.remove_edge(event.u, event.v)

        if not self.uf.connected(event.u, event.v):
            # Tour is broken: find an alternative path
            # Simple repair: remove one endpoint, re-insert it
            self.tour.remove_node(event.v)
            self.tour.cheapest_insertion(event.v)

        self.tour.local_2opt(k_neighbours=K_2OPT, time_budget=TIME_BUDGET_2OPT)
        reactive_ms = (time.perf_counter() - t0) * 1000
        switched = self._maybe_switch_to_global()
        return LogEntry(
            timestamp=t0,
            event_type="edge_remove",
            tour_length_before=len_before,
            tour_length_after=self.tour.length(),
            reactive_ms=reactive_ms,
            optimality_gap=self._optimality_gap(),
            switched_to_global=switched,
        )

    def _handle_weight_change(self, event: EdgeWeightEvent, t0, len_before) -> LogEntry:
        """Edge weight changed (e.g. wind/debris) — just re-run local 2-opt."""
        self.tour.local_2opt(k_neighbours=K_2OPT, time_budget=TIME_BUDGET_2OPT)
        reactive_ms = (time.perf_counter() - t0) * 1000
        switched = self._maybe_switch_to_global()
        return LogEntry(
            timestamp=t0,
            event_type="weight_change",
            tour_length_before=len_before,
            tour_length_after=self.tour.length(),
            reactive_ms=reactive_ms,
            optimality_gap=self._optimality_gap(),
            switched_to_global=switched,
        )

    # ------------------------------------------------------------------
    # Adaptive switching
    # ------------------------------------------------------------------
    def _optimality_gap(self) -> Optional[float]:
        active_len = self.tour.length()
        if active_len <= 0:
            return None
        return (active_len - self._global_best_len) / active_len

    def _maybe_switch_to_global(self) -> bool:
        """
        Accept the global best tour if it is SWITCH_THRESHOLD better
        than the current reactive tour AND is still valid for the
        current active node set.
        """
        with self._aco_lock:
            global_nodes = set(self._global_best)
        if global_nodes != self._active:
            return False   # global solution is stale (different node set)
        gap = self._optimality_gap()
        if gap is not None and gap > SWITCH_THRESHOLD:
            with self._aco_lock:
                self.tour.nodes = self._global_best[:]
            return True
        return False

    # ------------------------------------------------------------------
    # Background ACO (global optimisation tier)
    # ------------------------------------------------------------------
    def run_aco_once(self) -> tuple[list[int], float]:
        """Run one ACO pass on the current active set (blocking)."""
        nodes = list(self._active)
        dist = lambda i, j: euclidean(self.coords[i], self.coords[j])
        best_tour, best_len, _ = self._aco.optimise(
            nodes, dist, init_tour=self.tour.nodes[:])
        with self._aco_lock:
            if best_len < self._global_best_len:
                self._global_best = best_tour
                self._global_best_len = best_len
        return best_tour, best_len

    def start_background_aco(self) -> None:
        """Launch periodic ACO in a daemon thread."""
        self._stop_flag.clear()

        def _loop():
            while not self._stop_flag.is_set():
                self.run_aco_once()
                self._stop_flag.wait(timeout=ACO_INTERVAL)

        self._aco_thread = threading.Thread(target=_loop, daemon=True)
        self._aco_thread.start()

    def stop_background_aco(self) -> None:
        self._stop_flag.set()
        if self._aco_thread:
            self._aco_thread.join(timeout=2)

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    def summary(self) -> dict:
        if not self.log:
            return {}
        latencies = [e.reactive_ms for e in self.log]
        gaps = [e.optimality_gap for e in self.log if e.optimality_gap is not None]
        return {
            "events_processed": len(self.log),
            "final_tour_length": self.tour.length(),
            "global_best_length": self._global_best_len,
            "mean_reactive_ms": sum(latencies) / len(latencies),
            "max_reactive_ms": max(latencies),
            "mean_optimality_gap": sum(gaps) / len(gaps) if gaps else None,
            "switches_to_global": sum(e.switched_to_global for e in self.log),
        }
