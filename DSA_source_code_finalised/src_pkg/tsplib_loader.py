"""
tsplib_loader.py
----------------
Loads TSPLIB benchmark instances with known-optimal solutions.

TSPLIB is the standard academic benchmark library for TSP, maintained by
Gerhard Reinelt at the University of Heidelberg. Each instance has a
verified known-optimal tour length, allowing rigorous evaluation of any
TSP algorithm against the true optimum (not just against another heuristic).

Two access modes:
  1. parse_tsplib_file(path) — parse a standard .tsp file
  2. get_instance(name)      — load one of the embedded instances below

Embedded instances (selected for n=50 to n=150 range, EUC_2D type):

  Name       n    Optimum   Description
  ─────────  ───  ────────  ──────────────────────────────────────
  berlin52   52   7542      Locations in Berlin (Groetschel)
  eil51      51   426       Christofides & Eilon (51 city problem)
  eil76      76   538       Christofides & Eilon (76 city problem)
  eil101    101   629       Christofides & Eilon (101 city problem)
  st70       70   675       Smith & Thompson
  pr76       76   108159    Padberg & Rinaldi (n=76)

References:
  Reinelt, G. (1991). TSPLIB - A Traveling Salesman Problem Library.
  ORSA Journal on Computing, 3(4), 376-384.
  http://comopt.ifi.uni-heidelberg.de/software/TSPLIB95/
"""

from __future__ import annotations
import math
import os
from typing import Optional


# ════════════════════════════════════════════════════════════════════════════
# Parser for standard TSPLIB format files
# ════════════════════════════════════════════════════════════════════════════

def parse_tsplib_file(path: str) -> tuple[list[tuple[float, float]], dict]:
    """
    Parse a standard TSPLIB .tsp file.

    Returns (coords, metadata) where coords is a list of (x, y) tuples
    in node-id order (1-indexed in file → 0-indexed in returned list).

    Supports EUC_2D (Euclidean 2D) edge weight type only.
    """
    coords = []
    meta = {}
    with open(path) as f:
        in_node_section = False
        for line in f:
            line = line.strip()
            if not line or line == "EOF":
                continue
            if ":" in line and not in_node_section:
                key, val = [s.strip() for s in line.split(":", 1)]
                meta[key] = val
                continue
            if line == "NODE_COORD_SECTION":
                in_node_section = True
                continue
            if in_node_section:
                parts = line.split()
                if len(parts) >= 3:
                    coords.append((float(parts[1]), float(parts[2])))
    return coords, meta


# ════════════════════════════════════════════════════════════════════════════
# Embedded canonical TSPLIB instances
# ════════════════════════════════════════════════════════════════════════════

# Each entry maps name -> (known_optimum, [(x, y), ...])

INSTANCES: dict = {}

# ──────────────────────────────────────────────────────────────────────────
# berlin52 — 52 locations in Berlin (Groetschel)
# Known optimum: 7542
# Source: TSPLIB (Reinelt, 1991), original from Groetschel
# ──────────────────────────────────────────────────────────────────────────
INSTANCES["berlin52"] = (7542, [
    (565.0, 575.0), (25.0, 185.0), (345.0, 750.0), (945.0, 685.0),
    (845.0, 655.0), (880.0, 660.0), (25.0, 230.0), (525.0, 1000.0),
    (580.0, 1175.0), (650.0, 1130.0), (1605.0, 620.0), (1220.0, 580.0),
    (1465.0, 200.0), (1530.0, 5.0), (845.0, 680.0), (725.0, 370.0),
    (145.0, 665.0), (415.0, 635.0), (510.0, 875.0), (560.0, 365.0),
    (300.0, 465.0), (520.0, 585.0), (480.0, 415.0), (835.0, 625.0),
    (975.0, 580.0), (1215.0, 245.0), (1320.0, 315.0), (1250.0, 400.0),
    (660.0, 180.0), (410.0, 250.0), (420.0, 555.0), (575.0, 665.0),
    (1150.0, 1160.0), (700.0, 580.0), (685.0, 595.0), (685.0, 610.0),
    (770.0, 610.0), (795.0, 645.0), (720.0, 635.0), (760.0, 650.0),
    (475.0, 960.0), (95.0, 260.0), (875.0, 920.0), (700.0, 500.0),
    (555.0, 815.0), (830.0, 485.0), (1170.0, 65.0), (830.0, 610.0),
    (605.0, 625.0), (595.0, 360.0), (1340.0, 725.0), (1740.0, 245.0),
])

# ──────────────────────────────────────────────────────────────────────────
# eil51 — Eilon, Watson-Gandy, Christofides (1971)
# Known optimum: 426
# ──────────────────────────────────────────────────────────────────────────
INSTANCES["eil51"] = (426, [
    (37,52),(49,49),(52,64),(20,26),(40,30),(21,47),(17,63),(31,62),
    (52,33),(51,21),(42,41),(31,32),(5,25),(12,42),(36,16),(52,41),
    (27,23),(17,33),(13,13),(57,58),(62,42),(42,57),(16,57),(8,52),
    (7,38),(27,68),(30,48),(43,67),(58,48),(58,27),(37,69),(38,46),
    (46,10),(61,33),(62,63),(63,69),(32,22),(45,35),(59,15),(5,6),
    (10,17),(21,10),(5,64),(30,15),(39,10),(32,39),(25,32),(25,55),
    (48,28),(56,37),(30,40),
])

# ──────────────────────────────────────────────────────────────────────────
# eil76 — Eilon, Watson-Gandy, Christofides (1971), 76 nodes
# Known optimum: 538
# ──────────────────────────────────────────────────────────────────────────
INSTANCES["eil76"] = (538, [
    (22,22),(36,26),(21,45),(45,35),(55,20),(33,34),(50,50),(55,45),
    (26,59),(40,66),(55,65),(35,51),(62,35),(62,57),(62,24),(21,36),
    (33,44),(9,56),(62,48),(66,14),(44,13),(26,13),(11,28),(7,43),
    (17,64),(41,46),(55,34),(35,16),(52,26),(43,26),(31,76),(22,53),
    (26,29),(50,40),(55,50),(54,10),(60,15),(47,66),(30,60),(30,50),
    (12,17),(15,14),(16,19),(21,48),(50,30),(51,42),(50,15),(48,21),
    (12,38),(15,56),(29,39),(54,38),(55,57),(67,41),(10,70),(6,25),
    (65,27),(40,60),(70,64),(64,4),(36,6),(30,20),(20,30),(15,5),
    (50,70),(57,72),(45,42),(38,33),(50,4),(66,8),(59,5),(35,60),
    (27,24),(40,20),(40,37),(40,40),
])

# ──────────────────────────────────────────────────────────────────────────
# eil101 — Eilon, Watson-Gandy, Christofides (1971), 101 nodes
# Known optimum: 629
# ──────────────────────────────────────────────────────────────────────────
INSTANCES["eil101"] = (629, [
    (41,49),(35,17),(55,45),(55,20),(15,30),(25,30),(20,50),(10,43),
    (55,60),(30,60),(20,65),(50,35),(30,25),(15,10),(30,5),(10,20),
    (5,30),(20,40),(15,60),(45,65),(45,20),(45,10),(55,5),(65,35),
    (65,20),(45,30),(35,40),(41,37),(64,42),(40,60),(31,52),(35,69),
    (53,52),(65,55),(63,65),(2,60),(20,20),(5,5),(60,12),(40,25),
    (42,7),(24,12),(23,3),(11,14),(6,38),(2,48),(8,56),(13,52),
    (6,68),(47,47),(49,58),(27,43),(37,31),(57,29),(63,23),(53,12),
    (32,12),(36,26),(21,24),(17,34),(12,24),(24,58),(27,69),(15,77),
    (62,77),(49,73),(67,5),(56,39),(37,47),(37,56),(57,68),(47,16),
    (44,17),(46,13),(49,11),(49,42),(53,43),(61,52),(57,48),(56,37),
    (55,54),(15,47),(14,37),(11,31),(16,22),(4,18),(28,18),(26,52),
    (26,35),(31,67),(15,19),(22,22),(18,24),(26,27),(25,24),(22,27),
    (25,21),(19,21),(20,26),(18,18),(35,35),
])

# ──────────────────────────────────────────────────────────────────────────
# st70 — Smith & Thompson (1977)
# Known optimum: 675
# ──────────────────────────────────────────────────────────────────────────
INSTANCES["st70"] = (675, [
    (64,96),(80,39),(69,23),(72,42),(48,67),(58,43),(81,34),(79,17),
    (30,23),(42,67),(7,76),(29,51),(78,92),(64,8),(95,57),(57,91),
    (40,35),(68,40),(92,34),(62,1),(28,43),(76,73),(67,88),(93,54),
    (6,8),(87,18),(30,9),(77,13),(78,94),(55,3),(82,88),(73,28),
    (20,55),(27,43),(95,86),(67,99),(48,83),(75,81),(8,19),(20,18),
    (54,38),(63,36),(44,33),(52,18),(12,13),(25,5),(58,85),(5,67),
    (90,9),(41,76),(25,76),(37,64),(56,63),(10,55),(98,7),(16,74),
    (89,60),(48,82),(81,76),(29,60),(17,22),(5,45),(79,70),(9,100),
    (17,82),(74,67),(10,68),(48,19),(83,86),(84,94),
])


# ════════════════════════════════════════════════════════════════════════════
# Public API
# ════════════════════════════════════════════════════════════════════════════

def get_instance(name: str) -> tuple[list[tuple[float, float]], int]:
    """
    Return (coords, known_optimum) for the named instance.

    Raises KeyError if instance is not embedded.
    """
    if name not in INSTANCES:
        available = ", ".join(sorted(INSTANCES.keys()))
        raise KeyError(f"Instance '{name}' not embedded. Available: {available}")
    optimum, coords = INSTANCES[name]
    return coords, optimum


def list_instances() -> list[dict]:
    """Return metadata about all embedded instances."""
    return [
        {"name": name, "n": len(coords), "optimum": opt}
        for name, (opt, coords) in sorted(INSTANCES.items())
    ]


def euclidean_int(p1: tuple[float, float], p2: tuple[float, float]) -> int:
    """
    TSPLIB EUC_2D distance: standard rounding to nearest integer.

    This rounding is part of the TSPLIB specification — the published
    optima are computed with integer-rounded edge weights.
    """
    dx = p1[0] - p2[0]
    dy = p1[1] - p2[1]
    return round(math.sqrt(dx * dx + dy * dy))


def tour_length_int(tour: list[int],
                    coords: list[tuple[float, float]]) -> int:
    """Compute integer-rounded tour length per TSPLIB EUC_2D convention."""
    n = len(tour)
    return sum(euclidean_int(coords[tour[i]], coords[tour[(i + 1) % n]])
               for i in range(n))


def tour_length_float(tour: list[int],
                      coords: list[tuple[float, float]]) -> float:
    """Compute exact float tour length (used internally by AHH algorithms)."""
    n = len(tour)
    total = 0.0
    for i in range(n):
        x1, y1 = coords[tour[i]]
        x2, y2 = coords[tour[(i + 1) % n]]
        total += math.sqrt((x1 - x2) ** 2 + (y1 - y2) ** 2)
    return total


if __name__ == "__main__":
    print("Available TSPLIB instances:")
    print(f"{'Name':<12} {'n':>4} {'Optimum':>10}")
    print("─" * 30)
    for inst in list_instances():
        print(f"{inst['name']:<12} {inst['n']:>4} {inst['optimum']:>10}")
