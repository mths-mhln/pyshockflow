"""Settings of the grid convergence study, shared by run_grid_study.py and make_grid_latex.py.

Every case of Chapter 5 (chapter_5/cases.py) is run on three uniform meshes with its chapter-5
configuration, of which only the number of nodes, the convergence check, MAX_TIME and the results
folder change. The levels have a refinement ratio of at least 1.5 (Celik et al. 2008 ask for more
than 1.3) and contain the mesh of the chapter-5 run where the cost allows it.

The convergence check is the change per acoustic transit (docs: model.rst), which asks the same of
every mesh, so that the iteration error does not differ between the levels of a case. It must stay
below TOLERANCE for PATIENCE transits. Whether the tolerance is strict enough is shown per run
afterwards: make_grid_latex.py compares the result with the state at which a check ten times looser
(LOOSE_FACTOR) would have stopped the same run.
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "chapter_5"))

from cases import BASE, CASES  # noqa: E402

LEVELS = {  # nodes of the three meshes per set of cases, coarse to fine
    "Lettieri": (200, 400, 600),
    "Petruccelli": (300, 600, 1200),
    "Berana": (300, 600, 1200),
    "Nakagawa": (200, 400, 800),
    "Zhu and Elbel": (200, 400, 600),
    "Moby Dick": (200, 400, 600),
}
TOLERANCE = 1e-5     # change per acoustic transit
PATIENCE = 1.0       # transits for which the change must stay below TOLERANCE
LOOSE_FACTOR = 10.0  # the looser check against which the iteration error is shown

# For the budget and the order of the runs only, not for the results: the acoustic transit time
# t_ac (ms) and the iterations per transit per node at 1001 nodes (n_ac / 1001) of the chapter-5
# runs of 2026-12-17, the transits a run needs to reach TOLERANCE (extrapolated from the decay of
# those runs), and the cap: MAX_TIME = CAP_TRANSITS * t_ac, after which an unconverged run stops.
#                 t_ac   n_ac/node  transits  cap
_BUDGET = {
    "L1_smooth":   (0.447, 4.03,     8.3,     50),
    "L1_friction": (0.445, 3.83,    11.6,     50),
    "L5_smooth":   (0.552, 4.01,    10.8,     50),
    "L5_friction": (0.552, 3.81,    15.8,     50),
    "P1":          (0.534, 4.27,    15.0,     50),
    "P2":          (0.505, 3.90,    17.0,     50),
    "P3":          (0.483, 4.39,    19.0,     50),
    "P4":          (0.458, 4.01,    14.8,     50),
    "B1":          (0.114, 3.16,    20.0,     70),
    "B2":          (0.115, 3.13,    21.3,     70),
    "B3":          (0.116, 3.11,    27.4,     70),
    "NA_6b":       (0.473, 5.38,    16.6,     50),
    "NA_7d":       (0.460, 4.67,    24.2,     60),
    "NA_9b":       (0.450, 3.73,    14.6,     50),
    "ZE_2a":       (0.384, 14.62,   87.8,    220),
    "ZE_10a":      (0.511, 4.78,    26.2,     70),
    "MD_20d":      (4.483, 26.19,  137.0,    200),
    "MD_120a":     (0.922, 4.03,    34.8,     90),
}
SECONDS_PER_NODE_ITERATION = 1.0e-4  # one run alone; up to twice as long with all workers busy
SECONDS_PER_ITERATION = 1.0e-3

RESULTS_PREFIX = "grid_study"                 # runs in BASE/Results/grid_study/<case>/N<nodes>/
OUTPUT = HERE / "output"
CONFIGS = OUTPUT / "configs"                  # the generated configuration files
DATA = OUTPUT / "data"                        # what run_grid_study.py extracts; make_grid_latex.py reads only this
LOGS = OUTPUT / "logs"                        # console output of every run, without the per-iteration lines
STATUS = OUTPUT / "status.txt"                # table of all runs, rewritten at every poll
STOP_ALL = OUTPUT / "STOP_ALL"                # create this file to stop every running run and start no new one


def family(key: str) -> str:
    return CASES[key].family


def levels(key: str) -> tuple[int, ...]:
    return LEVELS[family(key)]


def run_id(key: str, nodes: int) -> str:
    return f"{key}_N{nodes}"


def results_subdirectory(key: str, nodes: int) -> str:
    return f"{RESULTS_PREFIX}/{key}/N{nodes}"


def results_dir(key: str, nodes: int) -> Path:
    return BASE / "Results" / results_subdirectory(key, nodes)


def transit_time(key: str) -> float:
    return 1e-3 * _BUDGET[key][0]


def cap_transits(key: str) -> float:
    return _BUDGET[key][3]


def estimated_transits(key: str) -> float:
    return _BUDGET[key][2]


def estimated_iterations(key: str, nodes: int, transits: float | None = None) -> float:
    return (estimated_transits(key) if transits is None else transits) * _BUDGET[key][1] * (nodes + 1)


def estimated_hours(key: str, nodes: int, transits: float | None = None) -> float:
    perIteration = SECONDS_PER_NODE_ITERATION * nodes + SECONDS_PER_ITERATION
    return estimated_iterations(key, nodes, transits) * perIteration / 3600


def all_runs(keys=None) -> list[tuple[str, int]]:
    return [(key, n) for key in (keys or CASES) for n in levels(key)]
