"""Run the grid convergence study and extract its data (settings in study.py).

    python run_grid_study.py --dry-run          # plan, budget and configuration files only, no runs
    python run_grid_study.py                    # all runs; stops if data of an earlier study exists
    python run_grid_study.py --missing          # only the runs without data (to resume an interrupted study);
                                                # a run that crashed or was killed continues from its last step
    python run_grid_study.py --overwrite        # all runs again, replacing the data of an earlier study
    python run_grid_study.py --cases ZE_2a B3   # some cases only (combine with the options above)
    python run_grid_study.py --nodes 200        # some levels only, e.g. a smoke test: --cases L1_smooth --nodes 200
    python run_grid_study.py --extract-only     # extract the data again from the stored runs, no runs
    python run_grid_study.py --workers 6        # runs at the same time (default: cores - 1)

In the background, from nozzle_steady_two_phase/ (PowerShell; the window stays hidden and the run
survives closing the terminal, but not sleep or shutdown of the computer; add options such as
"--missing" to the argument list):

    New-Item -ItemType Directory -Force thesis_works/grid_convergence/output | Out-Null; Start-Process ../../.venv/Scripts/python.exe -ArgumentList "-u","thesis_works/grid_convergence/run_grid_study.py" -WindowStyle Hidden -RedirectStandardError thesis_works/grid_convergence/output/runner_errors.txt

Progress (follow it with: Get-Content thesis_works/grid_convergence/output/progress.log -Wait -Tail 40):
    output/progress.log         everything the runner prints, appended over all launches: events (start,
                                end and outcome of every run, warnings) and, every REPORT_MINUTES, a
                                table of all runs;
    output/status.txt           the same table, rewritten every POLL_SECONDS;
    output/logs/<run>.txt       console output of a run, without the line per iteration;
    output/runner_errors.txt    an error of the runner itself (normally empty).

Every run is watched through its residuals.csv: transits run, change per transit D, and its decay
(e-folding in transits) over the last WINDOW_TRANSITS. Warnings, which never stop a run:
    STALLED?      D has not fallen over the last WINDOW_TRANSITS (e-folding longer than STALL_EFOLD
                  transits): a limit cycle, a noise floor above the tolerance, or a slow phase such as
                  a shock drifting to its position, which an automatic stop could not tell apart;
    OVER BUDGET?  at the present decay, D reaches the tolerance only after the cap (MAX_TIME);
    HUNG?         residuals.csv has not been written for HUNG_MINUTES while the process runs.
To stop one run, create a file named STOP in its results folder (the warning gives the path): it ends
after at most WRITE_INTERVAL iterations, is assembled as at MAX_TIME and its data extracted. To stop all,
create output/STOP_ALL: the running runs end in the same way and no new run starts. A run that diverges
or crashes is reported with the end of its log; the others go on.

Data (output/data/, read by make_grid_latex.py):
    runs/<run>.json       every number of chapter_5/results.summary_row, the outcome, cost, transits,
                          change per transit at the end, and the same numbers (suffix _loose) at the
                          state at which a check LOOSE_FACTOR times looser would have stopped the run;
    runs.csv              all runs/*.json in one table;
    profiles/<run>.csv    final state per node; history/<run>.csv: per saved step; residuals/<run>.csv:
                          residuals, transits and D, thinned to at most 20000 rows;
    meta.json             git commit, date, settings and software of the study.
"""

from __future__ import annotations

import argparse
import configparser
import datetime as dt
import json
import os
import pickle
import platform
import subprocess
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

import study
from study import (BASE, CASES, CONFIGS, DATA, LOGS, LOOSE_FACTOR, OUTPUT, PATIENCE, STATUS, STOP_ALL, TOLERANCE,
                   all_runs, cap_transits, estimated_hours, results_dir, results_subdirectory, run_id, transit_time)

POLL_SECONDS = 60
REPORT_MINUTES = 15
WINDOW_TRANSITS = 20.0
STALL_EFOLD = 50.0
HUNG_MINUTES = 15
MAX_RESIDUAL_ROWS = 20000


class Tee:
    """Writes to the console and appends to output/progress.log."""

    def __init__(self, *streams):
        self.streams = [s for s in streams if s is not None]

    def write(self, text):
        for stream in self.streams:
            stream.write(text)
            stream.flush()

    def flush(self):
        for stream in self.streams:
            stream.flush()

    def __getattr__(self, name):  # isatty, encoding, ... of the console
        return getattr(self.streams[0], name)


def stamp() -> str:
    return dt.datetime.now().strftime("%Y-%m-%d %H:%M")


def say(text: str = "") -> None:
    print(f"[{stamp()}] {text}" if text else "", flush=True)


def hours(seconds: float) -> str:
    return f"{seconds / 3600:.1f} h" if seconds >= 3600 else f"{seconds / 60:.0f} min"


# ------------------------------------------------------------------------------------- configuration
def write_config(key: str, nodes: int) -> Path:
    """The chapter-5 configuration of the case with the settings of the study."""
    parser = configparser.ConfigParser()
    parser.optionxform = str
    parser.read(BASE / CASES[key].config)
    parser["MESH"]["NUM_MESH_NODES"] = str(nodes)
    parser["NUMERICS"]["CONVERGENCE_CHECK_BOOL"] = "True"
    parser["NUMERICS"]["CONVERGENCE_TOLERANCE"] = f"{TOLERANCE:g}"
    parser["NUMERICS"]["CONVERGENCE_PATIENCE"] = f"{PATIENCE:g}"
    parser["TIME"]["MAX_TIME"] = f"{cap_transits(key) * transit_time(key):.6g}"
    parser["OUTPUT"]["RESULTS_SUBDIRECTORY_NAME"] = results_subdirectory(key, nodes)
    parser["OUTPUT"]["OVERWRITE_RESULTS"] = "True"
    parser["OUTPUT"]["PRINT_INFO_RESIDUALS_BOOL"] = "False"
    CONFIGS.mkdir(parents=True, exist_ok=True)
    path = CONFIGS / f"{run_id(key, nodes)}.ini"
    with open(path, "w") as file:
        parser.write(file)
    return path


# ------------------------------------------------------------------------------------- monitoring
@dataclass
class Run:
    key: str
    nodes: int
    config: Path | None = None
    state: str = "queued"          # queued, running, done
    outcome: str = ""              # converged, MAX_TIME, stopped, diverged, crashed, extract failed
    process: subprocess.Popen | None = None
    restart: Path | None = None    # step file an interrupted run continues from (--missing)
    reader: threading.Thread | None = None
    start: float = 0.0
    end: float = 0.0
    samples: list = field(default_factory=list)      # (wall time, iteration, transits, D)
    tail: deque = field(default_factory=lambda: deque(maxlen=40))
    flags: set = field(default_factory=set)

    @property
    def id(self) -> str:
        return run_id(self.key, self.nodes)

    @property
    def folder(self) -> Path:
        return results_dir(self.key, self.nodes)

    @property
    def estimate(self) -> float:
        return estimated_hours(self.key, self.nodes)


def pump(run: Run) -> None:
    """Copy the console output of a run to its log, without the line per iteration and the file list
    of the assembly, and keep its end for the report of a failure. A restarted run appends to the log of
    the interrupted one."""
    with open(LOGS / f"{run.id}.txt", "a" if run.restart else "w", encoding="utf-8", errors="replace") as log:
        for line in run.process.stdout:
            if line.startswith(("Iteration", "Reading File")):
                continue
            log.write(line)
            log.flush()
            run.tail.append(line.rstrip())


def read_tail(path: Path, nbytes: int = 16384) -> np.ndarray | None:
    """Last rows of residuals.csv (iterIdx, Mass, Momentum, Energy, Transits, ChangePerTransit)."""
    try:
        with open(path, "rb") as file:
            file.seek(0, os.SEEK_END)
            size = file.tell()
            file.seek(max(0, size - nbytes))
            text = file.read().decode(errors="ignore")
    except OSError:
        return None
    rows = []
    for line in text.splitlines()[1:]:
        parts = line.split(",")
        if len(parts) == 6 and parts[0].isdigit():
            try:
                rows.append([float(v) for v in parts])
            except ValueError:
                pass
    return np.array(rows) if rows else None


def sample(run: Run, now: float) -> None:
    rows = read_tail(run.folder / "residuals.csv")
    if rows is not None:
        change = rows[:, 5][np.isfinite(rows[:, 5]) & (rows[:, 5] > 0)]
        if change.size:
            run.samples.append((now, int(rows[-1, 0]), float(rows[-1, 4]), float(np.median(change))))


def diagnose(run: Run, now: float) -> dict:
    """Transits, change per transit, its e-folding over the last window, the transits still needed at
    that rate, the wall time to go, and the warning flags."""
    info = dict(iteration=0, transits=0.0, change=np.nan, efold=np.nan, finish=np.nan, eta=np.nan, flags=set())
    if not run.samples:
        return info
    wall, iteration, transits, change = run.samples[-1]
    info.update(iteration=iteration, transits=transits, change=change)
    window = [s for s in run.samples if s[2] >= transits - WINDOW_TRANSITS]
    span = transits - window[0][2]
    cap = cap_transits(run.key)
    flags = set()
    if len(window) >= 3 and span >= 2.0:
        t = np.array([s[2] for s in window])
        logD = np.log(np.array([s[3] for s in window]))
        slope = np.polyfit(t, logD, 1)[0]                  # d ln D / d transit
        rate = -slope
        info["efold"] = 1.0 / rate if rate > 0 else np.inf
        if change <= TOLERANCE:
            remaining = PATIENCE
        elif rate > 0:
            remaining = np.log(change / TOLERANCE) / rate + PATIENCE
        else:
            remaining = np.inf
        info["finish"] = transits + remaining
        perTransit = (wall - window[0][0]) / span
        info["eta"] = (min(info["finish"], cap) - transits) * perTransit
        if transits >= 10 and span >= 10 and change > TOLERANCE and not 0 < info["efold"] <= STALL_EFOLD:
            flags.add("STALLED?")
        if info["finish"] > cap:
            flags.add("OVER BUDGET?")
    residuals = run.folder / "residuals.csv"
    if residuals.exists() and now - residuals.stat().st_mtime > 60 * HUNG_MINUTES:
        flags.add("HUNG?")
    info["flags"] = flags
    return info


def warn_changes(run: Run, info: dict) -> None:
    for flag in sorted(info["flags"] - run.flags):
        say(f"WARNING {run.id}: {flag} transits {info['transits']:.1f} of {cap_transits(run.key):g}, "
            f"D = {info['change']:.2e} (tolerance {TOLERANCE:g}), e-folding {info['efold']:.1f} transits. "
            f"To stop this run, create the file {run.folder / 'STOP'}")
    for flag in sorted(run.flags - info["flags"]):
        say(f"cleared  {run.id}: {flag} (transits {info['transits']:.1f}, D = {info['change']:.2e})")
    run.flags = info["flags"]


def status_table(runs: list[Run], now: float) -> str:
    lines = [f"Grid study, {stamp()}: tolerance {TOLERANCE:g} per transit, patience {PATIENCE:g} transit(s)",
             f"{'run':16s} {'state':10s} {'iteration':>10s} {'transits':>13s} {'D':>9s} {'e-fold':>7s} "
             f"{'to go':>8s} {'wall':>8s} {'ETA':>8s}  flags / outcome"]
    for run in runs:
        if run.state == "queued":
            lines.append(f"{run.id:16s} {'queued':10s} {'':>10s} {'':>13s} {'':>9s} {'':>7s} {'':>8s} {'':>8s} "
                         f"{'~' + hours(3600 * run.estimate):>8s}")
            continue
        info = diagnose(run, now)
        wall = max(0.0, (run.end or now) - run.start)
        toGo = info["finish"] - info["transits"] if np.isfinite(info["finish"]) else np.inf
        lines.append(
            f"{run.id:16s} {run.state:10s} {info['iteration']:>10d} "
            f"{info['transits']:>6.1f}/{cap_transits(run.key):<6g} {info['change']:>9.2e} {info['efold']:>7.1f} "
            f"{toGo:>8.1f} {hours(wall):>8s} {hours(info['eta']) if run.state == 'running' and np.isfinite(info['eta']) else '':>8s}  "
            f"{run.outcome or ' '.join(sorted(info['flags']))}")
    return "\n".join(lines)


# ------------------------------------------------------------------------------------- outcome and data
def log_info(key: str, nodes: int, returncode: int | None = 0) -> tuple[str, float]:
    """Outcome of a run and its wall time in seconds, from its log (main.py prints "Elapsed time"; for a
    restarted run, the time before the restart is a line of its own, see wall_before_restart)."""
    path = LOGS / f"{run_id(key, nodes)}.txt"
    log = path.read_text(errors="ignore") if path.exists() else ""
    elapsed = [float(line.split()[2]) for line in log.splitlines() if line.startswith("Elapsed time:")]
    wall = sum(elapsed) if elapsed else np.nan
    if "Simulation diverged" in log:
        return "diverged", wall
    if returncode != 0 or not (results_dir(key, nodes) / "Results.pik").is_file():
        return "crashed", wall
    if "stopped by hand" in log:
        return "stopped", wall
    if "without convergence" in log:
        return "MAX_TIME", wall
    return ("converged" if log else "unknown"), wall


def first_pass(transits: np.ndarray, change: np.ndarray, tolerance: float, patience: float) -> int | None:
    """Index of the iteration at which the check with this tolerance would have stopped the run."""
    below = 0.0
    step = np.diff(transits, prepend=transits[0])
    for i in range(len(change)):
        below = below + step[i] if change[i] < tolerance else 0.0
        if below >= patience:
            return i
    return None


def l1_change(a: np.ndarray, b: np.ndarray, x: np.ndarray) -> float:
    """Relative L1 change on one mesh (thesis Eq. mesh_change, without interpolation)."""
    w = np.gradient(x)
    return float(np.sum(w * np.abs(a - b)) / np.sum(w * np.abs(a)))


def jsonable(value):
    if isinstance(value, (np.floating, float)):
        return float(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


LOOSE_NUMBERS = ("mdot_throat", "mdot_spread_pct", "verification_dp_mean_pct", "validation_dp_mean_pct",
                 "x_shock_mm", "x_onset_mm", "x_sonic_hem_mm", "quality_exit", "p_exit")


def extract(key: str, nodes: int, outcome: str, wallSeconds: float) -> dict:
    """Write the data of one run (see the module docstring) and return its row."""
    from results import Solution, summary_row  # chapter_5/results.py, the definitions of Chapter 5
    rid = run_id(key, nodes)
    with open(results_dir(key, nodes) / "Results.pik", "rb") as file:
        results = pickle.load(file)
    sol = Solution(key, results)
    row = summary_row(key, sol, wall=wallSeconds / 60, stop=outcome)
    res = {k: np.asarray(v, dtype=float) for k, v in results["residualHistory"].items()}
    transits, change = res["Transits"], res["ChangePerTransit"]
    saved = np.asarray(results["iterIdxHistory"])
    row.update(run=rid, nodes_level=nodes, outcome=outcome, wall_hours=wallSeconds / 3600,
               transits=float(transits[-1]), cap_transits=cap_transits(key), t_end=float(results["timeHistory"][-1]),
               change_per_transit_final=float(change[-1]), change_per_transit_min=float(np.nanmin(change)),
               transit_time_ms=1e3 * float(np.sum(np.gradient(sol.x) / sol.sound_speed(sol.soundSpeedModel))))

    # the state at which a check LOOSE_FACTOR times looser would have stopped the run
    i = first_pass(transits, change, LOOSE_FACTOR * TOLERANCE, PATIENCE)
    j = int(np.searchsorted(saved, res["iterIdx"][i])) if i is not None else len(saved)
    if j < len(saved) - 1:
        loose = dict(results, iterIdxHistory=saved[:j + 1], timeHistory=np.asarray(results["timeHistory"])[:j + 1],
                     fluidStateHistory={k: np.asarray(v)[:, :j + 1] for k, v in results["fluidStateHistory"].items()})
        solLoose = Solution(key, loose)
        rowLoose = summary_row(key, solLoose, wall=np.nan, stop="loose")
        row.update({f"{q}_loose": rowLoose.get(q, np.nan) for q in LOOSE_NUMBERS})
        row.update(iterations_loose=int(saved[j]), transits_loose=float(np.interp(saved[j], res["iterIdx"], transits)),
                   **{f"l1_{v}_loose": l1_change(getattr(sol, v), getattr(solLoose, v), sol.x) for v in ("p", "rho", "u")})

    for sub in ("runs", "profiles", "history", "residuals"):
        (DATA / sub).mkdir(parents=True, exist_ok=True)
    pd.DataFrame(dict(x=sol.x, area=sol.area, p=sol.p, rho=sol.rho, u=sol.u, T=sol.temperature,
                      quality=sol.quality, mach_hem=sol.mach_hem, mach_wood=sol.mach_wood, mdot=sol.mdot)
                 ).to_csv(DATA / "profiles" / f"{rid}.csv", index=False)
    mdot = sol.history["Density"] * sol.history["Velocity"] * sol.area[:, None]
    pd.DataFrame(dict(iteration=saved, time=np.asarray(results["timeHistory"]),
                      transits=np.interp(saved, res["iterIdx"], transits),
                      change_per_transit=np.interp(saved, res["iterIdx"], change),
                      mdot_inlet=mdot[0], mdot_throat=mdot[sol.throat], mdot_outlet=mdot[-1],
                      p_throat=sol.history["Pressure"][sol.throat], p_outlet=sol.history["Pressure"][-1])
                 ).to_csv(DATA / "history" / f"{rid}.csv", index=False)
    stride = max(1, len(transits) // MAX_RESIDUAL_ROWS)
    pd.DataFrame(res).iloc[::stride].to_csv(DATA / "residuals" / f"{rid}.csv", index=False)
    with open(DATA / "runs" / f"{rid}.json", "w") as file:
        json.dump({k: jsonable(v) for k, v in row.items()}, file, indent=1)
    collect()
    return row


def collect() -> None:
    rows = [json.loads(p.read_text()) for p in sorted((DATA / "runs").glob("*.json"))]
    if rows:
        pd.DataFrame(rows).to_csv(DATA / "runs.csv", index=False)


def write_meta(args) -> None:
    def git(*command):
        try:
            return subprocess.run(["git", *command], cwd=BASE, capture_output=True, text=True).stdout.strip()
        except OSError:
            return ""
    import CoolProp
    DATA.mkdir(parents=True, exist_ok=True)
    meta = dict(started=stamp(), commit=git("rev-parse", "HEAD"),
                uncommitted_changes=git("status", "--porcelain", "--untracked-files=no", "--",
                                        "../../src", "inputs", "thesis_works").splitlines(),
                tolerance=TOLERANCE, patience=PATIENCE, loose_factor=LOOSE_FACTOR, levels=study.LEVELS,
                cases=args.cases or list(CASES), workers=args.workers, machine=platform.platform(),
                cpu_count=os.cpu_count(), python=sys.version.split()[0], coolprop=CoolProp.__version__)
    path = DATA / "meta.json"
    if args.missing and path.exists():  # keep the study that is resumed; this launch is added to it
        study_ = json.loads(path.read_text())
        study_.setdefault("resumed", []).append(meta)
        meta, latest = study_, meta
    else:
        latest = meta
    with open(path, "w") as file:
        json.dump(meta, file, indent=1)
    if latest["uncommitted_changes"]:
        say("note: the code has uncommitted changes (listed in data/meta.json); commit them so the data "
            "can be traced to a version of the tool")


# ------------------------------------------------------------------------------------- main
def plan(runs: list[Run], workers: int) -> None:
    say(f"{len(runs)} runs, {workers} at a time, longest first. Estimates for one run alone (up to twice "
        f"as long with all workers busy), from the chapter-5 runs:")
    print(f"{'run':16s} {'transits':>9s} {'cap':>6s} {'MAX_TIME':>10s} {'estimate':>9s}")
    for run in runs:
        print(f"{run.id:16s} {study.estimated_transits(run.key):>9.1f} {cap_transits(run.key):>6g} "
              f"{cap_transits(run.key) * transit_time(run.key):>9.4g}s {hours(3600 * run.estimate):>9s}")
    load = [0.0] * workers
    for run in runs:
        load[load.index(min(load))] += run.estimate
    say(f"total {sum(r.estimate for r in runs):.0f} CPU h; about {max(load):.0f} to {2 * max(load):.0f} h "
        f"until the last run ends (each run ends earlier if it converges sooner)")


def interrupted_step(run: Run) -> Path | None:
    """Last saved step of a run that crashed or was killed (step files but no Results.pik, and not
    diverged), from which --missing continues it."""
    # by iteration index: as text, step_1000000 comes before step_999750
    steps = sorted(run.folder.glob("step_*.pik"), key=lambda path: int(path.stem.split("_")[1]))
    if not steps or (run.folder / "Results.pik").is_file() or log_info(run.key, run.nodes)[0] == "diverged":
        return None
    return steps[-1]


def wall_before_restart(run: Run) -> float:
    """Wall time of an interrupted run in seconds, from the times at which it wrote its step files: the
    sum of the intervals between consecutive steps, without those longer than ten times their median,
    such as the time between a crash and the restart."""
    gaps = np.diff(np.sort([path.stat().st_mtime for path in run.folder.glob("step_*.pik")]))
    return float(gaps[gaps < 10 * np.median(gaps)].sum()) if gaps.size else 0.0


def existing(runs: list[Run]) -> list[Run]:
    return [r for r in runs if (DATA / "runs" / f"{r.id}.json").exists() or r.folder.exists()]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cases", nargs="+", choices=list(CASES), help="only these cases")
    parser.add_argument("--nodes", nargs="+", type=int, help="only these levels (numbers of nodes)")
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument("--missing", action="store_true", help="only the runs without data")
    choice.add_argument("--overwrite", action="store_true", help="all runs, replacing earlier data")
    choice.add_argument("--extract-only", action="store_true", help="extract the data of the stored runs again")
    parser.add_argument("--dry-run", action="store_true", help="plan and configuration files only")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = parser.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    log = open(OUTPUT / "progress.log", "a", encoding="utf-8")
    sys.stdout, sys.stderr = Tee(sys.stdout, log), Tee(sys.stderr, log)
    say(f"run_grid_study.py {' '.join(sys.argv[1:])}")

    runs = [Run(k, n) for k, n in all_runs(args.cases) if not args.nodes or n in args.nodes]
    if not runs:
        parser.error("no run has these cases and levels (see study.LEVELS)")
    runs.sort(key=lambda r: r.estimate, reverse=True)
    for run in runs:
        run.config = write_config(run.key, run.nodes)
    LOGS.mkdir(parents=True, exist_ok=True)

    if args.extract_only:
        for run in runs:
            if (run.folder / "Results.pik").is_file():
                say(f"extracting {run.id}")
                extract(run.key, run.nodes, *log_info(run.key, run.nodes))
        return 0

    found = existing(runs)
    if found and not (args.missing or args.overwrite or args.dry_run):
        say(f"WARNING: data or results of {len(found)} of the {len(runs)} runs exist already "
            f"({', '.join(r.id for r in found[:6])}{', ...' if len(found) > 6 else ''}); they would be overwritten.")
        if sys.stdin.isatty() and sys.stdout.isatty():
            answer = input("[o]verwrite them, run only the [m]issing runs, or [a]bort? ").strip().lower()
            args.overwrite, args.missing = answer.startswith("o"), answer.startswith("m")
        if not (args.overwrite or args.missing):
            say("nothing started. Use --missing to run only the runs without data, or --overwrite to replace them.")
            return 2
    if args.missing:
        complete = [r for r in runs if (DATA / "runs" / f"{r.id}.json").exists()]
        stored = [r for r in runs if r not in complete and (r.folder / "Results.pik").is_file()]
        for run in stored:
            say(f"{run.id}: stored run without data, extracting it")
            extract(run.key, run.nodes, *log_info(run.key, run.nodes))
        runs = [r for r in runs if r not in complete and r not in stored]
        for run in runs:
            run.restart = interrupted_step(run)
            if run.restart:
                say(f"{run.id}: interrupted, continues from {run.restart.name}")
        say(f"skipping {len(complete) + len(stored)} runs with data; {len(runs)} to run")
    elif args.overwrite and found:
        say(f"WARNING: overwriting the data of {len(found)} runs")
        for run in found:
            (DATA / "runs" / f"{run.id}.json").unlink(missing_ok=True)

    plan(runs, args.workers)
    if args.dry_run or not runs:
        say(f"configuration files in {CONFIGS}")
        return 0
    write_meta(args)
    STOP_ALL.unlink(missing_ok=True)
    say(f"runner process id {os.getpid()}. To stop all runs cleanly, create the file {STOP_ALL}")

    queue, active = list(runs), []
    lastReport, stopping = 0.0, False
    priority = getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0)
    environment = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
    while queue or active:
        try:
            now = time.time()
            if STOP_ALL.exists() and not stopping:
                stopping = True
                say(f"STOP_ALL found: stopping {len(active)} running runs; {len(queue)} queued runs are not started")
            if stopping:
                queue.clear()
                for run in active:  # again at every poll, in case a run had not yet created its folder
                    run.folder.mkdir(parents=True, exist_ok=True)
                    (run.folder / "STOP").touch()
            while queue and len(active) < args.workers:
                run = queue.pop(0)
                (DATA / "runs" / f"{run.id}.json").unlink(missing_ok=True)
                if run.restart:
                    with open(LOGS / f"{run.id}.txt", "a", encoding="utf-8") as log:
                        log.write(f"Elapsed time: {wall_before_restart(run):.1f} seconds, before the restart from "
                                  f"{run.restart.name}\n")
                run.process = subprocess.Popen(
                    [sys.executable, "-u", "main.py", str(run.config)] + ([str(run.restart)] if run.restart else []),
                    cwd=BASE, env=environment,
                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                    errors="replace", creationflags=priority)
                run.reader = threading.Thread(target=pump, args=(run,), daemon=True)
                run.reader.start()
                run.state, run.start = "running", time.time()
                active.append(run)
                say(f"START {run.id} (estimate {hours(3600 * run.estimate)}, cap {cap_transits(run.key):g} transits)")
            for run in list(active):
                if run.process.poll() is None:
                    sample(run, now)
                    warn_changes(run, diagnose(run, now))
                    continue
                run.reader.join(timeout=30)
                run.end, run.state = time.time(), "done"
                active.remove(run)
                sample(run, now)
                run.outcome, _ = log_info(run.key, run.nodes, run.process.returncode)
                if run.outcome in ("diverged", "crashed"):
                    info = diagnose(run, now)
                    say(f"END   {run.id}: {run.outcome} after about {info['transits']:.1f} transits, "
                        f"{hours(run.end - run.start)}; end of the log ({LOGS / (run.id + '.txt')}):\n        "
                        + "\n        ".join(list(run.tail)[-15:]))
                    continue
                try:  # the residuals.csv the samples come from is gone: report the extracted numbers
                    row = extract(run.key, run.nodes, run.outcome, run.end - run.start)
                    run.samples.append((time.time(), int(row["iterations"]), row["transits"], row["change_per_transit_final"]))
                    say(f"END   {run.id}: {run.outcome} after {row['transits']:.1f} transits, {row['iterations']} "
                        f"iterations, {hours(run.end - run.start)}; D = {row['change_per_transit_final']:.2e}; data written")
                except Exception as error:  # the run is stored; --extract-only repeats this
                    run.outcome += ", extract failed"
                    say(f"END   {run.id}: {run.outcome}, {hours(run.end - run.start)}; extraction failed: {error!r}; "
                        f"the run is stored, repeat with --extract-only --cases {run.key}")
            table = status_table(runs, now)
            STATUS.write_text(table + "\n", encoding="utf-8")
            if now - lastReport >= 60 * REPORT_MINUTES:
                print(table, flush=True)
                lastReport = now
            if active:
                time.sleep(POLL_SECONDS)
        except KeyboardInterrupt:
            if stopping:
                raise
            stopping = True
            say("Ctrl+C: the running runs stop cleanly and are extracted; Ctrl+C again aborts at once")

    print(status_table(runs, time.time()), flush=True)
    outcomes = pd.Series([r.outcome for r in runs]).value_counts()
    say("study finished: " + ", ".join(f"{n} {o}" for o, n in outcomes.items()))
    say(f"data in {DATA}; tables and figures: python {Path(__file__).with_name('make_grid_latex.py')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
