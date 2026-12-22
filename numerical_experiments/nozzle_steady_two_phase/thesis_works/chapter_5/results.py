"""Results of the Chapter 5 runs: loading, derived profiles and the numbers of the summary.

A Solution holds the last saved step of a run at the interior nodes, and computes derived
quantities (temperature, entropy, vapour quality, Mach numbers with both two-phase speeds of
sound) on first use. summary_row() turns it into one row of summary.csv, from which the tables
and the numbers quoted in the text are taken.

Definitions:
    inlet, throat, outlet node   first interior node, interior node of smallest area, last interior node;
    mass flow spread             (max - min) of rho*u*A over these three nodes, in % of the throat value;
    m_dot isentropic             frictionless HEM critical mass flow rate G* A_t on the inlet isentrope,
                                 the value isentropic_choked starts from (an upper bound with friction);
    residual drop                log10 of the largest mass residual of the first five iterations over the last;
    drift                        range over the saved steps of the last 10 % of the iterations: largest of
                                 the pressure over the nodes (in p0), and of the mass flow rate at the inlet
                                 and throat nodes (in the final throat value);
    pressure deviation           |p_tool - p_ref| / p0 at the reference points inside the domain;
    phase-change onset           first node, from the inlet, in the two-phase region;
    sonic point                  first node, from the inlet, at which M >= 1, with the HEM or Wood speed of sound;
    shock                        node of the largest pressure rise downstream of the throat, if the pressure
                                 rises there by more than 5 % of p0; its position is the middle of that rise,
                                 as for the reference data (shock_offset: tool minus reference);
    normalized position xi       (x - x_t)/(x_out - x_t) downstream of the throat and (x - x_t)/(x_t - x_in)
                                 upstream of it: -1 at the inlet node, 0 at the throat, 1 at the outlet node.
"""

from __future__ import annotations

import pickle
import re
from functools import cached_property, lru_cache

import numpy as np
import pandas as pd
import CoolProp.CoolProp as CP
from scipy.optimize import minimize_scalar

from cases import (BASE, CASES, CHAPTER, REFERENCE_MASS_FLOW, config_value, inlet_state,
                   results_folder, terminal_output)

LAST_FRACTION = 0.1   # part of the iterations over which the drift is taken
SHOCK_THRESHOLD = 0.05  # pressure rise downstream of the throat, in p0, above which a shock is reported


def _fluid(key: str, soundSpeedModel: str):
    from pyshockflow.fluid import FluidReal
    return FluidReal(config_value(key, "FLUID", "FLUID_NAME"), config_value(key, "FLUID", "FLUID_LIBRARY"),
                     config_value(key, "FLUID", "FLUID_PROPERTY_EXTRACTION_METHOD", "AbstractState_v2"),
                     False, soundSpeedModel)


class Solution:
    """Last saved step of the run of a case, at the interior nodes."""

    def __init__(self, key: str, results: dict):
        self.key, self.case, self.results = key, CASES[key], results
        mesh = results["meshData"]
        state = results["fluidStateHistory"]
        self.x = np.asarray(mesh["xMeshNodes"])[1:-1]
        self.area = np.asarray(mesh["deviceAreaAtMeshNodes"])[1:-1]
        self.history = {k: np.asarray(v)[1:-1] for k, v in state.items()}
        self.p, self.rho, self.u = (self.history[k][:, -1] for k in ("Pressure", "Density", "Velocity"))
        self.iterations = np.asarray(results["iterIdxHistory"])
        self.residuals = {k: np.asarray(v, dtype=float) for k, v in results["residualHistory"].items()}
        self.p0 = inlet_state(key)[0]
        self.throat = int(np.argmin(self.area))
        self.topology = config_value(key, "GEOMETRY", "DEVICE_TOPOLOGY")
        self.soundSpeedModel = config_value(key, "FLUID", "TWO_PHASE_SOUND_SPEED_MODEL", "hem").lower()
        self.outletBoundary = config_value(key, "BOUNDARY CONDITIONS", "BOUNDARY_CONDITION_RIGHT")
        geometry = results["deviceGeometryData"]
        self.contour = np.asarray(geometry["deviceX"]), np.asarray(geometry["deviceY"])

    # ------------------------------------------------------------------ derived profiles
    @cached_property
    def mdot(self) -> np.ndarray:
        return self.rho * self.u * self.area

    @cached_property
    def two_phase(self) -> np.ndarray:
        return np.asarray(_fluid(self.key, "hem").computeTwoPhaseMask_p_rho(self.p, self.rho), dtype=bool)

    @cached_property
    def quality(self) -> np.ndarray:
        """Vapour quality: equilibrium quality in the dome, 0 or 1 for single-phase states
        denser or lighter than the critical density (FluidReal.computeQuality_p_rho)."""
        return np.asarray(_fluid(self.key, "hem").computeQuality_p_rho(self.p, self.rho), dtype=float)

    @cached_property
    def liquid_volume_fraction(self) -> np.ndarray:
        """Liquid volume fraction alpha_L = (1 - quality) rho / rho_L,sat(p) in the dome; 1 - quality
        (1 or 0) for single-phase states."""
        state, alpha = _state(self.key), 1 - self.quality
        for i in np.flatnonzero(self.two_phase):
            state.update(CP.PQ_INPUTS, self.p[i], 0)
            alpha[i] *= self.rho[i] / state.rhomass()
        return alpha

    @cached_property
    def temperature(self) -> np.ndarray:
        return np.asarray(_fluid(self.key, "hem").computeTemperature_p_rho(self.p, self.rho), dtype=float)

    @cached_property
    def entropy(self) -> np.ndarray:
        return np.asarray(_fluid(self.key, "hem").computeEntropy_p_rho(self.p, self.rho), dtype=float)

    def sound_speed(self, model: str) -> np.ndarray:
        return np.asarray(_fluid(self.key, model).computeSoundSpeed_p_rho(self.p, self.rho), dtype=float)

    @cached_property
    def mach_hem(self) -> np.ndarray:
        return np.abs(self.u) / self.sound_speed("hem")

    @cached_property
    def mach_wood(self) -> np.ndarray:
        return np.abs(self.u) / self.sound_speed("wood")

    # ------------------------------------------------------------------ positions
    def xi(self, i: int | None) -> float:
        """Normalized position of node i: -1 at the inlet node, 0 at the throat, 1 at the outlet node."""
        if i is None:
            return np.nan
        xt = self.x[self.throat]
        if self.x[i] >= xt:
            return float((self.x[i] - xt) / (self.x[-1] - xt))
        return float((self.x[i] - xt) / (xt - self.x[0]))

    @cached_property
    def onset(self) -> int | None:
        idx = np.flatnonzero(self.two_phase)
        return int(idx[0]) if idx.size else None

    def sonic(self, model: str) -> int | None:
        idx = np.flatnonzero((self.mach_hem if model == "hem" else self.mach_wood) >= 1.0)
        return int(idx[0]) if idx.size else None

    @cached_property
    def shock(self) -> int | None:
        """Node of the largest pressure rise downstream of the throat (None if below SHOCK_THRESHOLD)."""
        downstream = np.arange(self.throat, len(self.p) - 1)
        rise = np.diff(self.p)[downstream]
        i = int(downstream[np.argmax(rise)])
        pMinUpstream = self.p[self.throat:i + 1].min()
        if self.p[i + 1:].max() - pMinUpstream < SHOCK_THRESHOLD * self.p0:
            return None
        return i + 1

    # ------------------------------------------------------------------ convergence
    def last_steps(self) -> np.ndarray:
        return self.iterations >= (1 - LAST_FRACTION) * self.iterations[-1]

    def pressure_band(self) -> tuple[np.ndarray, np.ndarray]:
        """Range of the pressure over the saved steps of the last 10 % of the iterations."""
        p = self.history["Pressure"][:, self.last_steps()]
        return p.min(axis=1), p.max(axis=1)

    def drift(self) -> dict:
        last = self.last_steps()
        mdot = self.history["Density"][:, last] * self.history["Velocity"][:, last] * self.area[:, None]
        low, high = self.pressure_band()
        reference = abs(self.mdot[self.throat])
        return dict(drift_steps=int(last.sum()),
                    drift_pressure=float(np.max(high - low) / self.p0),
                    drift_mdot_throat=float(np.ptp(mdot[self.throat]) / reference),
                    drift_mdot_inlet=float(np.ptp(mdot[0]) / reference))


@lru_cache(maxsize=None)
def load(key: str) -> Solution | None:
    path = results_folder(key) / "Results.pik"
    if not path.is_file():
        return None
    with open(path, "rb") as file:
        return Solution(key, pickle.load(file))


def available(keys=None) -> list[str]:
    """Cases (in chapter order) that have a Results.pik; the others are reported once."""
    keys = list(keys or CASES)
    missing = [k for k in keys if load(k) is None]
    if missing and tuple(missing) not in _REPORTED:
        print("  no Results.pik (run the case, or stop it once with Ctrl+C to assemble it):", ", ".join(missing))
        _REPORTED.add(tuple(missing))
    return [k for k in keys if k not in missing]


_REPORTED: set = set()


# ------------------------------------------------------------------------------------- reference data
def reference_profile(path: str) -> tuple[np.ndarray, np.ndarray]:
    """(x, value) of a reference file, sorted along x, in SI units."""
    data = pd.read_csv(BASE / path)
    x, value = data.iloc[:, 0].to_numpy(float), data.iloc[:, 1].to_numpy(float)
    order = np.argsort(x, kind="stable")
    return x[order], value[order]


def pressure_deviation(sol: Solution, path: str) -> dict:
    xr, pr = reference_profile(path)
    inside = (xr >= sol.x[0]) & (xr <= sol.x[-1])
    if not inside.any():
        return dict(median=np.nan, mean=np.nan, max=np.nan, points=0)
    deviation = 100 * np.abs(np.interp(xr[inside], sol.x, sol.p) - pr[inside]) / sol.p0
    return dict(median=float(np.median(deviation)), mean=float(deviation.mean()), max=float(deviation.max()),
                points=int(inside.sum()))


# ------------------------------------------------------------------------------------- thermodynamics
def _state(key: str):
    return CP.AbstractState(config_value(key, "FLUID", "FLUID_LIBRARY"), config_value(key, "FLUID", "FLUID_NAME"))


@lru_cache(maxsize=None)
def inlet_entropy(key: str) -> float:
    """Entropy of the inlet total state. For a two-phase inlet (p0, y_V), the tool imposes the static
    quality, so that the entropy is taken from the first interior node if the run exists."""
    p0, second, kind = inlet_state(key)
    state = _state(key)
    if kind == "Q" and load(key) is not None:
        return float(load(key).entropy[0])
    state.update(CP.PQ_INPUTS if kind == "Q" else CP.PT_INPUTS, p0, second)
    return state.smass()


def isentrope_temperature(key: str, p: float) -> float:
    state = _state(key)
    state.update(CP.PSmass_INPUTS, p, inlet_entropy(key))
    return state.T()


@lru_cache(maxsize=None)
def critical_entropy(key: str) -> float:
    state = _state(key)
    state.specify_phase(CP.iphase_supercritical)
    state.update(CP.DmassT_INPUTS, state.trivial_keyed_output(CP.irhomass_critical),
                 state.trivial_keyed_output(CP.iT_critical))
    return state.smass()


def phase_change(key: str) -> str:
    """'condensation' if the inlet isentrope passes the critical point on the vapour side (s0 > s_c),
    so that liquid forms; 'flashing' otherwise, so that vapour forms."""
    return "condensation" if inlet_entropy(key) > critical_entropy(key) else "flashing"


@lru_cache(maxsize=None)
def isentropic_critical_mass_flux(key: str) -> tuple[float, float]:
    """(G*, p*): largest rho*sqrt(2(h0 - h)) on the inlet isentrope, with the library of the run."""
    p0 = inlet_state(key)[0]
    state = _state(key)
    s0 = inlet_entropy(key)
    state.update(CP.PSmass_INPUTS, p0, s0)
    h0 = state.hmass()
    pLow = max(1.05 * state.trivial_keyed_output(CP.iP_triple), 0.01 * p0)

    def minus_g(p):
        try:
            state.update(CP.PSmass_INPUTS, p, s0)
            dh = h0 - state.hmass()
            return -state.rhomass() * np.sqrt(2.0 * dh) if dh > 0 else 0.0
        except ValueError:
            return 0.0

    grid = np.geomspace(0.999 * p0, pLow, 400)
    k = int(np.argmin([minus_g(p) for p in grid]))
    lo, hi = grid[min(k + 1, len(grid) - 1)], grid[max(k - 1, 0)]
    best = minimize_scalar(minus_g, bounds=(lo, hi), method="bounded", options={"xatol": 1e-4 * (hi - lo)})
    return -best.fun, best.x


# ------------------------------------------------------------------------------------- wall time
def wall_time_minutes(key: str) -> float:
    """From the console output of the run (terminal_outputs/<set>/<case>.txt, "Elapsed time: ... seconds"),
    or else from thesis_works/chapter_5/wall_times.csv (columns case,wall_time_min), or NaN."""
    path = terminal_output(key)
    if path.is_file():
        found = re.findall(r"Elapsed time:\s*([0-9.eE+-]+)\s*seconds", path.read_text(errors="ignore"))
        if found:
            return float(found[-1]) / 60
    table = CHAPTER / "wall_times.csv"
    if table.is_file():
        times = pd.read_csv(table).set_index("case")["wall_time_min"]
        if key in times.index:
            return float(times[key])
    return np.nan


def stop_reason(key: str) -> str:
    """How the run ended: "convergence check" (the check jumps to MAX_TIME), "by hand" (Ctrl+C, the last
    time lies before MAX_TIME), or "MAX_TIME" (reached without converging, from the console output)."""
    sol = load(key)
    if float(sol.results["timeHistory"][-1]) < (1 - 1e-9) * float(config_value(key, "TIME", "MAX_TIME")):
        return "by hand"
    path = terminal_output(key)
    if path.is_file() and "without convergence" in path.read_text(errors="ignore"):
        return "MAX_TIME"
    return "convergence check" if config_value(key, "NUMERICS", "CONVERGENCE_CHECK_BOOL") == "True" else "MAX_TIME"


# ------------------------------------------------------------------------------------- summary
def summary_row(key: str, sol: Solution | None = None, wall: float | None = None, stop: str | None = None) -> dict:
    """Every number of a case. By default those of its chapter-5 run; a Solution of another run of the
    case (the grid study) is passed as sol, with its wall time in minutes and its stop reason."""
    sol = sol or load(key)
    case = CASES[key]
    gStar, pStar = isentropic_critical_mass_flux(key)
    mIsentropic = gStar * sol.area[sol.throat]
    mIn, mThroat, mOut = sol.mdot[0], sol.mdot[sol.throat], sol.mdot[-1]
    residual = sol.residuals["Mass"]
    iterations = int(sol.iterations[-1])
    wall = wall_time_minutes(key) if wall is None else wall
    sonicHem, sonicWood = sol.sonic("hem"), sol.sonic("wood")
    row = dict(
        case=key, name=case.name, family=case.family, phase_change=phase_change(key),
        nodes=len(sol.x), iterations=iterations, wall_time_min=wall,
        ms_per_iteration_node=1e3 * 60 * wall / (iterations * len(sol.x)) if np.isfinite(wall) else np.nan,
        cfl=float(config_value(key, "NUMERICS", "CFL_MAX")),
        residual_drop_mass=float(np.log10(residual[:5].max() / residual[-1])),
        residual_drop_mass_min=float(np.log10(residual[:5].max() / residual.min())),
        residual_drop_last10=float(np.log10(residual[int(0.9 * len(residual))] / residual[-1])),
        stop_reason=stop or stop_reason(key),
        mdot_inlet=mIn, mdot_throat=mThroat, mdot_outlet=mOut,
        mdot_spread_pct=100 * (max(mIn, mThroat, mOut) - min(mIn, mThroat, mOut)) / abs(mThroat),
        mdot_isentropic=mIsentropic, mdot_ratio=mThroat / mIsentropic,
        p0=sol.p0, p_critical_isentropic=pStar, p_min=float(sol.p.min()), p_exit=float(sol.p[-1]),
        x_throat_mm=1e3 * sol.x[sol.throat],
        x_onset_mm=1e3 * sol.x[sol.onset] if sol.onset is not None else np.nan,
        x_sonic_hem_mm=1e3 * sol.x[sonicHem] if sonicHem is not None else np.nan,
        x_sonic_wood_mm=1e3 * sol.x[sonicWood] if sonicWood is not None else np.nan,
        x_shock_mm=1e3 * 0.5 * (sol.x[sol.shock - 1] + sol.x[sol.shock]) if sol.shock is not None else np.nan,
        xi_onset=sol.xi(sol.onset), xi_sonic_hem=sol.xi(sonicHem), xi_sonic_wood=sol.xi(sonicWood),
        xi_shock=sol.xi(sol.shock),
        mach_exit_run=float(sol.mach_wood[-1] if sol.soundSpeedModel == "wood" else sol.mach_hem[-1]),
        mach_exit_hem=float(sol.mach_hem[-1]), mach_exit_wood=float(sol.mach_wood[-1]),
        mach_max_hem=float(sol.mach_hem.max()),
        sound_speed_model=sol.soundSpeedModel, outlet_boundary=sol.outletBoundary,
        outlet_misclassified_eq49=bool(sol.outletBoundary == "outlet" and sol.soundSpeedModel != "hem"
                                       and sol.mach_wood[-1] < 1.0 <= sol.mach_hem[-1]),
        # the outlet boundary imposes the back pressure only while the exit is subsonic with the speed of
        # sound of the run (driver._applyOutletBC); otherwise it is transparent: a choked, supersonic exit
        outlet_transparent_at_end=bool(sol.outletBoundary == "outlet"
                                       and (sol.mach_wood[-1] if sol.soundSpeedModel == "wood" else sol.mach_hem[-1]) >= 1.0),
        quality_exit=float(sol.quality[-1]), quality_max=float(sol.quality.max()),
        density_ratio_inlet_exit=float(sol.rho[0] / sol.rho[-1]),
        **sol.drift(),
    )
    for kind in ("verification", "validation"):
        ref = case.metric_reference(kind)
        if ref is not None:
            dev = pressure_deviation(sol, ref.path)
            row.update({f"{kind}_label": ref.label, f"{kind}_dp_median_pct": dev["median"],
                        f"{kind}_dp_mean_pct": dev["mean"], f"{kind}_dp_max_pct": dev["max"],
                        f"{kind}_points": dev["points"]})
    ref = case.metric_reference("verification")
    if ref is not None:  # deviation in the diverging section only
        xr, pr = reference_profile(ref.path)
        inside = (xr > sol.x[sol.throat]) & (xr <= sol.x[-1])
        if inside.any():
            deviation = 100 * np.abs(np.interp(xr[inside], sol.x, sol.p) - pr[inside]) / sol.p0
            row["verification_dp_div_median_pct"] = float(np.median(deviation))
            row["verification_dp_div_max_pct"] = float(deviation.max())
    refValidation = case.metric_reference("validation")
    if refValidation is not None:  # where the largest deviation from the measurements lies
        xr, pr = reference_profile(refValidation.path)
        inside = (xr >= sol.x[0]) & (xr <= sol.x[-1])
        deviation = np.abs(np.interp(xr[inside], sol.x, sol.p) - pr[inside])
        row["validation_dp_max_x_mm"] = 1e3 * float(xr[inside][np.argmax(deviation)])
        row["validation_measured_above_pct"] = 100 * float(np.mean(pr[inside] > np.interp(xr[inside], sol.x, sol.p)))
    phaseRefs = case.references("verification", "phase")
    if phaseRefs:  # liquid mass fraction against Cioffi et al.
        xr, yr = reference_profile(phaseRefs[0].path)
        inside = (xr >= sol.x[0]) & (xr <= sol.x[-1])
        deviation = np.abs(np.interp(xr[inside], sol.x, 1 - sol.quality) - yr[inside])
        row["phase_dy_median"], row["phase_dy_max"] = float(np.median(deviation)), float(deviation.max())
        row["phase_dy_max_x_mm"] = 1e3 * float(xr[inside][np.argmax(deviation)])
    if sol.shock is not None:  # movement of the shock over the saved steps of the last 10 % of the iterations
        positions = []
        for j in np.flatnonzero(sol.last_steps()):
            p = sol.history["Pressure"][:, j]
            downstream = np.arange(sol.throat, len(p) - 1)
            i = downstream[np.argmax(np.diff(p)[downstream])]
            positions.append(0.5 * (sol.x[i] + sol.x[i + 1]))
        row["shock_drift_mm"] = 1e3 * float(positions[-1] - positions[0])
    if sol.shock is not None and ref is not None:
        # shock of the reference: largest pressure rise between its points downstream of the throat
        xr, pr = reference_profile(ref.path)
        downstream = np.flatnonzero(xr[:-1] > sol.x[sol.throat])
        if downstream.size:
            j = downstream[np.argmax(np.diff(pr)[downstream])]
            row["x_shock_reference_mm"] = 1e3 * 0.5 * (xr[j] + xr[j + 1])
            row["shock_offset_mm"] = row["x_shock_mm"] - row["x_shock_reference_mm"]
            spacing = np.diff(sol.x)[sol.shock - 1]
            row["shock_offset_cells"] = 1e-3 * row["shock_offset_mm"] / spacing
    for i, (source, value) in enumerate(REFERENCE_MASS_FLOW.get(key, [])):
        row[f"mdot_reference{i}_source"], row[f"mdot_reference{i}"] = source, value
    return row


def summary(keys) -> pd.DataFrame:
    return pd.DataFrame([summary_row(k) for k in keys])
