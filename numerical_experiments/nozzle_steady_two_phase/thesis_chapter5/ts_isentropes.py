"""T-s diagrams for the introduction of Chapter 5: the inlet isentrope of every case, with the
saturation dome, the spinodals and the metastable region between them, as in Cioffi et al. (Fig. 7).

    python thesis_chapter5/ts_isentropes.py                  # HEOS, as the runs of Chapter 5
    python thesis_chapter5/ts_isentropes.py --library REFPROP

Writes Figures/thesis_chapter5/ts_isentropes_CO2.pdf (Lettieri, Petruccelli, Berana, Nakagawa) and
Figures/thesis_chapter5/ts_isentropes_water_R134a.pdf (Moby Dick, Zhu and Elbel).

Each case is a vertical line at s0 = s(p0, T0), or s(p0, y_V), from the inlet total state down to:
    the lowest pressure of the computed solution, if Results.pik exists (the expansion actually
    reached, i.e. before a shock or recompression);
    otherwise the outlet pressure of the configuration file (outlet boundary), drawn dashed;
    otherwise (transparent outlet, no results) p0/5, the seed of the linear initialization, dotted.
With results, the computed expansion path (s, T of every node at the last saved step) is drawn
solid over a thin dashed isentrope: the horizontal distance between them is the entropy produced
by friction and shocks. So run the simulations first, then this script, for the final figure.

Spinodals: the limits of mechanical stability, (dp/drho)_T = 0, of the Helmholtz equation of state,
evaluated inside the dome with an imposed phase, so that the library does not flash to equilibrium.
They are cached in thesis_chapter5/spinodal_<library>_<fluid>.csv. Near the triple point, the liquid
spinodal reaches negative pressures: it is still drawn, as the equation of state gives it.
"""

import argparse
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import CoolProp.CoolProp as CP
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cases import BASE, CASES, inlet_state, read_config, results_folder  # noqa: E402

from pyshockflow.post_processing import use_plot_style, LINE_COLORS  # noqa: E402

FIGURES = BASE / "Figures" / "thesis_chapter5"
GROUPS = {
    "CO2": ["L1_friction", "L5_friction", "P1", "P2", "P3", "P4", "B1", "B2", "B3", "NA_6b", "NA_7d", "NA_9b"],
    "water_R134a": ["MD_20d", "MD_120a", "ZE_2a", "ZE_10a"],
}
LABELS = {"L1_friction": "L1", "L5_friction": "L5"}


def state_of(library, fluid):
    return CP.AbstractState(library, fluid)


def saturation_dome(state, n=300):
    Tt, Tc = state.trivial_keyed_output(CP.iT_triple), state.trivial_keyed_output(CP.iT_critical)
    T = np.linspace(Tt + 0.01, Tc - 0.01, n)
    sL, sV = [], []
    for t in T:
        state.update(CP.QT_INPUTS, 0.0, t); sL.append(state.smass())
        state.update(CP.QT_INPUTS, 1.0, t); sV.append(state.smass())
    return T, np.array(sL), np.array(sV)


def spinodals(library, fluid, n=150):
    """(T, s) of the liquid and vapour spinodal, cached in a csv file."""
    cache = Path(__file__).resolve().parent / f"spinodal_{library}_{fluid}.csv"
    if cache.is_file():
        return pd.read_csv(cache)
    state = state_of(library, fluid)
    Tt, Tc = state.trivial_keyed_output(CP.iT_triple), state.trivial_keyed_output(CP.iT_critical)
    rhoc = state.trivial_keyed_output(CP.irhomass_critical)
    rows = []
    for T in np.linspace(Tt + 0.5, Tc - 0.05, n):
        state.update(CP.QT_INPUTS, 0.0, T); rhoL = state.rhomass()
        state.update(CP.QT_INPUTS, 1.0, T); rhoV = state.rhomass()
        for branch, phase, rhoFrom, rhoTo in (("liquid", CP.iphase_liquid, rhoL, rhoc), ("vapour", CP.iphase_gas, rhoV, rhoc)):
            state.specify_phase(phase)
            grid = np.linspace(rhoFrom, rhoTo, 400)
            dpdrho = []
            for r in grid:
                try:
                    state.update(CP.DmassT_INPUTS, r, T)
                    dpdrho.append(state.first_partial_deriv(CP.iP, CP.iDmass, CP.iT))
                except ValueError:
                    dpdrho.append(np.nan)
            dpdrho = np.array(dpdrho)
            sign = np.flatnonzero(np.sign(dpdrho[:-1]) * np.sign(dpdrho[1:]) < 0)
            if sign.size:
                i = sign[0]
                r = grid[i] - dpdrho[i] * (grid[i + 1] - grid[i]) / (dpdrho[i + 1] - dpdrho[i])
                state.update(CP.DmassT_INPUTS, r, T)
                rows.append(dict(branch=branch, T=T, rho=r, p=state.p(), s=state.smass()))
            state.unspecify_phase()
    df = pd.DataFrame(rows)
    df.to_csv(cache, index=False)
    return df


def end_pressure(case):
    results = results_folder(case) / "Results.pik"
    if results.is_file():
        with open(results, "rb") as file:
            r = pickle.load(file)
        return float(np.min(np.asarray(r["fluidStateHistory"]["Pressure"])[1:-1, -1])), "-"
    cfg = read_config(case)
    if cfg.get("BOUNDARY CONDITIONS", "BOUNDARY_CONDITION_RIGHT") == "outlet":
        return float(cfg.get("BOUNDARY CONDITIONS", "OUTLET_CONDITIONS_VALUES")), "--"
    return inlet_state(case)[0] / 5, ":"


def computed_path(state, case):
    """(s, T) of every interior node at the last saved step, or None without results."""
    results = results_folder(case) / "Results.pik"
    if not results.is_file():
        return None
    with open(results, "rb") as file:
        fs = pickle.load(file)["fluidStateHistory"]
    s, T = [], []
    for rho, p in zip(np.asarray(fs["Density"])[1:-1, -1], np.asarray(fs["Pressure"])[1:-1, -1]):
        try:
            state.update(CP.DmassP_INPUTS, rho, p)
            s.append(state.smass()); T.append(state.T())
        except ValueError:
            pass
    return np.array(s), np.array(T)


def isentrope(state, case):
    p0, second, kind = inlet_state(case)
    state.update(CP.PQ_INPUTS if kind == "Q" else CP.PT_INPUTS, p0, second)
    s0, T0 = state.smass(), state.T()
    pEnd, style = end_pressure(case)
    state.update(CP.PSmass_INPUTS, pEnd, s0)
    return s0, T0, state.T(), style


def draw(ax, library, fluid, cases, colors):
    state = state_of(library, fluid)
    T, sL, sV = saturation_dome(state)
    sp = spinodals(library, fluid)
    liq, vap = sp[sp.branch == "liquid"], sp[sp.branch == "vapour"]
    Tc = state.trivial_keyed_output(CP.iT_critical)
    state.specify_phase(CP.iphase_supercritical)
    state.update(CP.DmassT_INPUTS, state.trivial_keyed_output(CP.irhomass_critical), Tc)
    sc = state.smass()
    state.unspecify_phase()
    k = 1e-3  # J/(kg K) -> kJ/(kg K)
    ax.fill_betweenx(T, k * sL, k * np.interp(T, liq["T"], liq["s"]), color="0.88", lw=0, zorder=0)
    ax.fill_betweenx(T, k * np.interp(T, vap["T"], vap["s"]), k * sV, color="0.88", lw=0, zorder=0,
                     label="metastable region")
    ax.plot(k * np.r_[sL, sc, sV[::-1]], np.r_[T, Tc, T[::-1]], color="black", lw=1.2, label="saturation")
    ax.plot(k * np.r_[liq["s"], sc, vap["s"][::-1]], np.r_[liq["T"], Tc, vap["T"][::-1]],
            color="0.35", lw=1.0, ls="-.", label="spinodal")
    ax.plot(k * sc, Tc, "k*", ms=7, label="critical point")
    for case, color in zip(cases, colors):
        s0, T0, Tend, style = isentrope(state, case)
        path = computed_path(state, case)
        if path is None:
            ax.plot([k * s0, k * s0], [T0, Tend], color=color, ls=style, lw=1.4)
        else:  # computed expansion solid, its isentrope thin dashed: the gap is the entropy rise
            ax.plot([k * s0, k * s0], [T0, Tend], color=color, ls="--", lw=0.7)
            ax.plot(k * path[0], path[1], color=color, lw=1.4)
        ax.plot(k * s0, T0, "o", mfc="white", mec=color, ms=5)
        ax.annotate(LABELS.get(case, case).replace("_", "-"), (k * s0, T0), textcoords="offset points",
                    xytext=(3, 4), fontsize=7, color=color)
    ax.set_xlabel(r"Specific entropy $s$ (kJ/(kg K))")
    ax.set_ylabel(r"Temperature $T$ (K)")
    ax.set_title(fluid, fontsize=9)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--library", default="HEOS")
    args = parser.parse_args()
    use_plot_style()
    FIGURES.mkdir(parents=True, exist_ok=True)
    palette = list(LINE_COLORS) * 3

    fig, ax = plt.subplots(figsize=(6.2, 4.4))
    draw(ax, args.library, "CO2", GROUPS["CO2"], palette)
    ax.legend(loc="lower right", fontsize=7)
    fig.savefig(FIGURES / "ts_isentropes_CO2.pdf")

    fig, axs = plt.subplots(1, 2, figsize=(6.2, 3.4))
    draw(axs[0], args.library, "water", ["MD_20d", "MD_120a"], palette)
    draw(axs[1], args.library, "R134a", ["ZE_2a", "ZE_10a"], palette[2:])
    axs[1].set_ylabel("")
    axs[0].legend(loc="upper left", fontsize=6)
    fig.savefig(FIGURES / "ts_isentropes_water_R134a.pdf")
    print("written:", FIGURES / "ts_isentropes_CO2.pdf", FIGURES / "ts_isentropes_water_R134a.pdf")


if __name__ == "__main__":
    main()
