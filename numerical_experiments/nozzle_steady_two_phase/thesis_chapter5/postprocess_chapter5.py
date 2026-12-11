"""Post-processing of all Chapter 5 cases in one run: figures and one summary table.

Run from anywhere:
    python thesis_chapter5/postprocess_chapter5.py                 # every case with a Results.pik
    python thesis_chapter5/postprocess_chapter5.py B1 NA_9b        # selected cases
    python thesis_chapter5/postprocess_chapter5.py --no-figures    # summary table only

Per case, in Figures/thesis_chapter5/<case>/ (made by the tool's post-processing functions):
    pressure and Mach profiles at the last saved step, with the verification data (dashed)
    and validation data (markers) of cases.py; the liquid mass fraction for condensing
    expansions (s0 > s_crit), with reference data where they exist, or the vapour quality for
    flashing expansions (s0 < s_crit);
    residual history; convergence history (mass flow rate at inlet, throat, outlet).
For all cases together, in Figures/thesis_chapter5/:
    summary.csv        every number of the summary table, more columns than the thesis needs;
    summary_table.tex  booktabs table of the main columns, to paste into Chapter 5.

Definitions (also in README_AI_CONTEXT.md):
    mass flow rate        rho*u*A at the first interior node (inlet), the interior node of smallest
                          area (throat) and the last interior node (outlet), at the last saved step;
    mass flow spread      (max - min) of these three, divided by the throat value, in %;
    residual drop         log10 of the largest residual of the first five iterations over the
                          last residual, per equation (orders of magnitude);
    m_dot isentropic      frictionless HEM critical mass flow rate G* A_t on the inlet isentrope,
                          the value isentropic_choked starts from (an upper bound with friction);
    pressure deviation    |p_tool - p_ref| / p0 at the x of every reference point inside the
                          domain, mean, median and max, with p0 the inlet total pressure (the
                          median is not dominated by the few points near a shock);
    exit Mach numbers     at the last interior node, with the HEM speed of sound and with the
                          speed of sound of the run (wood for most Tammone cases); for an outlet
                          boundary, M_run < 1 <= M_HEM flags the misclassification of Eq. (4.9).
Wall-clock times are not stored by the tool: put them in thesis_chapter5/wall_times.csv
(columns case,wall_time_min), and the script adds them to the table.
"""

import argparse
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import CoolProp.CoolProp as CP
from scipy.optimize import minimize_scalar

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cases import BASE, CASES, REFERENCE_MASS_FLOW, existing, inlet_state, read_config, results_folder  # noqa: E402

from pyshockflow.fluid import FluidReal  # noqa: E402

FIGURES = BASE / "Figures" / "thesis_chapter5"


# ---------------------------------------------------------------------------------- loading
def load_results(case):
    path = results_folder(case) / "Results.pik"
    if not path.is_file():
        return None
    with open(path, "rb") as file:
        return pickle.load(file)


def fluid_models(case):
    """The fluid model of the run, and one with the HEM speed of sound for the exit check."""
    cfg = read_config(case)
    name = cfg.get("FLUID", "FLUID_NAME")
    library = cfg.get("FLUID", "FLUID_LIBRARY")
    method = cfg.get("FLUID", "FLUID_PROPERTY_EXTRACTION_METHOD", fallback="abstractstate_v2").lower()
    model = cfg.get("FLUID", "TWO_PHASE_SOUND_SPEED_MODEL", fallback="hem").lower()
    run = FluidReal(name, library, method, False, model)
    hem = run if model == "hem" else FluidReal(name, library, method, False, "hem")
    return run, hem, model


# ---------------------------------------------------------------------------------- metrics
def phase_change(case):
    """'condensation' if the inlet isentrope passes the critical point on the vapour side
    (s0 > s_crit), so that liquid forms; 'flashing' otherwise, so that vapour forms."""
    cfg = read_config(case)
    state = CP.AbstractState(cfg.get("FLUID", "FLUID_LIBRARY"), cfg.get("FLUID", "FLUID_NAME"))
    p0, second, kind = inlet_state(case)
    state.update(CP.PQ_INPUTS if kind == "Q" else CP.PT_INPUTS, p0, second)
    s0 = state.smass()
    state.specify_phase(CP.iphase_supercritical)
    state.update(CP.DmassT_INPUTS, state.trivial_keyed_output(CP.irhomass_critical),
                 state.trivial_keyed_output(CP.iT_critical))
    return "condensation" if s0 > state.smass() else "flashing"


def isentropic_critical_mass_flux(case):
    """G* on the isentrope of the inlet total state, with the library of the run (CoolProp)."""
    cfg = read_config(case)
    state = CP.AbstractState(cfg.get("FLUID", "FLUID_LIBRARY"), cfg.get("FLUID", "FLUID_NAME"))
    p0, second, kind = inlet_state(case)
    state.update(CP.PQ_INPUTS if kind == "Q" else CP.PT_INPUTS, p0, second)
    s0, h0 = state.smass(), state.hmass()
    pLow = max(1.05 * state.trivial_keyed_output(CP.iP_triple), 0.01 * p0)

    def minus_g(p):
        try:
            state.update(CP.PSmass_INPUTS, p, s0)
            dh = h0 - state.hmass()
            return -state.rhomass() * np.sqrt(2.0 * dh) if dh > 0 else 0.0
        except ValueError:
            return 0.0

    grid = np.geomspace(0.999 * p0, pLow, 400)
    g = np.array([-minus_g(p) for p in grid])
    k = int(np.argmax(g))
    lo, hi = grid[min(k + 1, len(grid) - 1)], grid[max(k - 1, 0)]
    best = minimize_scalar(minus_g, bounds=(lo, hi), method="bounded", options={"xatol": 1e-3 * (hi - lo)})
    return -best.fun, best.x


def pressure_deviation(x, p, refPath, p0):
    ref = pd.read_csv(BASE / refPath)
    xr, pr = ref.iloc[:, 0].to_numpy(), ref.iloc[:, 1].to_numpy()
    inside = (xr >= x[0]) & (xr <= x[-1])
    if not inside.any():
        return np.nan, np.nan, np.nan, 0
    dev = np.abs(np.interp(xr[inside], x, p) - pr[inside]) / p0
    return 100 * dev.mean(), 100 * np.median(dev), 100 * dev.max(), int(inside.sum())


def case_metrics(case, results):
    meta = CASES[case]
    cfg = read_config(case)
    x = results["meshData"]["xMeshNodes"][1:-1]
    area = results["meshData"]["deviceAreaAtMeshNodes"][1:-1]
    state = {k: np.asarray(v)[1:-1, -1] for k, v in results["fluidStateHistory"].items()}
    rho, u, p = state["Density"], state["Velocity"], state["Pressure"]
    mdot = rho * u * area
    throat = int(np.argmin(area))
    mIn, mThroat, mOut = mdot[0], mdot[throat], mdot[-1]
    p0 = inlet_state(case)[0]

    run, hem, model = fluid_models(case)
    pe, rhoe, ue = np.atleast_1d(p[-1]), np.atleast_1d(rho[-1]), np.atleast_1d(u[-1])
    machRun = float((np.abs(ue) / run.computeSoundSpeed_p_rho(pe, rhoe))[0])
    machHem = float((np.abs(ue) / hem.computeSoundSpeed_p_rho(pe, rhoe))[0])
    outletBC = cfg.get("BOUNDARY CONDITIONS", "BOUNDARY_CONDITION_RIGHT")

    gStar, pStar = isentropic_critical_mass_flux(case)
    mIsentropic = gStar * area[throat]

    rh = {k: np.asarray(v, dtype=float) for k, v in results["residualHistory"].items()}
    drop = {eq: float(np.log10(np.max(rh[eq][:5]) / rh[eq][-1])) for eq in ("Mass", "Momentum", "Energy")}

    row = dict(
        case=case,
        group=meta["group"],
        phase_change=phase_change(case),
        nodes=len(x),
        iterations=int(results["iterIdxHistory"][-1]),
        simulated_time_s=float(results["timeHistory"][-1]),
        residual_drop_mass=drop["Mass"],
        residual_drop_momentum=drop["Momentum"],
        residual_drop_energy=drop["Energy"],
        mdot_inlet=mIn,
        mdot_throat=mThroat,
        mdot_outlet=mOut,
        mdot_spread_pct=100 * (max(mIn, mThroat, mOut) - min(mIn, mThroat, mOut)) / abs(mThroat),
        mdot_isentropic_HEM=mIsentropic,
        mdot_tool_over_isentropic=mThroat / mIsentropic,
        p_critical_isentropic=pStar,
        p_exit=float(p[-1]),
        p_min=float(p.min()),
        mach_exit_run=machRun,
        mach_exit_HEM=machHem,
        sound_speed_model=model,
        outlet_boundary=outletBC,
        outlet_misclassified_eq49=bool(outletBC == "outlet" and machRun < 1.0 <= machHem),
    )
    ref = REFERENCE_MASS_FLOW.get(case)
    if ref is not None:
        row["mdot_reference"], row["mdot_reference_source"] = ref
        row["mdot_deviation_pct"] = 100 * (mThroat - ref[0]) / ref[0]
    for kind in ("verification", "validation"):
        for i, (path, label) in enumerate(existing(meta[kind])):
            mean, median, worst, n = pressure_deviation(x, p, path, p0)
            row[f"{kind}{i}_label"] = label
            row[f"{kind}{i}_dp_mean_pct"] = mean
            row[f"{kind}{i}_dp_median_pct"] = median
            row[f"{kind}{i}_dp_max_pct"] = worst
            row[f"{kind}{i}_points"] = n
    return row


# ---------------------------------------------------------------------------------- figures
def case_figures(case):
    # imported here, so that --no-figures needs no matplotlib backend
    from pyshockflow.post_processing import (
        VandVSpec, generate_fluid_state_var_profile_figs,
        generate_residual_history_figs, generate_convergence_history_figs,
    )
    import matplotlib.pyplot as plt

    meta, folder, out = CASES[case], str(results_folder(case)), FIGURES / case
    ver, val = existing(meta["verification"]), existing(meta["validation"])
    common = dict(resultsFolders=[folder], iterationIndexes=[-1], showNozzleGeometry=True,
                  figuresFolder=out, simulationLegendLabels=["PyShockFlow"])
    generate_fluid_state_var_profile_figs(
        fluidStateVarNames=["Pressure"],
        verificationData=VandVSpec(paths={"Pressure": [p for p, _ in ver]},
                                   legend_labels={"Pressure": [l for _, l in ver]}) if ver else None,
        validationData=VandVSpec(paths={"Pressure": [p for p, _ in val]},
                                 legend_labels={"Pressure": [l for _, l in val]}) if val else None,
        **common)
    generate_fluid_state_var_profile_figs(fluidStateVarNames=["Mach"], showPhases=True, **common)
    # condensing expansions: liquid mass fraction; flashing expansions: vapour quality
    if phase_change(case) == "condensation":
        lmf = existing(meta.get("verificationLiquidMassFraction", []))
        generate_fluid_state_var_profile_figs(
            fluidStateVarNames=["LiquidMassFraction"],
            verificationData=VandVSpec(paths={"LiquidMassFraction": [p for p, _ in lmf]},
                                       legend_labels={"LiquidMassFraction": [l for _, l in lmf]}) if lmf else None,
            **common)
    else:
        generate_fluid_state_var_profile_figs(fluidStateVarNames=["Quality"], **common)
    generate_residual_history_figs([folder], figuresFolder=out)
    generate_convergence_history_figs([folder], figuresFolder=out)
    plt.close("all")


# ---------------------------------------------------------------------------------- table
def latex_table(df):
    def f(v, fmt):
        return "" if (v is None or (isinstance(v, float) and np.isnan(v))) else format(v, fmt)

    lines = [
        r"\begin{tabular}{@{}lrrrrrrrrrr@{}}", r"\toprule",
        r"Case & Nodes & Iter. & Wall (min) & Res.\ drop & $\Delta\dot m_{\mathrm{in-out}}$ (\%)"
        r" & $\dot m$ & $\dot m_{\mathrm{is}}$ & $\Delta\dot m_{\mathrm{ref}}$ (\%)"
        r" & $|\Delta p|/p_0$ ver.\ (\%) & $|\Delta p|/p_0$ val.\ (\%) \\",
        r"\midrule",
    ]
    for _, r in df.iterrows():
        ver = f"{f(r.get('verification0_dp_mean_pct'), '.1f')} / {f(r.get('verification0_dp_max_pct'), '.1f')}"
        val = f"{f(r.get('validation0_dp_mean_pct'), '.1f')} / {f(r.get('validation0_dp_max_pct'), '.1f')}"
        name = r["case"].replace("_", "\\_")
        lines.append(
            f"{name} & {r['nodes']} & {r['iterations']} & {f(r.get('wall_time_min'), '.0f')}"
            f" & {f(r['residual_drop_mass'], '.1f')} & {f(r['mdot_spread_pct'], '.2f')}"
            f" & {f(r['mdot_throat'], '.4g')} & {f(r['mdot_isentropic_HEM'], '.4g')}"
            f" & {f(r.get('mdot_deviation_pct'), '.1f')} & {ver} & {val} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("cases", nargs="*", help=f"cases to process (default: all with results): {', '.join(CASES)}")
    parser.add_argument("--no-figures", action="store_true")
    args = parser.parse_args()
    unknown = set(args.cases) - set(CASES)
    if unknown:
        parser.error(f"unknown case(s): {', '.join(sorted(unknown))}")

    rows = []
    for case in args.cases or CASES:
        results = load_results(case)
        if results is None:
            print(f"{case:10s} no Results.pik in {results_folder(case)}; stop the run with Ctrl+C to assemble it.")
            continue
        print(f"{case:10s} processing")
        rows.append(case_metrics(case, results))
        if not args.no_figures:
            case_figures(case)
    if not rows:
        return
    df = pd.DataFrame(rows)
    wallTimes = Path(__file__).resolve().parent / "wall_times.csv"
    if wallTimes.is_file():
        df = df.merge(pd.read_csv(wallTimes), on="case", how="left")
    FIGURES.mkdir(parents=True, exist_ok=True)
    df.to_csv(FIGURES / "summary.csv", index=False)
    (FIGURES / "summary_table.tex").write_text(latex_table(df))
    print(df[["case", "nodes", "iterations", "residual_drop_mass", "mdot_spread_pct", "mdot_throat",
              "mdot_isentropic_HEM", "mach_exit_run", "mach_exit_HEM", "outlet_misclassified_eq49"]].to_string(index=False))
    print(f"\nwritten: {FIGURES / 'summary.csv'} and {FIGURES / 'summary_table.tex'}")


if __name__ == "__main__":
    main()
