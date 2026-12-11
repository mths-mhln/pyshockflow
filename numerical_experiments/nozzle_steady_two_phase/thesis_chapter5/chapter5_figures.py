"""Compact figures and tables of Chapter 5: all 18 cases in three figures and three tables,
so that the chapter needs no figure per case (those of postprocess_chapter5.py can go to an
appendix, or stay out of the report).

    python thesis_chapter5/postprocess_chapter5.py --no-figures   # first: summary.csv
    python thesis_chapter5/chapter5_figures.py

Writes to Figures/thesis_chapter5/:
    pressure_cioffi.pdf    p/p0 along the nozzle for the cases of Cioffi et al. (L, P, B), and
                           the liquid mass fraction of L1 and L5;
    pressure_tammone.pdf   p/p0 for the cases of Tammone (NA, ZE, MD), and their vapour quality;
    convergence.pdf        mass residual and mass flow imbalance against the iteration, all cases;
    table_results.tex      iterations, wall time, residual drop, mass flow and pressure deviations;
    table_mass_flow.tex    mass flow rates of the tool against those the sources report.
In the pressure figures, the band around a profile is the range of the pressure over the saved
steps of the last 10 % of the iterations: a wide band means that the solution still changed.
The nozzle contour is drawn in grey, not to scale, on an axis of its own.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cases import BASE, CASES, existing, inlet_state  # noqa: E402
from postprocess_chapter5 import FIGURES, fluid_models, load_results, phase_change  # noqa: E402

from pyshockflow.post_processing import use_plot_style, LINE_COLORS  # noqa: E402

LAST_FRACTION = 0.1  # part of the iterations over which the band of a profile is taken
FAMILIES = {  # colour of each set of cases in the convergence figure, in the order of the chapter
    "Lettieri": ["L1_smooth", "L1_friction", "L5_smooth", "L5_friction"],
    "Petruccelli": ["P1", "P2", "P3", "P4"],
    "Berana": ["B1", "B2", "B3"],
    "Nakagawa": ["NA_6b", "NA_7d", "NA_9b"],
    "Zhu and Elbel": ["ZE_2a", "ZE_10a"],
    "Moby Dick": ["MD_20d", "MD_120a"],
}


# ---------------------------------------------------------------------------------- data
def profiles(case):
    """x (mm), p/p0 at the last saved step and its range over the last 10 % of the iterations,
    density and the results, all at the interior nodes."""
    results = load_results(case)
    x = results["meshData"]["xMeshNodes"][1:-1] * 1e3
    p0 = inlet_state(case)[0]
    p = np.asarray(results["fluidStateHistory"]["Pressure"])[1:-1] / p0
    iters = np.asarray(results["iterIdxHistory"])
    last = iters >= (1 - LAST_FRACTION) * iters[-1]
    return dict(x=x, p=p[:, -1], pLow=p[:, last].min(axis=1), pHigh=p[:, last].max(axis=1),
                rho=np.asarray(results["fluidStateHistory"]["Density"])[1:-1, -1], p0=p0, results=results)


def quality(case, prof):
    """Vapour quality. The quality function of the tool gives 0 for every single-phase state, so
    that single-phase states are set here: vapour (1) for a condensing expansion, liquid (0) for
    a flashing one; this holds for all cases of the chapter, which stay on one side of the
    critical point."""
    run = fluid_models(case)[0]
    p, rho = prof["p"] * prof["p0"], prof["rho"]
    q = np.asarray(run.computeQuality_p_rho(p, rho), dtype=float)
    single = ~np.asarray(run.computeTwoPhaseMask_p_rho(p, rho), dtype=bool)
    q[single] = 1.0 if phase_change(case) == "condensation" else 0.0
    return q


def reference(path, p0=1.0):
    ref = pd.read_csv(BASE / path)
    order = np.argsort(ref.iloc[:, 0].to_numpy(), kind="stable")
    return ref.iloc[:, 0].to_numpy()[order] * 1e3, ref.iloc[:, 1].to_numpy()[order] / p0


# ---------------------------------------------------------------------------------- drawing
def contour(ax, results):
    """Nozzle contour as a grey silhouette in the lower part of the panel, not to scale."""
    geometry = results["deviceGeometryData"]
    xc, yc = np.asarray(geometry["deviceX"]) * 1e3, np.asarray(geometry["deviceY"]) * 1e3
    axc = ax.twinx()
    axc.fill_between(xc, 0, yc, color="0.88", linewidth=0)
    axc.plot(xc, yc, color="0.45", linewidth=1.8)
    axc.set_ylim(0, yc.max() / 0.3)
    axc.set_yticks([])
    axc.minorticks_off()
    ax.tick_params(which="both", right=False)
    ax.set_zorder(axc.get_zorder() + 1)
    ax.patch.set_visible(False)


def pressure_panel(ax, title, runs, verification=(), validation=(), band=True, legend="upper right"):
    """runs: [(case, label)], each in the next colour; verification: [(path, label)] as black
    lines; validation: [(path, label)] as black markers. A label of None keeps it out of the legend."""
    for i, (case, label) in enumerate(runs):
        prof = profiles(case)
        color = LINE_COLORS[i]
        if band:
            ax.fill_between(prof["x"], prof["pLow"], prof["pHigh"], color=color, alpha=0.25, linewidth=0)
        ax.plot(prof["x"], prof["p"], color=color, label=label, zorder=3)
    # reference i belongs to run i, or to the only run
    for i, (path, label) in enumerate(verification):
        x, p = reference(path, inlet_state(runs[min(i, len(runs) - 1)][0])[0])
        ax.plot(x, p, color="black", linewidth=1.0, linestyle=("--", "-.", ":")[i % 3] if label else "--",
                label=label, zorder=4)
    for i, (path, label, marker) in enumerate(validation):
        x, p = reference(path, inlet_state(runs[min(i, len(runs) - 1)][0])[0])
        ax.plot(x, p, color="black", linestyle="none", marker=marker, markersize=3.5,
                markerfacecolor="white", markeredgewidth=0.8, label=label, zorder=5)
    contour(ax, prof["results"])
    ax.set_title(title, loc="left", fontsize=plt.rcParams["axes.labelsize"])
    ax.set_ylim(0, 1.05)
    ax.legend(loc=legend, fontsize=6.5, handlelength=2.0, borderpad=0.3, labelspacing=0.25)


def pressure_cioffi():
    fig, axes = plt.subplots(3, 2, figsize=(6.2, 7.6), sharey=False)
    ver, val = "verification_data", "validation_data"
    for ax, n in zip(axes[0], (1, 5)):
        pressure_panel(
            ax, f"({'ab'[n == 5]}) L{n}",
            [(f"L{n}_friction", "PyShockFlow, friction"), (f"L{n}_smooth", "PyShockFlow, smooth")],
            [(f"{ver}/lettieri/L{n}_friction__pressure.csv", "Cioffi et al., friction"),
             (f"{ver}/lettieri/L{n}_smooth__pressure.csv", "Cioffi et al., smooth")],
            [(f"{val}/lettieri/L{n}_friction__pressure.csv", "Lettieri et al. (exp.)", "s")])
    for ax, (letter, a, b) in zip(axes[1], (("c", 1, 2), ("d", 3, 4))):
        pressure_panel(
            ax, f"({letter}) P{a}, P{b}", [(f"P{a}", f"P{a}"), (f"P{b}", f"P{b}")],
            [(f"{ver}/petruccelli/P{a}_friction__pressure.csv", "Cioffi et al."),
             (f"{ver}/petruccelli/P{b}_friction__pressure.csv", None)])
    pressure_panel(
        axes[2, 0], "(e) B1, B2, B3", [("B1", "B1"), ("B2", "B2"), ("B3", "B3")],
        [(f"{ver}/berana/B{n}_friction__pressure.csv", "Cioffi et al." if n == 1 else None) for n in (1, 2, 3)],
        [(f"{val}/berana/B{n}_pressure.csv", "Berana et al. (exp.)" if n == 1 else None, "s") for n in (1, 2, 3)],
        legend="center left")
    # (f) liquid mass fraction of the friction runs of Lettieri
    ax = axes[2, 1]
    for i, n in enumerate((1, 5)):
        case = f"L{n}_friction"
        prof = profiles(case)
        ax.plot(prof["x"], 1 - quality(case, prof), color=LINE_COLORS[i], label=f"L{n}, friction", zorder=3)
    for n in (1, 5):
        for path, _ in existing(CASES[f"L{n}_friction"]["verificationLiquidMassFraction"]):
            x, y = reference(path)
            ax.plot(x, y, color="black", linewidth=1.0, linestyle="--", label="Cioffi et al." if n == 1 else None, zorder=4)
    contour(ax, prof["results"])
    ax.set_title("(f) L1, L5", loc="left", fontsize=plt.rcParams["axes.labelsize"])
    ax.set_ylabel(r"Liquid mass fraction $y_\mathrm{L}$ (-)")
    ax.legend(loc="upper left", fontsize=6.5, handlelength=2.0, borderpad=0.3, labelspacing=0.25)
    for ax in axes.flat:
        ax.set_xlabel(r"Axial position $x$ (mm)")
    for ax in axes[:, 0].tolist() + axes[:2, 1].tolist():
        ax.set_ylabel(r"Pressure $p/p_0$ (-)")
    return fig


def pressure_tammone():
    fig, axes = plt.subplots(4, 2, figsize=(6.2, 9.4))
    panels = [("NA_6b", "(a) NA-6b"), ("NA_7d", "(b) NA-7d"), ("NA_9b", "(c) NA-9b"),
              ("ZE_2a", "(d) ZE-2"), ("ZE_10a", "(e) ZE-10"), ("MD_20d", "(f) MD-20d"), ("MD_120a", "(g) MD-120a")]
    for ax, (case, title) in zip(axes.flat, panels):
        ver = existing(CASES[case]["verification"])
        val = [(path, label, "s") for path, label in existing(CASES[case]["validation"])]
        pressure_panel(ax, title, [(case, "PyShockFlow")], ver, val,
                       legend="center left" if case.startswith("ZE") else "upper right")
    # (h) vapour quality of all cases against x/L, one colour per set, one line style per case
    ax = axes[3, 1]
    styles = ("-", "--", ":")
    for color, family in zip((LINE_COLORS[0], LINE_COLORS[2], LINE_COLORS[5]), ("Nakagawa", "Zhu and Elbel", "Moby Dick")):
        for style, case in zip(styles, FAMILIES[family]):
            prof = profiles(case)
            xi = (prof["x"] - prof["x"][0]) / (prof["x"][-1] - prof["x"][0])
            ax.plot(xi, quality(case, prof), color=color, linestyle=style, linewidth=1.1,
                    label=dict(panels)[case][4:])
    ax.set_title("(h) vapour quality", loc="left", fontsize=plt.rcParams["axes.labelsize"])
    ax.set_xlabel(r"Normalised position $(x - x_\mathrm{in})/L$ (-)")
    ax.set_ylabel(r"Vapour quality $x$ (-)")
    ax.legend(loc="upper left", fontsize=6.5, ncol=2, handlelength=2.0, borderpad=0.3, labelspacing=0.25)
    for ax in axes.flat[:7]:
        ax.set_xlabel(r"Axial position $x$ (mm)")
        ax.set_ylabel(r"Pressure $p/p_0$ (-)")
    return fig


def drift(case):
    """Change of the solution over the saved steps of the last 10 % of the iterations: the largest
    pressure range over the nodes (in p0), and the range of the mass flow rate at the inlet and at
    the throat (in the final throat value)."""
    prof = profiles(case)
    results = prof["results"]
    iters = np.asarray(results["iterIdxHistory"])
    last = iters >= (1 - LAST_FRACTION) * iters[-1]
    area = results["meshData"]["deviceAreaAtMeshNodes"][1:-1]
    mdot = (np.asarray(results["fluidStateHistory"]["Density"])[1:-1, last]
            * np.asarray(results["fluidStateHistory"]["Velocity"])[1:-1, last] * area[:, None])
    throat = int(np.argmin(area))
    ref = abs(mdot[throat, -1])
    return dict(case=case, steps=int(last.sum()), p_drift=float(np.max(prof["pHigh"] - prof["pLow"])),
                mdot_throat_drift=float(np.ptp(mdot[throat]) / ref), mdot_inlet_drift=float(np.ptp(mdot[0]) / ref))


def convergence():
    """(a) mass residual over its largest value of the first five iterations; (b) drift of the
    solution over the last 10 % of the iterations, per case. One colour per set of cases."""
    fig, (axr, axd) = plt.subplots(1, 2, figsize=(6.2, 2.9), gridspec_kw=dict(width_ratios=(1, 1.15)))
    rows, labels = [], []
    for color, (family, cases) in zip(LINE_COLORS, FAMILIES.items()):
        for j, case in enumerate(cases):
            results = load_results(case)
            if results is None:
                continue
            res = np.asarray(results["residualHistory"]["Mass"], dtype=float)
            axr.semilogy(np.arange(1, len(res) + 1), res / res[:5].max(), color=color, linewidth=0.7,
                         label=family if j == 0 else None)
            d = drift(case)
            k = len(rows)
            rows.append(d)
            labels.append(case.replace("_", "-").replace("-smooth", " s").replace("-friction", " f"))
            axd.semilogy(k, max(d["p_drift"], 1e-6), "o", color=color, markersize=4)
            axd.semilogy(k, max(d["mdot_throat_drift"], 1e-6), "s", color=color, markersize=4,
                         markerfacecolor="white", markeredgewidth=0.9)
            axd.semilogy(k, max(d["mdot_inlet_drift"], 1e-6), "^", color=color, markersize=4,
                         markerfacecolor="white", markeredgewidth=0.9)
    axr.set_title("(a) residual of the mass equation", loc="left", fontsize=plt.rcParams["axes.labelsize"])
    axr.set_ylabel(r"$R_\rho / R_{\rho,\max}$ (-)")
    axr.set_xscale("log")
    axr.set_xlabel("Iteration (-)")
    axr.legend(loc="lower left", fontsize=6.5, borderpad=0.3, labelspacing=0.25)
    axd.set_title("(b) change over the last 10 % of the iterations", loc="left", fontsize=plt.rcParams["axes.labelsize"])
    axd.set_ylabel("Relative change (-)")
    axd.set_xticks(range(len(labels)), labels, rotation=90, fontsize=6.5)
    axd.tick_params(axis="x", which="both", top=False, bottom=False)
    axd.minorticks_off()
    for marker, fill, label in (("o", "0.3", r"pressure, $\max_x \Delta p / p_0$"),
                                ("s", "white", r"mass flow, throat"), ("^", "white", r"mass flow, inlet")):
        axd.plot([], [], marker, color="0.3", markerfacecolor=fill, markersize=4, label=label)
    axd.legend(loc="upper left", fontsize=6.5, borderpad=0.3, labelspacing=0.25)
    pd.DataFrame(rows).to_csv(FIGURES / "drift.csv", index=False)
    return fig


# ---------------------------------------------------------------------------------- tables
def _f(v, fmt):
    return "--" if v is None or (isinstance(v, float) and np.isnan(v)) else format(v, fmt)


def table_results(df):
    """One row per case: settings that differ between cases, cost, convergence and deviations."""
    lines = [
        r"\begin{tabular}{@{}lrrrrrrrr@{}}", r"\toprule",
        r"Case & Nodes & Iter. & Wall & Res. & $\Delta\dot m$ & $\dot m/\dot m_\mathrm{is}$"
        r" & $|\Delta p|/p_0$ ver. & $|\Delta p|/p_0$ val. \\",
        r" & & & (min) & drop & (\%) & (-) & med./max (\%) & med./max (\%) \\",
        r"\midrule",
    ]
    for family, cases in FAMILIES.items():
        for case in cases:
            r = df[df.case == case]
            if r.empty:
                continue
            r = r.iloc[0]
            ver = f"{_f(r.get('verification0_dp_median_pct'), '.1f')} / {_f(r.get('verification0_dp_max_pct'), '.1f')}"
            val = f"{_f(r.get('validation0_dp_median_pct'), '.1f')} / {_f(r.get('validation0_dp_max_pct'), '.1f')}"
            lines.append(
                f"{case.replace('_', '-')} & {r['nodes']} & {r['iterations']} & {_f(r.get('wall_time_min'), '.1f')}"
                f" & {_f(r['residual_drop_mass'], '.1f')} & {_f(r['mdot_spread_pct'], '.1f')}"
                f" & {_f(r['mdot_tool_over_isentropic'], '.3f')} & {ver} & {val} \\\\")
        lines.append(r"\midrule" if family != "Moby Dick" else r"\bottomrule")
    lines.append(r"\end{tabular}")
    return "\n".join(lines)


# Mass flow rates reported by the sources, with the column they come from. Lettieri: Cioffi et al.
# (2025, Table 3: their 1D HEM with the HLL scheme, and the 2D CFD of Romei and Persico with the
# mixture model), for the half channel, so that the tool (full height 2y) gives twice these values.
# Nakagawa and Zhu and Elbel: Tammone (2023, Tables 3.8 and 3.9), in kg/s.
REFERENCES = {
    "L1_friction": [("Cioffi et al., 1D HEM (HLL)", 29.41), ("Romei and Persico, 2D CFD", 29.43)],
    "L5_friction": [("Cioffi et al., 1D HEM (HLL)", 48.50), ("Romei and Persico, 2D CFD", 48.94)],
    "NA_6b": [("Tammone, 1D HEM isentropic", 0.02530), ("Tammone, 1D HEM Richardson", 0.02134),
              ("Tammone, 1D HEM Friedel", 0.02438), ("Romei and Persico, 2D CFD smooth", 0.02496),
              ("Romei and Persico, 2D CFD rough", 0.02226)],
    "NA_9b": [("Tammone, 1D HEM isentropic", 0.03256), ("Tammone, 1D HEM Richardson", 0.02788),
              ("Tammone, 1D HEM Friedel", 0.03215), ("Romei and Persico, 2D CFD smooth", 0.03234),
              ("Romei and Persico, 2D CFD rough", 0.02832)],
    "ZE_2a": [("Tammone, 1D HEM isentropic", 0.00804), ("Tammone, 1D HEM Richardson", 0.00804),
              ("Tammone, 1D DEM0 Richardson", 0.01593), ("Zhu and Elbel (exp.)", 0.0157)],
}


def table_mass_flow(df):
    """Mass flow rates of the tool against those the sources report. For the run with friction, the
    value at the throat node and, in brackets, the range over the inlet, throat and outlet nodes,
    which differ by the discretization error. Ratios are taken to the frictionless (isentropic) HEM
    value of the same source, so that the depth of a planar nozzle drops out; for the tool this is
    G* A_t on the inlet isentrope, and for Lettieri, where the sources give none, that of the tool."""
    lines = [r"\begin{tabular}{@{}llrr@{}}", r"\toprule",
             r"Case & Model & $\dot m$ & $\dot m/\dot m_\mathrm{is}$ (-) \\", r"\midrule"]
    for case, refs in REFERENCES.items():
        r = df[df.case == case]
        if r.empty:
            continue
        r = r.iloc[0]
        scale = 0.5 if case.startswith("L") else 1.0  # Lettieri: half channel, as Cioffi et al.
        unit = r"kg/(s\,m)" if case.startswith(("L", "NA")) else "kg/s"
        nodes = scale * np.array([r["mdot_inlet"], r["mdot_throat"], r["mdot_outlet"]])
        mIs = scale * r["mdot_isentropic_HEM"]
        lines.append(f"{case.replace('_friction', '').replace('_', '-')} & PyShockFlow, isentropic"
                     f" & {mIs:.4g} {unit} & 1.000 \\\\")
        lines.append(f" & PyShockFlow, friction & {nodes[1]:.4g} ({nodes.min():.4g}--{nodes.max():.4g}) {unit}"
                     f" & {nodes[1] / mIs:.3f} ({nodes.min() / mIs:.3f}--{nodes.max() / mIs:.3f}) \\\\")
        isentropic = next((v for s, v in refs if "isentropic" in s), mIs)
        for source, value in refs:
            unitRef = r"kg/(s\,m)" if case.startswith("L") else "kg/s"
            lines.append(f" & {source} & {value:.4g} {unitRef} & {value / isentropic:.3f} \\\\")
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    lines.append(r"\end{tabular}")
    return "\n".join(lines)


# Reference data of every set of cases, for the case table: (source of the data, its type).
FAMILY_REFERENCES = {
    "Lettieri": r"Lettieri et al.\ \cite{lettieri2018} (exp.); Cioffi et al.\ \cite{cioffi2025} (1D HEM)",
    "Petruccelli": r"Cioffi et al.\ \cite{cioffi2025} (1D HEM)",
    "Berana": r"Berana et al.\ \cite{berana2009} (exp.); Cioffi et al.\ \cite{cioffi2025} (1D HEM)",
    "Nakagawa": r"Nakagawa et al.\ \cite{nakagawa2009} (exp.); Tammone \cite{tammone2023} (1D HEM)",
    "Zhu and Elbel": r"Zhu and Elbel \cite{zhu2019} (exp.); Tammone \cite{tammone2023} (1D HEM)",
    "Moby Dick": r"Super Moby Dick \cite{delorenzo2017} (exp.); Tammone \cite{tammone2023} (1D DEM)",
}


def table_cases():
    """Operating conditions and numerical settings of every case, read from its configuration file."""
    from cases import read_config
    lines = [
        r"\begin{tabular}{@{}llrrrlrlccrr@{}}", r"\toprule",
        r"Case & Fluid & $p_0$ & $T_0$ or $x_0$ & $p_\mathrm{out}$ & Area & $N$ & Init. & EF & LM"
        r" & $k_\mathrm{s}$ & CFL \\",
        r" & & (bar) & (K) or (-) & (bar) & & & & & & ($\mu$m) & \\", r"\midrule",
    ]
    for family, cases in FAMILIES.items():
        lines.append(rf"\multicolumn{{12}}{{@{{}}l}}{{\textit{{{FAMILY_REFERENCES[family]}}}}} \\")
        for case in cases:
            cfg = read_config(case)
            get = lambda section, key, fallback="": cfg.get(section, key, fallback=fallback).strip()  # noqa: E731
            p0, second, kind = inlet_state(case)
            outlet = get("BOUNDARY CONDITIONS", "OUTLET_CONDITIONS_VALUES")
            friction = get("NUMERICS", "WALL_FRICTION_MODELLING_BOOL") == "True"
            roughness = float(get("NUMERICS", "DEVICE_SURFACE_ROUGHNESS", "0") or 0) * 1e6 if friction else None
            yes = lambda key: r"\checkmark" if get("NUMERICS", key) == "True" else "--"  # noqa: E731
            fluid = get("FLUID", "FLUID_NAME").replace("CO2", "CO$_2$")
            state = f"{second:.2f}" + ("" if kind == "T" else r"$^\ast$")  # * marks an inlet quality
            pOut = f"{float(outlet) / 1e5:.2f}" if outlet else "--"
            lines.append(
                f"{case.replace('_', '-')} & {fluid} & {p0 / 1e5:.2f} & {state} & {pOut}"
                f" & {'planar' if get('GEOMETRY', 'DEVICE_TOPOLOGY') == 'planar' else 'axisym.'}"
                f" & {get('MESH', 'NUM_MESH_NODES')}"
                f" & {'isentr.' if get('INITIAL CONDITIONS', 'INITIALIZATION') == 'isentropic_choked' else 'linear'}"
                f" & {yes('ENTROPY_FIX_ACTIVE_BOOL')} & {yes('LOW_MACH_FIX_BOOL')}"
                f" & {'--' if roughness is None else f'{roughness:.1f}'} & {get('NUMERICS', 'CFL_MAX')} \\\\")
        lines.append(r"\midrule" if family != "Moby Dick" else r"\bottomrule")
    lines.append(r"\end{tabular}")
    return "\n".join(lines)


def appendix_configs():
    """All configuration files as listings, two columns, blank lines left out. Needs the packages
    listings and multicol."""
    lines = [
        "% Generated by thesis_chapter5/chapter5_figures.py from the configuration files of the runs.",
        r"\begin{multicols}{2}",
        r"\lstset{basicstyle=\ttfamily\scriptsize, columns=fullflexible, breaklines=true,"
        r" frame=single, aboveskip=0.4em, belowskip=0.8em}",
    ]
    for family, cases in FAMILIES.items():
        for case in cases:
            path = BASE / CASES[case]["config"]
            text = "\n".join(line.rstrip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip())
            name = path.name.replace("_", r"\_")
            lines += [rf"\noindent\textbf{{\texttt{{{name}}}}}\nopagebreak", r"\begin{lstlisting}", text,
                      r"\end{lstlisting}"]
    lines.append(r"\end{multicols}")
    return "\n".join(lines)


def main():
    use_plot_style(9)
    FIGURES.mkdir(parents=True, exist_ok=True)
    for name, make in (("pressure_cioffi", pressure_cioffi), ("pressure_tammone", pressure_tammone),
                       ("convergence", convergence)):
        fig = make()
        fig.savefig(FIGURES / f"{name}.pdf")
        fig.savefig(FIGURES / f"{name}.png", dpi=150)
        plt.close(fig)
        print(f"written: {FIGURES / name}.pdf")
    df = pd.read_csv(FIGURES / "summary.csv")
    for name, text in (("table_results", table_results(df)), ("table_mass_flow", table_mass_flow(df)),
                       ("table_cases", table_cases()), ("appendix_config_files", appendix_configs())):
        (FIGURES / f"{name}.tex").write_text(text, encoding="utf-8")
        print(f"written: {FIGURES / name}.tex")


if __name__ == "__main__":
    main()
