"""T-s diagrams of the expansions, on a Thermoplot background: saturation dome, critical point,
critical isobar, spinodals and the metastable zones between them (superheated liquid in blue,
supersaturated vapour in red).

Every line is the inlet isentrope of a set of cases that share their inlet total state, drawn
from the inlet total state (open circle) down to the lowest static pressure that any of these
cases reaches (not marked). The static pressure at the outlet of every case is marked on the
isentrope by a filled circle: for a supersonic outlet it coincides with the lower end, behind a
shock it lies above it. Entropy production by friction and shocks is deliberately not shown:
the diagram shows where the expansions enter the dome, not how.

Thermoplot evaluates the background with REFPROP. Without a REFPROP installation, it is drawn
with the HEOS backend of CoolProp instead (same reference equations of state), with a warning.
"""

from __future__ import annotations

import importlib
import warnings

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

import style
from cases import BASE, CASES, config_value, inlet_state
from results import inlet_entropy, isentrope_temperature, load
from style import FAMILY_COLORS, FONT_FULL, FONT_HALF, FULL_WIDTH, HALF_WIDTH, place_legend

# One line per inlet total state: (cases, label, label offset (dx, dy) in points from the inlet
# marker, horizontal alignment of the label). Cases with the same inlet share a line.
TS_LINES = {
    "CO2": [
        (["L1_friction", "L1_smooth"], "L1", (5, 3), "left"),
        (["L5_friction", "L5_smooth"], "L5", (-6, -3), "right"),
        (["P1", "P2"], "P1, P2", (5, 2), "left"),
        (["P3", "P4"], "P3, P4", (5, 2), "left"),
        (["B1", "B2", "B3"], "B1–B3", (0, 5), "center"),
        (["NA_6b"], "NA-6b", (-5, 2), "right"),
        (["NA_7d"], "NA-7d", (-5, 3), "right"),
        (["NA_9b"], "NA-9b", (-5, 3), "right"),
    ],
    "water": [
        (["MD_20d"], "MD-20d", (-5, 2), "right"),
        (["MD_120a"], "MD-120a", (-5, 2), "right"),
    ],
    "R134a": [
        (["ZE_2a"], "ZE-2a", (-5, 2), "right"),
        (["ZE_10a"], "ZE-10a", (5, 2), "left"),
    ],
}
# Lines that run (almost) on top of another one are drawn wide and light underneath it.
UNDERLAY = {"B1–B3"}

# Thermoplot config and the window of every diagram (S in J/(kg K), T in K), and the figure size.
TS_DIAGRAMS = {
    "CO2": dict(config="inputs/thermoplot/CO2.ini", S_range=[1050, 2000], T_range=[207, 356],
                size=(FULL_WIDTH, 3.6), font=FONT_FULL, legend=True),
    "water": dict(config="inputs/thermoplot/water.ini", S_range=[1900, 4900], T_range=[390, 660],
                  size=(HALF_WIDTH, 2.6), font=FONT_HALF, legend=False),
    "R134a": dict(config="inputs/thermoplot/R134a.ini", S_range=[1000, 1720], T_range=[262, 384],
                  size=(HALF_WIDTH, 2.6), font=FONT_HALF, legend=False),
}


def _thermoplot_background(diagram: dict, isolines: str = "none"):
    """Thermoplot figure with spinodals, at the window of the diagram. isolines: "none", "quality"
    (vapour quality isolines only) or "all" (quality, isobars and isenthalps, as Thermoplot draws them)."""
    module = importlib.import_module("thermoplot.thermoplot")
    overrides = {"show_isolines": isolines != "none", "show_spinodal": True, "latex_formatting": False,
                 "S_range": diagram["S_range"], "T_range": diagram["T_range"], "n_pts": 400}
    path = str(BASE / diagram["config"])
    families = ("isobar_lines_ts", "isenthalp_lines_ts")
    originals = {name: getattr(module, name) for name in families}
    if isolines == "quality":  # Thermoplot draws all three families: the other two are made empty
        for name in families:
            setattr(module, name, lambda *args, **kwargs: [])
    try:
        return _thermoplot_call(module, path, overrides)
    finally:
        for name, function in originals.items():
            setattr(module, name, function)


def _thermoplot_call(module, path: str, overrides: dict):
    try:
        return module.thermoplot(path, overrides)
    except ValueError as error:
        if "REFPROP" not in str(error).upper():
            raise
        warnings.warn("REFPROP is not available: the T-s background is drawn with HEOS.")
        original = module.CoolPropAbstractState

        class HEOSAbstractState(original):
            def __init__(self, library, fluid_name):
                super().__init__("HEOS", fluid_name)

            def PropsSI(self, prop, *args, **kwargs):
                # the (p, s) flash of HEOS fails at exactly the critical pressure, so that the
                # critical isobar would be missing: it is drawn 1 ppm above it instead
                if prop == "Pcrit" and not args:
                    return (1 + 1e-6) * super().PropsSI(prop, **kwargs)
                return super().PropsSI(prop, *args, **kwargs)

        module.CoolPropAbstractState = HEOSAbstractState
        try:
            return module.thermoplot(path, overrides)
        finally:
            module.CoolPropAbstractState = original


def _line_pressures(keys: list[str]) -> tuple[float, list[float]]:
    """Lowest static pressure of the cases, and the static pressure at the outlet of each. Without
    results, the outlet pressure of the config file (outlet boundary) or p0/5 is used instead."""
    lowest, outlets = [], []
    for key in keys:
        sol = load(key)
        if sol is not None:
            lowest.append(sol.p.min())
            outlets.append(sol.p[-1])
            continue
        warnings.warn(f"{key}: no results, the T-s line ends at an estimated pressure.")
        outlet = config_value(key, "BOUNDARY CONDITIONS", "OUTLET_CONDITIONS_VALUES")
        p = float(outlet) if outlet else inlet_state(key)[0] / 5
        lowest.append(p)
        outlets.append(p)
    return min(lowest), outlets


# Triple line of a fluid, drawn when it lies in the window, with the lowest measured pressure of a case that
# expands below it: fluid -> (case, axial position of that measurement in m)
TRIPLE_LINE = {"CO2": ("NA_7d", 0.0673)}


def _triple_line(ax, fluid: str, s0: float, color) -> Line2D | None:
    """Dash-dotted triple line, and the lowest measured pressure of the case of TRIPLE_LINE, marked on the
    triple line at the entropy of the case (the liquid-vapour equation of state has no state below it)."""
    if fluid not in TRIPLE_LINE:
        return None
    import CoolProp.CoolProp as CP
    from results import reference_profile
    key, xTap = TRIPLE_LINE[fluid]
    name = config_value(key, "FLUID", "FLUID_NAME")
    tTriple = CP.PropsSI("Ttriple", name)
    pTriple = CP.PropsSI("P", "T", tTriple, "Q", 0, name)
    ax.axhline(tTriple, color="0.35", lw=0.9, ls="-.", zorder=4)
    ref = CASES[key].references("validation", "pressure")[0]
    x, p = reference_profile(ref.path)
    pTap = float(np.interp(xTap, x, p))
    ax.plot(s0, tTriple, marker="x", color=color, ms=5, mew=1.3, zorder=9)
    ax.annotate(f"{CASES[key].name}: {pTap / 1e5:.2f} bar measured at the last tap,\nbelow the triple point "
                f"({pTriple / 1e5:.2f} bar, {tTriple:.1f} K)", (s0, tTriple), textcoords="offset points",
                xytext=(8, -9), ha="left", va="center", color=color, fontsize=6.0, zorder=9,
                bbox=dict(boxstyle="square,pad=0.08", fc="white", ec="none", alpha=0.85))
    return Line2D([], [], color="0.35", lw=0.9, ls="-.")


# T-s variants: file suffix -> isolines of the background
ISOLINE_VARIANTS = {"": "none", "_quality": "quality", "_isolines": "all"}


def ts_figure(fluid: str, isolines: str = "none", suffix: str = ""):
    diagram = TS_DIAGRAMS[fluid]
    style.use_plot_style(diagram["font"])
    fig = _thermoplot_background(diagram, isolines)
    fig.set_size_inches(*diagram["size"])
    fig.set_layout_engine("constrained")
    ax = fig.get_axes()[0]

    tripleHandle = None
    for keys, label, offset, align in TS_LINES[fluid]:
        color = FAMILY_COLORS[CASES[keys[0]].family]
        s0 = inlet_entropy(keys[0])
        p0 = inlet_state(keys[0])[0]
        pLowest, pOutlets = _line_pressures(keys)
        pressures = np.geomspace(p0, pLowest, 120)
        temperatures = [isentrope_temperature(keys[0], p) for p in pressures]
        if label in UNDERLAY:
            ax.plot([s0] * len(pressures), temperatures, color=color, lw=3.2, alpha=0.55,
                    solid_capstyle="butt", zorder=5)
        else:
            ax.plot([s0] * len(pressures), temperatures, color=color, lw=1.4, zorder=6)
        for p in pOutlets:
            ax.plot(s0, isentrope_temperature(keys[0], p), "o", color=color, ms=4.2, mec="white", mew=0.6, zorder=8)
        ax.plot(s0, temperatures[0], "o", mfc="white", mec=color, mew=1.2, ms=5, zorder=8)
        ax.annotate(label, (s0, temperatures[0]), textcoords="offset points", xytext=offset, ha=align, va="bottom",
                    color=color, fontsize=0.9 * diagram["font"], zorder=9,
                    bbox=dict(boxstyle="square,pad=0.08", fc="white", ec="none", alpha=0.8))
        if fluid in TRIPLE_LINE and TRIPLE_LINE[fluid][0] in keys:
            tripleHandle = _triple_line(ax, fluid, s0, color)

    # axes in the units and label style of the chapter
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v / 1e3:g}"))
    ax.set_xlabel(r"Specific entropy $s$ (kJ/(kg$\,$K))")
    ax.set_ylabel(r"Temperature $T$ (K)")
    ax.minorticks_on()

    # legend: Thermoplot labels its zones and spinodal; the other entries are added as proxies
    handles, labels = ax.get_legend_handles_labels()
    order = {"Superheated liquid": 2, "Supersaturated vapour": 3, "Spinodal": 4}
    entries = sorted(zip(handles, labels), key=lambda hl: order.get(hl[1], 9))
    proxies = [
        (Line2D([], [], color="black", lw=1.0), "Saturation line"),
        (Line2D([], [], color="black", lw=1.0, ls=":"), "Critical isobar"),
        *entries,
        (Line2D([], [], ls="none", marker="o", mfc="white", mec="0.3", mew=1.2, ms=5), "Inlet total state"),
        (Line2D([], [], ls="none", marker="o", color="0.3", ms=4.2, mec="white", mew=0.6), "Outlet static state"),
        *([(tripleHandle, "Triple line")] if tripleHandle else []),
    ]
    if diagram["legend"]:  # the half-width diagrams share the legend of the CO2 diagram
        place_legend(ax, maxHeadroom=0.0, candidates=("upper left", "lower right", "lower left", "upper right"),
                     handles=[h for h, _ in proxies], labels=[lab for _, lab in proxies], ncol=2,
                     **style.LEGEND_STYLE)
    style.save(fig, f"ts_{fluid}{suffix}")


def make() -> None:
    for suffix, isolines in ISOLINE_VARIANTS.items():
        for fluid in TS_DIAGRAMS:
            ts_figure(fluid, isolines, suffix)
