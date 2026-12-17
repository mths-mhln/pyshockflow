"""Profiles along the nozzle, one PDF per panel, so that LaTeX composes the figures with \\subfloat and
gives the case names in the subcaptions (not in the panels).

    pressure_<panel>.pdf      p/p0 of one or more runs, with the verification data (black lines) and
                              validation data (black markers) of cases.py, on the nozzle silhouette;
                              the band around a profile is its range over the last 10 % of the iterations;
    phase_lettieri.pdf        liquid mass fraction of L1 and L5 with friction, against Cioffi et al.;
    phase_tammone.pdf         vapour quality of the flashing cases against the normalized position xi;
    mach_<case>.pdf           Mach number with the HEM and the Wood speed of sound;
    sonic_onset.pdf           phase-change onset, sonic points and shocks of all cases, relative to the throat.

The profiles along x (pressure, liquid mass fraction, Mach number) shade the two-phase region of every run,
draw a dotted grey line at every crossing of M = 1 and, with SHOW_THROAT, a thin solid grey line at the
geometric throat, all without a legend entry (the captions explain them, see figures_latex.py). With
SHOW_THROAT, the quality against xi marks the throat (xi = 0) in the same way.
"""

from __future__ import annotations

import numpy as np
from matplotlib.lines import Line2D

import style
from cases import CASES, FAMILIES
from results import available, load, reference_profile
from style import (FAMILY_COLORS, FONT_FULL, FULL_WIDTH, LEGEND_STYLE, LINE_COLORS, TNAVY, TUDELFT_BLUE,
                   VALIDATION_MARKERS, VERIFICATION_STYLES, axial_label, new_figure, nozzle_silhouette,
                   place_legend)
from pyshockflow.post_processing import (SONIC_LINE, THROAT_LINE, TWO_PHASE_SHADING, geometric_throat,
                                         sonic_crossings)

SHOW_BAND = True  # range of the pressure over the last 10 % of the iterations, around each profile (no legend entry)
SHOW_THROAT = True  # line at the geometric throat, the smallest cross-section of the contour (no legend entry)
SONIC_SPEED_OF_SOUND = "hem"  # speed of sound of the sonic crossings: "hem" (that of the flow model) or "wood"

# Panels of the pressure figures: file name -> (cases drawn in it, their legend labels). The
# verification data of every case is drawn; equal reference labels appear once in the legend.
PANELS_CIOFFI = {
    "L1": (["L1_friction", "L1_smooth"], ["PyShockFlow, friction", "PyShockFlow, smooth"]),
    "L5": (["L5_friction", "L5_smooth"], ["PyShockFlow, friction", "PyShockFlow, smooth"]),
    "P1_P2": (["P1", "P2"], ["PyShockFlow, P1", "PyShockFlow, P2"]),
    "P3_P4": (["P3", "P4"], ["PyShockFlow, P3", "PyShockFlow, P4"]),
    "B1": (["B1"], ["PyShockFlow"]),
    "B2": (["B2"], ["PyShockFlow"]),
    "B3": (["B3"], ["PyShockFlow"]),
}
PANELS_TAMMONE = {key: ([key], ["PyShockFlow"]) for key in
                  ("NA_6b", "NA_7d", "NA_9b", "ZE_2a", "ZE_10a", "MD_20d", "MD_120a")}
MACH_CASES = ("L1_friction", "P1", "NA_9b", "ZE_2a")
MACH_REFERENCES = {"P1": ("verification_data/petruccelli/P1_friction__mach.csv", "Cioffi et al.")}


# ------------------------------------------------------------------------------------- two-phase region, sonic crossings
def mark_phases_and_sonic(ax, sols) -> None:
    """Shades the two-phase region and draws a dotted line at every crossing of M = 1 of every run in
    the panel (a region shared by two runs is shaded once), and with SHOW_THROAT a solid line at the
    geometric throat (the runs of a panel share their nozzle). Called after the legend is placed, so
    that the legend may lie on them."""
    if SHOW_THROAT:
        ax.axvline(1e3 * geometric_throat(sols[0].results["deviceGeometryData"]), zorder=1, **THROAT_LINE)
    shaded = []
    for sol in sols:
        x = 1e3 * sol.x
        if not any(np.array_equal(x, xs) and np.array_equal(sol.two_phase, m) for xs, m in shaded):
            ax.fill_between(x, 0, 1, where=sol.two_phase, transform=ax.get_xaxis_transform(), zorder=1,
                            **TWO_PHASE_SHADING)
            shaded.append((x, sol.two_phase))
        mach = sol.mach_hem if SONIC_SPEED_OF_SOUND == "hem" else sol.mach_wood
        for xSonic in sonic_crossings(x, mach):
            ax.axvline(xSonic, zorder=1, **SONIC_LINE)


# ------------------------------------------------------------------------------------- pressure
def pressure_panel(name: str, keys: list[str], labels: list[str]) -> None:
    keys = [k for k in keys if load(k) is not None]
    if not keys:
        return
    fig, ax = new_figure()
    for i, (key, label) in enumerate(zip(keys, labels)):
        sol = load(key)
        color = LINE_COLORS[i]
        if SHOW_BAND:
            low, high = sol.pressure_band()
            ax.fill_between(1e3 * sol.x, low / sol.p0, high / sol.p0, color=color, alpha=0.3, lw=0, zorder=2)
        ax.plot(1e3 * sol.x, sol.p / sol.p0, color=color, label=label, zorder=3)

    # reference data of every case, black: one line style (or marker) per label, which appears once
    # in the legend; a file shared by several cases (Lettieri) is drawn once
    drawn, styles = set(), {}
    for key in keys:
        p0 = load(key).p0
        for ref in CASES[key].references("verification") + CASES[key].references("validation"):
            if ref.path in drawn:
                continue
            x, p = reference_profile(ref.path)
            new = ref.label not in styles
            if new:
                n = sum(1 for kind in styles.values() if kind[0] == ref.kind)
                styles[ref.label] = (ref.kind, n)
            n = styles[ref.label][1]
            if ref.kind == "verification":
                ax.plot(1e3 * x, p / p0, color="black", lw=1.0, ls=VERIFICATION_STYLES[n % 3], zorder=4,
                        label=ref.label if new else None)
            else:
                ax.plot(1e3 * x, p / p0, color="black", ls="none", ms=3.5, marker=VALIDATION_MARKERS[n % 4],
                        zorder=5, label=ref.label if new else None)
            drawn.add(ref.path)

    sol = load(keys[0])
    ax.set_xlim(1e3 * sol.x[0], 1e3 * sol.x[-1])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel(r"Static pressure $p/p_0$ (-)")
    axial_label(ax)
    twin = nozzle_silhouette(ax, sol)
    place_legend(ax, avoidAxes=[twin], **LEGEND_STYLE)
    mark_phases_and_sonic(ax, [load(k) for k in keys])
    style.save(fig, f"pressure_{name}")


# ------------------------------------------------------------------------------------- phase fractions
def phase_lettieri() -> None:
    keys = [k for k in ("L1_friction", "L5_friction") if load(k) is not None]
    if not keys:
        return
    fig, ax = new_figure()
    for i, key in enumerate(keys):
        sol = load(key)
        ax.plot(1e3 * sol.x, 1 - sol.quality, color=LINE_COLORS[i], label=f"PyShockFlow, {CASES[key].name[:2]}", zorder=3)
    for i, key in enumerate(keys):
        for ref in CASES[key].references("verification", "phase"):
            x, y = reference_profile(ref.path)
            ax.plot(1e3 * x, y, color="black", lw=1.0, ls="--", zorder=4, label="Cioffi et al." if i == 0 else None)
    sol = load(keys[0])
    ax.set_xlim(1e3 * sol.x[0], 1e3 * sol.x[-1])
    ax.set_ylim(bottom=0)
    ax.set_ylabel(r"Liquid mass fraction $y_\mathrm{L}$ (-)")
    axial_label(ax)
    twin = nozzle_silhouette(ax, sol)
    place_legend(ax, avoidAxes=[twin], **LEGEND_STYLE)
    mark_phases_and_sonic(ax, [load(k) for k in keys])
    style.save(fig, "phase_lettieri")


def phase_tammone() -> None:
    """Vapour quality of the flashing cases against the normalized position xi (throat at 0), so that
    the onset of vapour generation can be read relative to the throat for all nozzles at once."""
    if not any(load(k) is not None for f in ("Nakagawa", "Zhu and Elbel", "Moby Dick") for k in FAMILIES[f]):
        return
    fig, ax = new_figure()
    styles = ("-", "--", ":")
    for family in ("Nakagawa", "Zhu and Elbel", "Moby Dick"):
        for style_, key in zip(styles, FAMILIES[family]):
            sol = load(key)
            if sol is None:
                continue
            xi = np.array([sol.xi(i) for i in range(len(sol.x))])
            ax.plot(xi, sol.quality, color=FAMILY_COLORS[family], ls=style_, lw=1.2, label=CASES[key].name, zorder=3)
    if SHOW_THROAT:
        ax.axvline(0, zorder=1, **THROAT_LINE)
    ax.set_xlim(-1, 1)
    ax.set_ylim(bottom=0)
    ax.set_xlabel(r"Normalized position $\xi$ (-)")
    ax.set_ylabel(r"Vapour quality $y_\mathrm{V}$ (-)")
    place_legend(ax, ncol=2, **LEGEND_STYLE)
    style.save(fig, "phase_tammone")


# ------------------------------------------------------------------------------------- Mach number
def mach_panel(key: str) -> None:
    """Mach number with the HEM and with the Wood speed of sound. The two-phase region is shaded:
    the HEM speed of sound drops discontinuously where the expansion enters it."""
    sol = load(key)
    if sol is None:
        return
    fig, ax = new_figure()
    x = 1e3 * sol.x
    ax.axhline(1.0, zorder=1, **SONIC_LINE)
    ax.plot(x, sol.mach_hem, color=TNAVY, label="PyShockFlow, HEM $c$", zorder=3)
    ax.plot(x, sol.mach_wood, color=TUDELFT_BLUE, ls="--", label="PyShockFlow, Wood $c$", zorder=3)
    if key in MACH_REFERENCES:
        path, label = MACH_REFERENCES[key]
        xr, mr = reference_profile(path)
        ax.plot(1e3 * xr, mr, color="black", lw=1.0, ls="-.", label=f"{label} (HEM $c$)", zorder=5)
    ax.set_xlim(x[0], x[-1])
    ax.set_ylim(bottom=0)
    ax.set_ylabel(r"Mach number $M$ (-)")
    axial_label(ax)
    twin = nozzle_silhouette(ax, sol)
    place_legend(ax, avoidAxes=[twin], **LEGEND_STYLE)
    mark_phases_and_sonic(ax, [sol])
    style.save(fig, f"mach_{key}")


def sonic_onset() -> None:
    """Position, relative to the throat, of the phase-change onset, the sonic points with the HEM and
    the Wood speed of sound and the shock, for every case, on the normalized coordinate xi. The markers
    of one case are drawn slightly apart vertically, so that coinciding positions stay visible."""
    keys = available()
    rowHeight = 0.21
    fig, ax = new_figure(size=(FULL_WIDTH, rowHeight * len(keys) + 0.75), font=FONT_FULL)
    markers = {  # what: (style, vertical offset in rows)
        "onset": (dict(marker="o", mfc="white", ms=4.8, mew=1.0, label="phase-change onset"), 0.2),
        "hem": (dict(marker="^", ms=4.2, label=r"sonic point, $M_\mathrm{HEM} = 1$"), 0.0),
        "wood": (dict(marker="v", mfc="white", ms=4.2, mew=0.9, label=r"sonic point, $M_\mathrm{Wood} = 1$"), -0.2),
        "shock": (dict(marker="x", ms=4.8, mew=1.1, label="shock"), 0.0),
    }
    for row, key in enumerate(keys):
        sol = load(key)
        color = FAMILY_COLORS[CASES[key].family]
        y = len(keys) - 1 - row
        positions = {"onset": sol.onset, "hem": sol.sonic("hem"), "wood": sol.sonic("wood"), "shock": sol.shock}
        for what, node in positions.items():
            if node is None:
                continue
            markerStyle, offset = markers[what]
            ax.plot(sol.xi(node), y + offset, ls="none", color=color, zorder=4,
                    **{k: v for k, v in markerStyle.items() if k != "label"})
        ax.axhline(y, color="0.92", lw=0.6, zorder=0)
    ax.axvline(0, color="0.4", lw=0.8, ls=":", zorder=1)
    ax.set_yticks(range(len(keys)), [CASES[k].name for k in reversed(keys)])
    ax.tick_params(axis="y", which="both", left=False, right=False)
    ax.minorticks_off()
    ax.set_xlim(-1.03, 1.03)
    ax.set_ylim(-0.6, len(keys) - 0.4)
    ax.set_xlabel(r"Normalized position $\xi$ (-): inlet node $-1$, throat $0$, outlet node $1$")
    handles = [Line2D([], [], ls="none", color="0.25", **{k: v for k, v in m.items() if k != "label"})
               for m, _ in markers.values()]
    ax.legend(handles, [m["label"] for m, _ in markers.values()], loc="lower center", ncol=4,
              bbox_to_anchor=(0.5, 1.0), frameon=False, **LEGEND_STYLE)
    style.save(fig, "sonic_onset")


# ------------------------------------------------------------------------------------- all
def make() -> None:
    for name, (keys, labels) in {**PANELS_CIOFFI, **PANELS_TAMMONE}.items():
        pressure_panel(name, keys, labels)
    phase_lettieri()
    phase_tammone()
    for key in MACH_CASES:
        mach_panel(key)
    sonic_onset()
