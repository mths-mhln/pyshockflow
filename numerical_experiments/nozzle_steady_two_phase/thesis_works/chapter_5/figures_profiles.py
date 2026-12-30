"""Profiles along the nozzle, one PDF per panel, so that LaTeX composes the figures with \\subfloat and
gives the case names in the subcaptions (not in the panels).

    pressure_<panel>.pdf      p/p0 of one or more runs, with the verification data (black lines) and
                              validation data (black markers) of cases.py, on the nozzle silhouette;
                              the band around a profile is its range over the last 10 % of the iterations;
                              with PHASE_STRIP, a strip below shows the mass fraction of the phase that
                              forms: the liquid mass fraction (condensation) or vapour quality (flashing),
                              with VOLUME_FRACTION its volume fraction dashed on a right axis;
                              with MACH_STRIP, a strip below that shows the Mach number and the speed of
                              sound of the two-phase model the run used (HEM or Wood, in the subscripts);
    phase_lettieri.pdf        liquid mass fraction of L1 and L5 with friction, against Cioffi et al.;
    phase_tammone.pdf         vapour quality of the flashing cases against the normalized position xi;
    mach_<case>.pdf           Mach number with the HEM and the Wood speed of sound;
    sonic_onset.pdf           phase-change onset, sonic points and shocks of all cases, relative to the throat.

The profiles along x (pressure, liquid mass fraction, Mach number) shade the two-phase region of every run,
draw a dotted grey line at every crossing of M = 1 with the speed of sound of the run (HEM or Wood), for a run
with the Wood speed of sound a dash-dotted one at every crossing with the HEM speed of sound, and, with
SHOW_THROAT, a thin solid grey line at the geometric throat, all without a legend entry (the captions explain
them, see figures_latex.py). With SHOW_THROAT, the quality against xi marks the throat (xi = 0) in the same way.
"""

from __future__ import annotations

import warnings

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

import style
from cases import CASES, FAMILIES
from results import available, load, phase_change, reference_profile
from style import (FAMILY_COLORS, FONT_FULL, FULL_WIDTH, HALF_SIZE, LEGEND_STYLE, LINE_COLORS, TNAVY, TUDELFT_BLUE,
                   VALIDATION_MARKERS, VERIFICATION_STYLES, axial_label, new_figure, nozzle_silhouette,
                   place_legend)
from pyshockflow.post_processing import (SONIC_LINE, THROAT_LINE, TWO_PHASE_SHADING, geometric_throat,
                                         sonic_crossings)

SHOW_BAND = True  # range of the pressure over the last 10 % of the iterations, around each profile (no legend entry)
PHASE_STRIP = True  # strip under every pressure panel: mass fraction of the phase that forms (y_L or y_V)
VOLUME_FRACTION = True  # in that strip, dashed on a right axis: volume fraction of that phase (alpha_L or alpha_V)
MACH_STRIP = True  # strip under it: Mach number and speed of sound of the run's own model (HEM or Wood)
STRIP_HEIGHT = 0.75  # in, added to the height of a pressure panel per strip
SHOW_THROAT = True  # line at the geometric throat, the smallest cross-section of the contour (no legend entry)
HEM_SONIC_LINE = {**SONIC_LINE, "linestyle": "-."}  # crossings of M = 1 with the HEM speed of sound, in Wood runs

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

# Zoom insets of the pressure figures: panel -> list of (axis, x window in mm, y window, inset bounds in axes
# fractions [x0, y0, width, height], optional x ticks). axis: "pressure" (top panel) or a strip ("phase", "mach");
# the inset repeats the curves of the left axis of that panel, with the two-phase shading and the sonic and throat
# lines. The bounds keep the tick labels of the inset inside the panel, clear of its axes and of the data.
INSETS = {
    "P1_P2": [("pressure", (31.0, 40.5), (0.440, 0.525), [0.10, 0.41, 0.155, 0.29], None)],
    "NA_9b": [("mach", (26.0, 36.0), (0.30, 0.43), [0.105, 0.33, 0.19, 0.53], None)],
    "ZE_10a": [("mach", (9.4, 10.8), (0.0, 0.56), [0.105, 0.30, 0.175, 0.53], [9.5, 10.5])],
}
# Legend settings of single panels: panel -> axis -> keyword arguments of the legend (a "loc" fixes the location,
# otherwise place_legend() searches one clear of the data).
LEGEND_OVERRIDES = {
    "L5": {"pressure": dict(fontsize=6.5)},
    "P1_P2": {"pressure": dict(fontsize=6.5), "mach": dict(loc="center left", ncol=1, fontsize=6.5)},
    "P3_P4": {"pressure": dict(fontsize=6.5), "mach": dict(loc="center left", ncol=1, fontsize=6.5)},
}


# ------------------------------------------------------------------------------------- two-phase region, sonic crossings
def mark_phases_and_sonic(ax, sols) -> None:
    """Shades the two-phase region and draws a dotted line at every crossing of M = 1 of every run in
    the panel, with the speed of sound the run used, and for a run with the Wood speed of sound a
    dash-dotted line at every crossing with the HEM speed of sound, the wave speed of the HEM equations
    (the region of every run is shaded, so that it is darker where those of two runs overlap), and with
    SHOW_THROAT a solid line at the geometric throat (the runs of a panel share their nozzle). Called
    after the legend is placed, so that the legend may lie on them."""
    if SHOW_THROAT:
        ax.axvline(1e3 * geometric_throat(sols[0].results["deviceGeometryData"]), zorder=1, **THROAT_LINE)
    for sol in sols:
        x = 1e3 * sol.x
        ax.fill_between(x, 0, 1, where=sol.two_phase, transform=ax.get_xaxis_transform(), zorder=1,
                        **TWO_PHASE_SHADING)
        for xSonic in sonic_crossings(x, sol.mach_wood if sol.soundSpeedModel == "wood" else sol.mach_hem):
            ax.axvline(xSonic, zorder=1, **SONIC_LINE)
        if sol.soundSpeedModel == "wood":
            for xSonic in sonic_crossings(x, sol.mach_hem):
                ax.axvline(xSonic, zorder=1, **HEM_SONIC_LINE)


# ------------------------------------------------------------------------------------- pressure
def forming_phase(sol) -> tuple[np.ndarray, str]:
    """Mass fraction of the phase that forms, zero outside the two-phase region, and its axis label: the
    liquid mass fraction y_L = 1 - quality where the expansion condenses, the vapour quality y_V where
    it flashes, so that it rises from zero at the onset in every case."""
    if phase_change(sol.key) == "condensation":
        return np.where(sol.two_phase, 1 - sol.quality, 0.0), r"$y_\mathrm{L}$ (-)"
    return np.where(sol.two_phase, sol.quality, 0.0), r"$y_\mathrm{V}$ (-)"


def forming_phase_volume(sol) -> tuple[np.ndarray, str]:
    """Volume fraction of the phase that forms, as forming_phase: alpha_L where the expansion condenses,
    alpha_V = 1 - alpha_L where it flashes, zero outside the two-phase region."""
    if phase_change(sol.key) == "condensation":
        return np.where(sol.two_phase, sol.liquid_volume_fraction, 0.0), r"$\alpha_\mathrm{L}$ (-)"
    return np.where(sol.two_phase, 1 - sol.liquid_volume_fraction, 0.0), r"$\alpha_\mathrm{V}$ (-)"


def draw_references(ax, keys: list[str], variable: str, styles: dict) -> None:
    """Reference data of every case, black: one line style (or marker) per label, kept in styles, so that
    a label has the same style in the pressure panel and its strip and appears once in the legend; a file
    shared by several cases (Lettieri) is drawn once. The pressure is normalized with p0."""
    drawn = set()
    for key in keys:
        scale = load(key).p0 if variable == "pressure" else 1.0
        for ref in CASES[key].references("verification", variable) + CASES[key].references("validation", variable):
            if ref.path in drawn:
                continue
            x, y = reference_profile(ref.path)
            new = ref.label not in styles
            if new:
                n = sum(1 for kind in styles.values() if kind[0] == ref.kind)
                styles[ref.label] = (ref.kind, n)
            n = styles[ref.label][1]
            if ref.kind == "verification":
                ax.plot(1e3 * x, y / scale, color="black", lw=1.0, ls=VERIFICATION_STYLES[n % 3], zorder=4,
                        label=ref.label if new else None)
            else:
                ax.plot(1e3 * x, y / scale, color="black", ls="none", ms=3.5, marker=VALIDATION_MARKERS[n % 4],
                        zorder=5, label=ref.label if new else None)
            drawn.add(ref.path)


def own_sound_speed(sol) -> tuple[np.ndarray, np.ndarray, str]:
    """Speed of sound and Mach number with the two-phase speed of sound the run itself used
    (TWO_PHASE_SOUND_SPEED_MODEL: HEM, the default, or Wood), and the subscript of that model."""
    c = sol.sound_speed(sol.soundSpeedModel)
    return c, np.abs(sol.u) / c, {"hem": "HEM", "wood": "Wood"}[sol.soundSpeedModel]


def _right_axis(strip):
    """Twin axis on the right of a strip, behind it, so that the strip's own curves stay on top."""
    right = strip.twinx()
    strip.set_zorder(right.get_zorder() + 1)
    strip.patch.set_visible(False)
    strip.tick_params(which="both", right=False)
    return right


def _legend(ax, avoidAxes, override: dict, **kwargs) -> None:
    """Legend of ax with LEGEND_STYLE and the panel's override; a "loc" in the override fixes the location,
    otherwise place_legend() searches one clear of the data."""
    settings = {**LEGEND_STYLE, **kwargs, **override}
    if "loc" in settings:
        ax.legend(**settings)
    else:
        place_legend(ax, avoidAxes=avoidAxes, **settings)


def _key_legend(strip, right, labels: list[str], override: dict | None = None) -> None:
    """Legend of a strip with a right axis: solid for the left quantity, dashed for the right one."""
    key = [Line2D([], [], color="0.3", lw=1.0), Line2D([], [], color="0.3", lw=1.0, ls="--")]
    _legend(strip, [right], override or {}, handles=key, labels=labels, ncol=2, columnspacing=1.0)


def zoom_inset(ax, sols, xWindow, yWindow, bounds, xTicks=None) -> None:
    """Inset of ax at bounds (axes fractions) that repeats the data curves of ax (lines in data coordinates:
    runs and reference data) over the window xWindow x yWindow, with the two-phase shading and the sonic and
    throat lines of the runs, and marks the window in ax."""
    inset = ax.inset_axes(bounds)
    for line in ax.get_lines():
        if line.get_transform() != ax.transData:
            continue  # vertical lines of mark_phases_and_sonic, drawn again below
        inset.plot(line.get_xdata(), line.get_ydata(), color=line.get_color(), ls=line.get_linestyle(),
                   lw=line.get_linewidth(), marker=line.get_marker(), ms=line.get_markersize(),
                   zorder=line.get_zorder())
    mark_phases_and_sonic(inset, sols)
    inset.set_xlim(*xWindow)
    inset.set_ylim(*yWindow)
    inset.tick_params(labelsize=5.5, length=1.5, pad=1.0)
    if xTicks is not None:
        inset.set_xticks(xTicks)
    else:
        inset.xaxis.set_major_locator(MaxNLocator(nbins=3))
    inset.yaxis.set_major_locator(MaxNLocator(nbins=3))
    inset.set_facecolor("white")
    inset.set_zorder(10)
    ax.indicate_inset_zoom(inset, edgecolor="0.35", lw=0.6, alpha=0.9)
    # The tick labels of the inset must stay inside ax, clear of its own axes and tick labels
    fig = ax.figure
    renderer = fig.canvas.get_renderer()
    outer = inset.get_tightbbox(renderer).transformed(ax.transAxes.inverted())
    if outer.x0 < 0.0 or outer.y0 < 0.0 or outer.x1 > 1.0 or outer.y1 > 1.0:
        warnings.warn(f"zoom inset of {ax.get_ylabel()!r} reaches outside its axes: {outer.bounds}")


def _finish_strip(strip, label: str) -> None:
    strip.set_ymargin(0.12)  # headroom above the largest value
    strip.autoscale_view()
    strip.set_ylim(bottom=0)
    strip.yaxis.set_major_locator(MaxNLocator(nbins=3))
    strip.set_ylabel(label)


def pressure_panel(name: str, keys: list[str], labels: list[str]) -> None:
    """p/p0 of the runs of a panel on the nozzle silhouette and, in strips below on the same x-axis, with
    PHASE_STRIP the mass fraction of the phase that forms (forming_phase, solid, left axis) and with
    VOLUME_FRACTION its volume fraction (forming_phase_volume, dashed, right axis), with MACH_STRIP the Mach number
    (solid, left axis) and the speed of sound (dashed, right axis) of the run's own two-phase model
    (own_sound_speed), which the subscripts name."""
    keys = [k for k in keys if load(k) is not None]
    if not keys:
        return
    sols = [load(k) for k in keys]
    strips = [kind for kind, on in (("phase", PHASE_STRIP), ("mach", MACH_STRIP)) if on]
    if strips:
        fig, axes = new_figure(size=(HALF_SIZE[0], HALF_SIZE[1] + STRIP_HEIGHT * len(strips)), nrows=1 + len(strips),
                               sharex=True, gridspec_kw=dict(height_ratios=(HALF_SIZE[1] - 0.45,
                                                                            *[STRIP_HEIGHT] * len(strips))))
        fig.get_layout_engine().set(h_pad=0.01, hspace=0.0)
        ax, strip = axes[0], dict(zip(strips, axes[1:]))
    else:
        (fig, ax), strip = new_figure(), {}
    volume = _right_axis(strip["phase"]) if "phase" in strip and VOLUME_FRACTION else None
    sound = _right_axis(strip["mach"]) if "mach" in strip else None
    for i, (sol, label) in enumerate(zip(sols, labels)):
        color, x = LINE_COLORS[i], 1e3 * sol.x
        if SHOW_BAND:
            low, high = sol.pressure_band()
            ax.fill_between(x, low / sol.p0, high / sol.p0, color=color, alpha=0.3, lw=0, zorder=2)
        ax.plot(x, sol.p / sol.p0, color=color, label=label, zorder=3)
        if "phase" in strip:
            fraction, fractionLabel = forming_phase(sol)
            strip["phase"].plot(x, fraction, color=color, zorder=3)
            if volume:
                alpha, alphaLabel = forming_phase_volume(sol)
                volume.plot(x, alpha, color=color, ls="--", lw=1.0, zorder=3)
        if "mach" in strip:
            c, mach, model = own_sound_speed(sol)
            strip["mach"].plot(x, mach, color=color, zorder=3)
            sound.plot(x, c, color=color, ls="--", lw=1.0, zorder=3)
    styles = {}
    draw_references(ax, keys, "pressure", styles)

    ax.set_xlim(1e3 * sols[0].x[0], 1e3 * sols[0].x[-1])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel(r"Static pressure $p/p_0$ (-)")
    axial_label(axes[-1] if strips else ax)
    twin = nozzle_silhouette(ax, sols[0])
    overrides = LEGEND_OVERRIDES.get(name, {})
    _legend(ax, [twin], overrides.get("pressure", {}))
    mark_phases_and_sonic(ax, sols)
    if "phase" in strip:
        draw_references(strip["phase"], keys, "phase", styles)
        _finish_strip(strip["phase"], fractionLabel)
        if volume:
            _finish_strip(volume, alphaLabel)
            _key_legend(strip["phase"], volume, [fractionLabel.split(" ")[0], alphaLabel.split(" ")[0]],
                        overrides.get("phase", {}))
    if "mach" in strip:
        if len({s.soundSpeedModel for s in sols}) > 1:
            raise ValueError(f"pressure_{name}: the runs of a panel must share their speed-of-sound model")
        _finish_strip(strip["mach"], rf"$M_\mathrm{{{model}}}$ (-)")
        _finish_strip(sound, rf"$c_\mathrm{{{model}}}$ (m/s)")
        _key_legend(strip["mach"], sound, [rf"$M_\mathrm{{{model}}}$", rf"$c_\mathrm{{{model}}}$"],
                    overrides.get("mach", {}))
    for s in strip.values():
        mark_phases_and_sonic(s, sols)
    for axisName, xWindow, yWindow, bounds, xTicks in INSETS.get(name, []):
        zoom_inset(ax if axisName == "pressure" else strip[axisName], sols, xWindow, yWindow, bounds, xTicks)
    if strips:
        fig.align_ylabels(axes)
        fig.align_ylabels([a for a in (twin, volume, sound) if a])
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
