r"""LaTeX of the grouped figures of Chapter 5: one figure environment per file, with the panels as
\subfloat (each with its label), the caption and the label of the figure, so that the chapter only
needs \input{...} where the figure belongs:

    fig_ts_isentropes.tex     T-s diagrams of CO2, water and R134a          (fig: ts_isentropes)
    fig_pressure_cioffi.tex   pressure panels and liquid mass fraction       (fig: pressure_cioffi)
    fig_pressure_tammone.tex  pressure panels and vapour quality             (fig: pressure_tammone)
    fig_convergence.tex       mass residual per set, change over the last 10 % (fig: convergence)
    fig_mach.tex              Mach number with the HEM and Wood speed of sound (fig: mach)
    fig_sonic_onset.tex       onset, sonic points and shock of all cases     (fig: sonic_onset)
    all_figures.tex           all of the above, in this order
    figures_preview.tex       a document that compiles all figures on their own, to check them

The files go to output/latex/. The figures are included as <prefix>/<name>.pdf, with the prefix of
make_chapter5.py --figure-prefix (the path of the figures folder as LaTeX sees it). The panels are taken
from figures_profiles.py and figures_convergence.py; a panel whose PDF is missing (a case without
results) is left out, and the panel letters in the caption follow. Needs \usepackage{graphicx},
\usepackage{xcolor} (the colour swatch of the two-phase region in the captions) and
\usepackage[caption=false]{subfig} in the thesis.
"""

from __future__ import annotations

import math
import string
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from matplotlib.colors import to_rgb

import style
from cases import CASES, FAMILIES, config_value
from figures_convergence import FLOOR, slug
from figures_profiles import (MACH_CASES, MACH_REFERENCES, PANELS_CIOFFI, PANELS_TAMMONE, MACH_STRIP,
                              PHASE_STRIP, SHOW_THROAT, VOLUME_FRACTION)
from pyshockflow.post_processing import TWO_PHASE_SHADING

LATEX: Path | None = None   # set by make_chapter5.py
PREFIX = "05_numerical_experiments/figures"  # set by make_chapter5.py (--figure-prefix)
TS_VARIANT = "_quality"     # "", "_quality" or "_isolines": the T-s variant without, with quality, with all isolines

TS_ISOLINES = {"": "", "_quality": " the isolines of constant vapour quality,",
               "_isolines": " the isolines of constant vapour quality, pressure and specific enthalpy,"}


@dataclass
class Panel:
    name: str                       # file name of the figure, without extension
    subcaption: str | None = None   # None for a figure without panels
    label: str | None = None
    full: bool = False              # full text width instead of half
    role: str = ""                  # what the caption says about the panel, to find its letter


def _names(keys) -> str:
    """Names of the cases, as "A, B and C"."""
    names = [CASES[k].name for k in keys]
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


def _available(panels: list[Panel]) -> list[Panel]:
    present = [p for p in panels if (style.FIGURES / f"{p.name}.pdf").is_file()]
    for p in panels:
        if p not in present:
            print(f"  missing {p.name}.pdf: panel left out")
    return present


def _letters(panels: list[Panel], role: str) -> str:
    """Letters of the panels with this role, e.g. (a)--(g) or (b, d); empty if there are none."""
    idx = [i for i, p in enumerate(panels) if p.role == role]
    if not idx:
        return ""
    letters = [string.ascii_lowercase[i] for i in idx]
    if len(idx) > 2 and idx == list(range(idx[0], idx[-1] + 1)):
        return f"({letters[0]})--({letters[-1]})"
    return f"({', '.join(letters)})" if len(idx) > 1 else f"({letters[0]})"


def _include(panel: Panel, prefix: str) -> str:
    width = r"\textwidth" if panel.full else r"0.49\textwidth"
    return rf"\includegraphics[width={width}]{{{prefix}/{panel.name}.pdf}}"


def _environment(label: str, placement: str, panels: list[Panel], caption: str, prefix: str,
                 rowSpace: str = "0.1cm") -> str:
    lines = [rf"\begin{{figure}}[{placement}]", r"\centering"]
    if len(panels) == 1 and panels[0].subcaption is None:
        lines.append(_include(panels[0], prefix))
    else:
        rows, pending = [], None
        for panel in panels:
            if panel.full:
                if pending:
                    rows.append([pending])
                    pending = None
                rows.append([panel])
            elif pending:
                rows.append([pending, panel])
                pending = None
            else:
                pending = panel
        if pending:
            rows.append([pending])
        for n, row in enumerate(rows):
            if n:
                lines += ["", rf"\vspace{{{rowSpace}}}"]
            items = [rf"\subfloat[{p.subcaption}\label{{{p.label}}}]{{{_include(p, prefix)}}}" for p in row]
            lines.append(items[0] + (r"\hfill" + "\n" + items[1] if len(items) == 2 else ""))
    lines += [rf"\caption{{{caption}}}", rf"\label{{{label}}}", r"\end{figure}"]
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------------------------- the figures
def ts_isentropes() -> tuple[str, str, list[Panel], str]:
    v = TS_VARIANT
    panels = [
        Panel(f"ts_CO2{v}", r"CO$_2$: cases of Lettieri et al., Petruccelli et al., Berana et al.\ and Nakagawa et al.",
              "fig: ts_co2", full=True, role="co2"),
        Panel(f"ts_water{v}", "Water: Moby Dick.", "fig: ts_water", role="other"),
        Panel(f"ts_R134a{v}", "R134a: Zhu and Elbel.", "fig: ts_r134a", role="other"),
    ]
    panels = _available(panels)
    first = _letters(panels, "co2")
    others = " and ".join(f"({string.ascii_lowercase[i]})" for i, p in enumerate(panels) if p.role == "other")
    caption = (
        rf"Inlet isentropes of the {len(CASES)} cases in the T–s diagram, with the saturation line, the critical "
        rf"isobar,{TS_ISOLINES[v]} and the spinodals of the Helmholtz equation of state, which bound the metastable "
        r"states of superheated liquid (blue) and supersaturated vapour (red). Open circles mark the inlet total "
        r"state, filled circles the static pressure at the outlet of each case; each line ends at the lowest static "
        r"pressure reached in the nozzle. Cases with the same inlet total state share a line. Entropy production by "
        r"friction and shocks is not shown."
        + (f" Legend of {others} as in {first}." if others and first else ""))
    return "fig: ts_isentropes", "htbp", panels, caption


def _swatch(layers: int = 1) -> str:
    """Rectangle in the colour of the two-phase shading, laid layers times, as it appears on white paper."""
    alpha = 1 - (1 - TWO_PHASE_SHADING["alpha"]) ** layers
    colour = "".join(f"{round(255 * (1 - alpha * (1 - c))):02X}" for c in to_rgb(TWO_PHASE_SHADING["color"]))
    return rf"\protect\textcolor[HTML]{{{colour}}}{{\protect\rule{{1.2em}}{{0.7em}}}}"


MODEL_NAMES = {"hem": "HEM", "wood": "Wood"}


def _model(key: str) -> str:
    """Two-phase speed of sound of a run (TWO_PHASE_SOUND_SPEED_MODEL, HEM by default)."""
    return config_value(key, "FLUID", "TWO_PHASE_SOUND_SPEED_MODEL", "hem").lower()


def _marks_sentence(keys: list[str], panels: str = "") -> str:
    """The shading of the two-phase region and the sonic crossings (figures_profiles.mark_phases_and_sonic)
    of the runs of the cases keys, in the panels given by their letters, or in all panels."""
    models = sorted({_model(k) for k in keys})
    if len(models) == 1:
        speed = f"the {MODEL_NAMES[models[0]]} speed of sound, which the runs use,"
    else:
        speed = "the speed of sound the run uses (" + "; ".join(
            f"{MODEL_NAMES[m]} for " + ", ".join(CASES[k].name for k in keys if _model(k) == m) for m in models) + ")"
    hem = ""
    if "wood" in models:
        hem = (", and dash-dotted grey lines where that with the HEM speed of sound does" if len(models) == 1 else
               ", and, for the runs with the Wood speed of sound, dash-dotted grey lines where that with the HEM "
               "speed of sound does")
    return (f" {f'In {panels}, the' if panels else 'The'} two-phase region is shaded ({_swatch()}), dotted grey "
            f"lines mark where the Mach number with {speed} crosses 1, from subsonic to supersonic or back{hem}.")


def _throat_sentence(note: str = "") -> str:
    """The line at the geometric throat (figures_profiles.SHOW_THROAT), with an optional note in brackets."""
    if not SHOW_THROAT:
        return ""
    return (" A thin solid grey line marks the geometric throat, the smallest cross-section of the nozzle"
            + (f" ({note})" if note else "") + ".")


def _mach_sentence(panels: dict) -> str:
    """The strip of the Mach number and the speed of sound (figures_profiles.MACH_STRIP), with the two-phase
    speed of sound of the runs in the panels (TWO_PHASE_SOUND_SPEED_MODEL, HEM by default)."""
    if not MACH_STRIP:
        return ""
    names = " or ".join(MODEL_NAMES[m] for m in sorted({_model(k) for k in _keys(panels)}))
    return (rf" The lowest strip shows the Mach number (solid) and the speed of sound (dashed, right axis) with the "
            rf"{names} speed of sound, which the runs use, as the subscripts note.")


def _volume_clause(alpha: str) -> str:
    """The volume fraction in the phase strip (figures_profiles.VOLUME_FRACTION)."""
    return rf" and its volume fraction {alpha} (dashed, right axis)" if VOLUME_FRACTION else ""


def _keys(panels: dict) -> list[str]:
    """Cases of the pressure panels."""
    return [k for keys, _ in panels.values() for k in keys]


def _band_sentence() -> str:
    return r" The band around a profile is the range of the pressure over the last 10\,\% of the iterations."


def pressure_cioffi() -> tuple[str, str, list[Panel], str]:
    # the panel name lists its cases (P1_P2); a Lettieri panel holds both variants of one expansion (L1)
    panels = [Panel(f"pressure_{name}", ", ".join(name.split("_")), f"fig: pressure_{name}", role="pressure")
              for name in PANELS_CIOFFI]
    panels.append(Panel("phase_lettieri", "L1, L5: liquid mass fraction, with friction", "fig: phase_lettieri",
                        role="phase"))
    panels = _available(panels)
    phase = _letters(panels, "phase")
    caption = (
        rf"Cases of Cioffi et al.: {_letters(panels, 'pressure')} static pressure along the nozzle, normalized with the "
        r"inlet total pressure, against the 1D HEM of Cioffi et al.\ \cite{cioffi2025} and, for P1 to P4, the wall "
        r"pressure of the CFD of Petruccelli et al.\ \cite{petruccelli2025} as Cioffi et al.\ plot it (verification, "
        r"black lines), and the measurements of Lettieri et al.\ \cite{lettieri2018} and Berana et al.\ "
        r"\cite{berana2009} (validation, black markers)"
        + (r", with the liquid mass fraction $y_\mathrm{L}$ below, against that of Cioffi et al.\ for L1 and L5 "
           r"with friction" + _volume_clause(r"$\alpha_\mathrm{L}$") if PHASE_STRIP else "")
        + (f"; {phase} liquid mass fraction of L1 and L5 with friction" if phase else "")
        + "." + _mach_sentence(PANELS_CIOFFI) + _marks_sentence(_keys(PANELS_CIOFFI))
        + f" In the panels with two runs, both are marked, so that the shading is darker ({_swatch(2)}) where both "
          "are two-phase."
        + _throat_sentence()
        + r" The nozzle contour is drawn in grey, with its own axis." + _band_sentence())
    return "fig: pressure_cioffi", "p", panels, caption


def pressure_tammone() -> tuple[str, str, list[Panel], str]:
    panels = [Panel(f"pressure_{name}", CASES[name].name, f"fig: pressure_{name}", role="pressure")
              for name in PANELS_TAMMONE]
    panels.append(Panel("phase_tammone", "Vapour quality of all flashing cases", "fig: phase_tammone", role="phase"))
    panels = _available(panels)
    phase = _letters(panels, "phase")
    notes = ["for the Moby Dick nozzle, the end of its straight section"] if any(
        p.name.startswith("pressure_MD") for p in panels) else []
    notes += [rf"in {phase}, $\xi = 0$"] if phase else []
    caption = (
        rf"Flashing cases: {_letters(panels, 'pressure')} static pressure along the nozzle, normalized with the inlet "
        r"total pressure, against the 1D models of Tammone \cite{tammone_two-phase_2023} (verification, black lines: "
        r"isentropic HEM, HEM with the friction multiplier of Richardson or Friedel, DEM0 with Richardson's multiplier) "
        r"and the measurements of Nakagawa et al.\ \cite{Nakagawa01112009}, Zhu and Elbel \cite{ZHU2019258} and the "
        r"Moby Dick experiment \cite{de_lorenzo_benchmark_2017} (validation, black markers)"
        + (r", with the vapour quality $y_\mathrm{V}$ below" + _volume_clause(r"$\alpha_\mathrm{V}$")
           if PHASE_STRIP else "")
        + (f"; {phase} vapour quality against the normalized position $\\xi$, which is $-1$ at the inlet node, 0 at "
           r"the throat and 1 at the outlet node (for the Moby Dick nozzle, whose throat is a long straight section, "
           r"the throat is its last node)" if phase else "")
        + "." + _mach_sentence(PANELS_TAMMONE) + _marks_sentence(
            _keys(PANELS_TAMMONE), _letters(panels, "pressure") if phase else "")
        + _throat_sentence("; ".join(notes))
        + r" The nozzle contour is drawn in grey, with its own axis." + _band_sentence())
    return "fig: pressure_tammone", "p", panels, caption


def convergence(df: pd.DataFrame | None) -> tuple[str, str, list[Panel], str]:
    panels = [Panel(f"convergence_{slug(family)}", family if family in ("Zhu and Elbel", "Moby Dick") else
                    f"{family} et al.", f"fig: convergence_{slug(family)}", role="residual") for family in FAMILIES]
    panels.append(Panel("convergence_change", r"Change over the last 10\,\% of the iterations",
                        "fig: convergence_change", full=True, role="change"))
    panels = _available(panels)
    change = _letters(panels, "change")
    exponent = int(round(math.log10(FLOOR)))
    few = ""
    if df is not None and "drift_steps" in df:
        keys = [k for k in df.case if int(df.loc[df.case == k, "drift_steps"].iloc[0]) < 3]
        if keys:
            few = (rf" For {_names(keys)}, fewer than three saved steps fall in this "
                   r"interval, so that their change is less informative.")
    caption = (
        rf"Iterative convergence of the {len(CASES)} cases. {_letters(panels, 'residual')} Residual of the mass "
        r"equation, normalized with its largest value of the first five iterations, up to the end of the run."
        + (rf" {change} Change over the saved steps of the last 10\,\% of the iterations of the pressure (largest over "
           r"the nodes, in $p_0$) and of the mass flow rate at the throat and inlet nodes (in the final throat value), "
           rf"coloured per set as in \autoref{{fig: ts_isentropes}}; values below $10^{{{exponent}}}$ are drawn at "
           rf"$10^{{{exponent}}}$." + few if change else ""))
    return "fig: convergence", "p", panels, caption


def mach() -> tuple[str, str, list[Panel], str]:
    panels = _available([Panel(f"mach_{key}", CASES[key].name, f"fig: mach_{key.split('_friction')[0]}", role=key)
                         for key in MACH_CASES])
    listed = [f"{_letters(panels, p.role)} {p.subcaption}" for p in panels]
    listing = listed[0] if len(listed) == 1 else ", ".join(listed[:-1]) + " and " + listed[-1]
    references = "".join(
        f"; {_letters(panels, key)} also shows the Mach number of {label}" + (r"\ \cite{cioffi2025}" if "Cioffi" in label else "")
        for key, (_, label) in MACH_REFERENCES.items() if _letters(panels, key))
    caption = (
        r"Mach number along the nozzle with the HEM speed of sound (solid) and with the speed of sound of Wood "
        rf"(dashed), both evaluated on the same solution, for {listing}{references}."
        + _marks_sentence([p.role for p in panels])
        + _throat_sentence()
        + r" The nozzle contour is drawn in grey, with its own axis.")
    return "fig: mach", "htbp", panels, caption


def sonic_onset() -> tuple[str, str, list[Panel], str]:
    caption = (
        r"Position, relative to the throat, of the onset of phase change, the sonic point with the HEM speed of sound "
        r"and with the speed of sound of Wood, and the shock, for all cases, on the normalized coordinate $\xi$ ($-1$ "
        r"at the inlet node, 0 at the throat, 1 at the outlet node; for the Moby Dick nozzle, the throat is the last "
        r"node of its straight section). Markers of one case are drawn slightly apart vertically, so that coinciding "
        r"positions remain visible; colours per set as in \autoref{fig: ts_isentropes}. A missing marker means that "
        r"the event does not occur.")
    return "fig: sonic_onset", "htbp", _available([Panel("sonic_onset", full=True)]), caption


PREVIEW_PREAMBLE = r"""\documentclass[11pt,a4paper]{report}
\usepackage[margin=2.5cm]{geometry}
\usepackage{amsmath,graphicx,xcolor}
\usepackage[caption=false]{subfig}
\usepackage{hyperref}
\begin{document}
"""


def make(df: pd.DataFrame | None = None) -> None:
    """Writes the figure environments to LATEX; df (summary.csv) only adds the cases with few saved steps
    to the caption of the convergence figure."""
    LATEX.mkdir(parents=True, exist_ok=True)
    figures = {"fig_ts_isentropes": ts_isentropes(), "fig_pressure_cioffi": pressure_cioffi(),
               "fig_pressure_tammone": pressure_tammone(), "fig_convergence": convergence(df),
               "fig_mach": mach(), "fig_sonic_onset": sonic_onset()}
    preview = [PREVIEW_PREAMBLE]
    written = []
    for name, (label, placement, panels, caption) in figures.items():
        if not panels:
            print(f"  {name}: no panels, not written")
            continue
        rowSpace = "0.2cm" if name == "fig_ts_isentropes" else "0.1cm"
        header = "% Generated by thesis_works/chapter_5/make_chapter5.py (figures_latex.py); do not edit by hand.\n"
        (LATEX / f"{name}.tex").write_text(header + _environment(label, placement, panels, caption, PREFIX, rowSpace),
                                           encoding="utf-8")
        # the preview sits in output/latex/, next to output/figures/
        preview.append(_environment(label, placement, panels, caption, "../figures", rowSpace) + r"\clearpage" + "\n")
        written.append(name)
        print(f"  latex {name}")
    (LATEX / "all_figures.tex").write_text("".join(rf"\input{{{name}}}" + "\n" for name in written), encoding="utf-8")
    (LATEX / "figures_preview.tex").write_text("".join(preview) + r"\end{document}" + "\n", encoding="utf-8")
    print("  latex all_figures, figures_preview")
