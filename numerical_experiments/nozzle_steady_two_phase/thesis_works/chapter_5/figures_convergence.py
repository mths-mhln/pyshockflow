"""Iterative convergence of all cases, in small figures that LaTeX composes:

    convergence_<set>.pdf     residual of the mass equation of the cases of one set, divided by its largest
                              value of the first five iterations, against the iteration, up to the stop;
    convergence_change.pdf    change of the solution over the saved steps of the last 10 % of the
                              iterations, per case: the largest range of the pressure over the nodes (in p0),
                              and the range of the mass flow rate at the throat and inlet nodes (in the
                              final throat value). Values below 1e-6 are drawn at 1e-6.
"""

from __future__ import annotations

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import ScalarFormatter

import style
from cases import CASES, FAMILIES
from results import available, load
from style import FAMILY_COLORS, FONT_FULL, FULL_WIDTH, HALF_WIDTH, LEGEND_STYLE, LINE_COLORS, new_figure, place_legend

FLOOR = 1e-6


def slug(family: str) -> str:
    return family.lower().replace(" and ", "_").replace(" ", "_")


def residual_panel(family: str) -> None:
    keys = [k for k in FAMILIES[family] if load(k) is not None]
    if not keys:
        return
    fig, ax = new_figure(size=(HALF_WIDTH, 2.0))
    for i, key in enumerate(keys):
        sol = load(key)
        residual = sol.residuals["Mass"]
        ax.semilogy(sol.residuals["iterIdx"], residual / residual[:5].max(), color=LINE_COLORS[i], lw=0.7,
                    label=CASES[key].name, zorder=3 + i)
    ax.set_xlim(0, max(load(k).residuals["iterIdx"][-1] for k in keys))
    formatter = ScalarFormatter(useMathText=True)
    formatter.set_powerlimits((-3, 3))
    ax.xaxis.set_major_formatter(formatter)
    ax.set_xlabel("Iteration (-)")
    ax.set_ylabel(r"$R_\rho / R_{\rho,\mathrm{max}}$ (-)")
    place_legend(ax, maxHeadroom=0.0, **LEGEND_STYLE)
    style.save(fig, f"convergence_{slug(family)}")


def change_panel() -> None:
    keys = available()
    fig, ax = new_figure(size=(FULL_WIDTH, 2.3), font=FONT_FULL)
    for k, key in enumerate(keys):
        drift = load(key).drift()
        color = FAMILY_COLORS[CASES[key].family]
        ax.semilogy(k, max(drift["drift_pressure"], FLOOR), "o", color=color, ms=4.5, zorder=4)
        ax.semilogy(k, max(drift["drift_mdot_throat"], FLOOR), "s", color=color, mfc="white", mew=0.9, ms=4.5, zorder=4)
        ax.semilogy(k, max(drift["drift_mdot_inlet"], FLOOR), "^", color=color, mfc="white", mew=0.9, ms=4.5, zorder=4)
    ax.set_xticks(range(len(keys)), [CASES[k].name for k in keys], rotation=45, ha="right", rotation_mode="anchor")
    ax.tick_params(axis="x", which="both", top=False, bottom=False)
    ax.set_xlim(-0.6, len(keys) - 0.4)
    ax.set_ylim(0.5 * FLOOR, 2.0)
    ax.set_ylabel("Change over the\nlast 10 % (-)")
    ax.grid(axis="y", which="major", color="0.9", lw=0.5, zorder=0)
    handles = [Line2D([], [], ls="none", marker="o", color="0.3", ms=4.5),
               Line2D([], [], ls="none", marker="s", color="0.3", mfc="white", mew=0.9, ms=4.5),
               Line2D([], [], ls="none", marker="^", color="0.3", mfc="white", mew=0.9, ms=4.5)]
    labels = [r"pressure, $\max_x \Delta p / p_0$", r"mass flow rate, throat node", r"mass flow rate, inlet node"]
    place_legend(ax, maxHeadroom=0.0, handles=handles, labels=labels, ncol=3, **LEGEND_STYLE)
    style.save(fig, "convergence_change")


def make() -> None:
    for family in FAMILIES:
        residual_panel(family)
    change_panel()
