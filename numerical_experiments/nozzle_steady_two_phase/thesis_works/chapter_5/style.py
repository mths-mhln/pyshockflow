"""Figure style of Chapter 5: the style of the tool's post-processing (post_processing.PLOT_STYLE,
LINE_COLORS, nozzle silhouette on a grey axis of its own, legend placed clear of the data), at the
sizes at which the figures are included, so that the fonts appear at their true size:

    FULL   = 6.2 in wide, the text width, included with width=\\textwidth;
    HALF   = 3.05 in wide, included with width=0.49\\textwidth in a \\subfloat.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")  # figures are only saved; the make script never opens windows
import matplotlib.pyplot as plt  # noqa: E402

# Legend placement clear of the data, shared with the tool's standard figures.
from pyshockflow.post_processing import (LEGEND_STYLE, LINE_COLORS, TNAVY, TUDELFT_BLUE,  # noqa: E402,F401
                                         place_legend, use_plot_style)

FULL_WIDTH = 6.2
HALF_WIDTH = 3.05
HALF_SIZE = (HALF_WIDTH, 2.25)
FONT_FULL = 9
FONT_HALF = 8
RED, ORANGE, PURPLE, GREEN = LINE_COLORS[2:6]

# One colour per set of cases, in every figure that shows several sets. Moby Dick (water, liquid
# side) gets the dark navy, which stands out on the blue superheated-liquid zone of the T-s diagram.
FAMILY_COLORS = {"Lettieri": TUDELFT_BLUE, "Petruccelli": RED, "Berana": ORANGE,
                 "Nakagawa": PURPLE, "Zhu and Elbel": GREEN, "Moby Dick": TNAVY}

# Reference data are always black: verification (1D models) as lines, validation (experiments) as markers.
VERIFICATION_STYLES = ("--", "-.", ":")
VALIDATION_MARKERS = ("s", "o", "^", "D")

FORMATS: tuple[str, ...] = ("pdf",)   # set by make_chapter5.py
FIGURES: Path | None = None           # set by make_chapter5.py


def axial_label(ax) -> None:
    ax.set_xlabel(r"Axial position $x$ (mm)")


def nozzle_silhouette(ax, solution, fraction: float = 0.35, labelled: bool = True):
    """Nozzle contour as a grey silhouette in the lower part of ax, on a twin axis whose ticks and
    label are grey, as in post_processing.generate_fluid_state_var_profile_figs. Returns the twin axis,
    which place_legend() must avoid."""
    cx, cy = (1e3 * c for c in solution.contour)
    twin = ax.twinx()
    twin.fill_between(cx, 0, cy, color="0.85", linewidth=0)
    twin.plot(cx, cy, color="0.3", linewidth=1.2)
    twin.set_ylim(0, cy.max() / fraction)
    if labelled:
        name = r"Half-height $y$" if solution.topology == "planar" else r"Radius $r$"
        twin.set_ylabel(f"{name} (mm)", color="0.4")
        twin.tick_params(axis="y", which="both", colors="0.4")
    else:
        twin.set_yticks([])
        twin.minorticks_off()
    ax.tick_params(which="both", right=False)
    ax.set_zorder(twin.get_zorder() + 1)
    ax.patch.set_visible(False)
    return twin


def save(fig, name: str) -> None:
    """Save fig as FIGURES/<name>.<format> for every format in FORMATS, and close it."""
    FIGURES.mkdir(parents=True, exist_ok=True)
    for fmt in FORMATS:
        fig.savefig(FIGURES / f"{name}.{fmt}", dpi=200 if fmt == "png" else None)
    plt.close(fig)
    print(f"  figure {name}")


def new_figure(size=HALF_SIZE, font: float = FONT_HALF, **subplots):
    use_plot_style(font)
    return plt.subplots(figsize=size, **subplots)
