"""Tables, figures and numbers of the grid convergence study, from output/data/ only: this script never
starts a simulation (run_grid_study.py does), and works with whatever runs are available.

    python make_grid_latex.py                          # into output/tables, output/figures, output/latex, output/numbers.md
    python make_grid_latex.py --thesis-dir <path>      # and copy tables/ and figures/ there
    python make_grid_latex.py --formats pdf png        # also PNG previews

Method. Every quantity phi of a case is known on three meshes, phi_3 (coarse), phi_2 and phi_1 (fine),
with cell sizes h_i = 1/(N_i - 1) and ratios r21 = h2/h1, r32 = h3/h2. Following Celik et al. (2008,
"Procedure for estimation and reporting of uncertainty due to discretization in CFD applications",
J. Fluids Eng. 130, 078001):
    e21 = phi_2 - phi_1, e32 = phi_3 - phi_2, R = e21/e32: monotone convergence if 0 < R < 1,
    oscillatory if R < 0, divergent if R > 1;
    apparent order p from |ln|e32/e21| + ln((r21^p - s)/(r32^p - s))| / ln r21, s = sign(e32/e21).
The safety factor follows Oberkampf and Roy (2010, Verification and Validation in Scientific
Computing, Sec. 8.7): the scheme is first order (no MUSCL), so the formal order is 1; if the
convergence is monotone and p lies within 10 % of 1, Fs = 1.25 and p is used, otherwise Fs = 3 with
p = min(max(0.5, p), 1), and with p = 1 and the larger of |e21| and |e32| for oscillatory or divergent
convergence. The grid convergence index (GCI) bounds the discretization error of each mesh:
    fine:   Fs |e21| / (r21^p - 1);   medium: Fs |e32| / (r32^p - 1);   coarse: Fs |e32| r32^p / (r32^p - 1),
and phi_ext = phi_1 + (phi_1 - phi_2)/(r21^p - 1) estimates the value on an infinitely fine mesh.

Attribution. The pressure deviation from a reference (chapter_5/results.py: mean |p - p_ref|/p0 at
the reference points) is computed on every mesh. Its GCI on the finest mesh, divided by the deviation,
is the share of the deviation that the grid can explain; the rest belongs to the model (and to the
reference). Iteration error: every run is compared with the state at which a check LOOSE_FACTOR times
looser would have stopped it (run_grid_study.py); this change bounds the iteration error of the
looser check, and should be small next to the GCI.

Outputs (tabular environments only; table environments and captions belong in the thesis):
    tables/tab_grid_gci_cioffi.tex, tab_grid_gci_tammone.tex   quantities on the three meshes, p, phi_ext, GCI
    tables/tab_grid_attribution.tex                            pressure deviation against its GCI
    tables/tab_grid_runs.tex                                   outcome, cost and iteration error of every run
    figures/grid_pressure_<set>.pdf                            pressure on the three meshes with the references
    figures/grid_mesh_change.pdf                               L1 change between meshes against cell size
    figures/grid_mdot_spread.pdf                               mass-flow spread against cell size
    figures/grid_change_per_transit.pdf                        change per transit of the finest runs
    latex/grid_study_preview.tex                               compiles all of the above on its own
    numbers.md, gci.csv                                        the numbers behind the text, every GCI
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import study
from study import CASES, DATA, LEVELS, LOOSE_FACTOR, OUTPUT, PATIENCE, TOLERANCE, run_id

import style  # noqa: E402  chapter_5/style.py: sizes, fonts, colours (sets the matplotlib backend)
import matplotlib.pyplot as plt  # noqa: E402
from cases import FAMILIES, SOURCE  # noqa: E402
from results import reference_profile  # noqa: E402

FORMAL_ORDER = 1.0
# quantity, label, unit, relative (GCI in % of the value) or absolute (GCI in the unit)
QUANTITIES = [
    ("mdot_throat", r"$\dot m$ throat", "", True),
    ("mdot_spread_pct", r"$\dot m$ spread", r"\%", False),
    ("verification_dp_mean_pct", r"$\overline{\Delta p}$ verif.", r"\% $p_0$", False),
    ("validation_dp_mean_pct", r"$\overline{\Delta p}$ valid.", r"\% $p_0$", False),
    ("x_shock_mm", r"$x$ shock", "mm", False),
    ("x_onset_mm", r"$x$ onset", "mm", False),
    ("x_sonic_hem_mm", r"$x$ sonic (HEM)", "mm", False),
    ("quality_exit", r"$y_V$ exit", "-", False),
]
STYLES = {0: ":", 1: "--", 2: "-"}  # coarse, medium, fine


# ------------------------------------------------------------------------------------- data
def load_runs() -> pd.DataFrame:
    path = DATA / "runs.csv"
    if not path.is_file():
        sys.exit(f"no data in {DATA}: run run_grid_study.py first")
    return pd.read_csv(path)


def profile(key: str, nodes: int) -> pd.DataFrame | None:
    path = DATA / "profiles" / f"{run_id(key, nodes)}.csv"
    return pd.read_csv(path) if path.is_file() else None


def complete(runs: pd.DataFrame, key: str) -> bool:
    return all(((runs.case == key) & (runs.nodes_level == n)).any() for n in LEVELS[CASES[key].family])


def value(runs: pd.DataFrame, key: str, nodes: int, column: str) -> float:
    row = runs[(runs.case == key) & (runs.nodes_level == nodes)]
    return float(row[column].iloc[0]) if len(row) and column in row and pd.notna(row[column].iloc[0]) else np.nan


# ------------------------------------------------------------------------------------- GCI
def apparent_order(e21: float, e32: float, r21: float, r32: float) -> float:
    s = np.sign(e32 / e21)
    p = abs(np.log(abs(e32 / e21))) / np.log(r21)
    for _ in range(200):
        ratio = (r21 ** p - s) / (r32 ** p - s)
        if not np.isfinite(ratio) or ratio <= 0:
            return np.nan
        new = abs(np.log(abs(e32 / e21)) + np.log(ratio)) / np.log(r21)
        if abs(new - p) < 1e-10:
            return new
        p = new
    return p


def gci(phi3: float, phi2: float, phi1: float, n3: int, n2: int, n1: int) -> dict:
    """Celik et al. (2008) with the safety factors of Oberkampf and Roy (2010); see the module docstring."""
    out = dict(kind="", p=np.nan, p_used=np.nan, Fs=np.nan, phi_ext=np.nan,
               gci_fine=np.nan, gci_medium=np.nan, gci_coarse=np.nan)
    if not np.all(np.isfinite([phi3, phi2, phi1])):
        return out
    h1, h2, h3 = 1 / (n1 - 1), 1 / (n2 - 1), 1 / (n3 - 1)
    r21, r32 = h2 / h1, h3 / h2
    e21, e32 = phi2 - phi1, phi3 - phi2
    scale = max(abs(phi1), abs(phi2), abs(phi3), 1e-300)
    if abs(e21) <= 1e-12 * scale and abs(e32) <= 1e-12 * scale:
        return dict(out, kind="unchanged", Fs=0.0, phi_ext=phi1, gci_fine=0.0, gci_medium=0.0, gci_coarse=0.0)
    if abs(e32) <= 1e-12 * scale or abs(e21) <= 1e-12 * scale:
        R = 0.0 if abs(e21) <= 1e-12 * scale else np.inf
    else:
        R = e21 / e32
    if 0 <= R < 1:
        kind = "monotone"
        p = apparent_order(e21, e32, r21, r32) if R > 0 else np.nan
        if np.isfinite(p) and abs(p - FORMAL_ORDER) <= 0.1 * FORMAL_ORDER:
            Fs, pu = 1.25, p
        else:
            Fs, pu = 3.0, min(max(0.5, p), FORMAL_ORDER) if np.isfinite(p) else FORMAL_ORDER
        a21, a32 = abs(e21), abs(e32)
        ext = phi1 + (phi1 - phi2) / (r21 ** pu - 1)
    else:
        kind = "oscillatory" if R < 0 else "divergent"
        p, Fs, pu = np.nan, 3.0, FORMAL_ORDER
        a21 = a32 = max(abs(e21), abs(e32))
        ext = np.nan
    return dict(kind=kind, p=p, p_used=pu, Fs=Fs, phi_ext=ext,
                gci_fine=Fs * a21 / (r21 ** pu - 1), gci_medium=Fs * a32 / (r32 ** pu - 1),
                gci_coarse=Fs * a32 * r32 ** pu / (r32 ** pu - 1))


def gci_table(runs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for key in CASES:
        if not complete(runs, key):
            continue
        n3, n2, n1 = LEVELS[CASES[key].family]
        for column, label, unit, relative in QUANTITIES:
            phis = [value(runs, key, n, column) for n in (n3, n2, n1)]
            if not np.any(np.isfinite(phis)):
                continue
            g = gci(*phis, n3, n2, n1)
            rows.append(dict(case=key, quantity=column, label=label, unit=unit, relative=relative,
                             coarse=phis[0], medium=phis[1], fine=phis[2], n_coarse=n3, n_medium=n2, n_fine=n1, **g))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------- profiles
def l1_mesh_change(coarse: pd.DataFrame, fine: pd.DataFrame, variable: str) -> float:
    """delta_q of the thesis (Eq. mesh_change): coarse solution interpolated onto the fine nodes."""
    x = fine.x.to_numpy()
    w = np.gradient(x)
    q = fine[variable].to_numpy()
    return float(np.sum(w * np.abs(q - np.interp(x, coarse.x, coarse[variable]))) / np.sum(w * np.abs(q)))


def mesh_changes(runs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for key in CASES:
        levels = LEVELS[CASES[key].family]
        for a, b in zip(levels[:-1], levels[1:]):
            pa, pb = profile(key, a), profile(key, b)
            if pa is None or pb is None:
                continue
            changes = {f"delta_{v}": l1_mesh_change(pa, pb, v) for v in ("p", "rho", "u")}
            rows.append(dict(case=key, family=CASES[key].family, coarse=a, fine=b, h_fine=1 / (b - 1),
                             delta_max=max(changes.values()), **changes))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------- tables
def _f(v, fmt: str) -> str:
    try:
        return "--" if v is None or not np.isfinite(v) else format(v, fmt)
    except TypeError:
        return "--"


def _fmt_value(v: float, column: str) -> str:
    if column == "mdot_throat":
        return _f(v, ".4g")
    if column.startswith("x_"):
        return _f(v, ".2f")
    if column == "quality_exit":
        return _f(v, ".3f")
    return _f(v, ".2f")


def _gci_text(r) -> str:
    if r.relative:
        return _f(100 * r.gci_fine / abs(r.fine), ".2f") + r"\,\%" if np.isfinite(r.gci_fine) else "--"
    return _fmt_value(r.gci_fine, r.quantity)


def write(lines: list[str], name: str) -> None:
    path = OUTPUT / "tables" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"  table {name}")


def table_gci(table: pd.DataFrame, source: str) -> None:
    keys = [k for k in CASES if SOURCE[CASES[k].family] == source]
    lines = [r"\begin{tabular}{@{}llrrrrlrr@{}}", r"\toprule",
             r"Case & Quantity & Coarse & Medium & Fine & $p$ & Convergence & $\phi_{\mathrm{ext}}$ & GCI$_{\mathrm{fine}}$ \\",
             r"\midrule"]
    first = True
    for key in keys:
        rows = table[table.case == key]
        if rows.empty:
            continue
        if not first:
            lines.append(r"\addlinespace")
        first = False
        n = LEVELS[CASES[key].family]
        for i, r in enumerate(rows.itertuples()):
            name = f"{CASES[key].name} ({n[0]}/{n[1]}/{n[2]})" if i == 0 else ""
            unit = f" ({r.unit})" if r.unit else ""
            lines.append(f"{name} & {r.label}{unit} & {_fmt_value(r.coarse, r.quantity)} & {_fmt_value(r.medium, r.quantity)} & "
                         f"{_fmt_value(r.fine, r.quantity)} & {_f(r.p, '.2f')} & {r.kind} & "
                         f"{_fmt_value(r.phi_ext, r.quantity)} & {_gci_text(r)} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write(lines, f"tab_grid_gci_{source}.tex")


def attribution(table: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for column, kind in (("verification_dp_mean_pct", "verification"), ("validation_dp_mean_pct", "validation")):
        for r in table[table.quantity == column].itertuples():
            rows.append(dict(case=r.case, reference=kind, coarse=r.coarse, medium=r.medium, fine=r.fine,
                             extrapolated=r.phi_ext, gci=r.gci_fine, kind=r.kind,
                             grid_share_pct=100 * r.gci_fine / r.fine if r.fine > 0 else np.nan))
    return pd.DataFrame(rows)


def table_attribution(att: pd.DataFrame) -> None:
    lines = [r"\begin{tabular}{@{}llrrrrrr@{}}", r"\toprule",
             r"Case & Reference & \multicolumn{3}{c}{$\overline{\Delta p}$ (\% $p_0$)} & Extrapolated & GCI$_{\mathrm{fine}}$ & Grid share \\",
             r"\cmidrule(lr){3-5}", r" & & Coarse & Medium & Fine & (\% $p_0$) & (\% $p_0$) & (\%) \\", r"\midrule"]
    for key in CASES:
        for r in att[att.case == key].itertuples():
            lines.append(f"{CASES[key].name} & {r.reference} & {_f(r.coarse, '.2f')} & {_f(r.medium, '.2f')} & "
                         f"{_f(r.fine, '.2f')} & {_f(r.extrapolated, '.2f')} & {_f(r.gci, '.2f')} & {_f(r.grid_share_pct, '.0f')} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write(lines, "tab_grid_attribution.tex")


def iteration_errors(runs: pd.DataFrame) -> pd.DataFrame:
    def col(name):  # a run without a stop of the looser check has no _loose columns
        return runs[name] if name in runs else pd.Series(np.nan, index=runs.index)
    out = runs[["case", "nodes_level", "outcome", "transits", "iterations", "wall_hours", "change_per_transit_final"]].copy()
    out["dmdot_loose_pct"] = 100 * (col("mdot_throat_loose") - runs.mdot_throat).abs() / runs.mdot_throat.abs()
    out["ddp_loose"] = (col("verification_dp_mean_pct_loose") - col("verification_dp_mean_pct")).abs()
    out["l1_p_loose"] = col("l1_p_loose")
    out["transits_loose"] = col("transits_loose")
    return out


def table_runs(it: pd.DataFrame) -> None:
    lines = [r"\begin{tabular}{@{}lrlrrrrrrr@{}}", r"\toprule",
             r"Case & Nodes & Outcome & Transits & Iterations & Wall (h) & $D_{\mathrm{end}}$ & "
             r"\multicolumn{3}{c}{Change from the stop at $" + f"{LOOSE_FACTOR * TOLERANCE:g}" + r"$} \\",
             r"\cmidrule(lr){8-10}", r" & & & & & & & $\dot m$ (\%) & $\overline{\Delta p}$ (\% $p_0$) & $\delta_p$ \\",
             r"\midrule"]
    for key in CASES:
        rows = it[it.case == key].sort_values("nodes_level")
        for i, r in enumerate(rows.itertuples()):
            lines.append(f"{CASES[key].name if i == 0 else ''} & {r.nodes_level} & {r.outcome} & {_f(r.transits, '.1f')} & "
                         f"{int(r.iterations)} & {_f(r.wall_hours, '.1f')} & {_f(r.change_per_transit_final, '.1e')} & "
                         f"{_f(r.dmdot_loose_pct, '.3f')} & {_f(r.ddp_loose, '.3f')} & {_f(r.l1_p_loose, '.1e')} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write(lines, "tab_grid_runs.tex")


# ------------------------------------------------------------------------------------- figures
def figure_pressure(runs: pd.DataFrame) -> list[str]:
    names = []
    for family, keys in FAMILIES.items():
        keys = [k for k in keys if any(profile(k, n) is not None for n in LEVELS[family])]
        if not keys:
            continue
        cols = 2
        rows = int(np.ceil(len(keys) / cols))
        fig, axes = style.new_figure(size=(style.FULL_WIDTH, 2.3 * rows), font=style.FONT_HALF,
                                     nrows=rows, ncols=cols, squeeze=False)
        for ax, key in zip(axes.flat, keys):
            p0 = value(runs, key, LEVELS[family][-1], "p0")
            for i, n in enumerate(LEVELS[family]):
                prof = profile(key, n)
                if prof is not None:
                    p0 = p0 if np.isfinite(p0) else value(runs, key, n, "p0")
                    ax.plot(1e3 * prof.x, prof.p / p0, STYLES[i], color=style.TUDELFT_BLUE, lw=0.9, label=f"{n} nodes")
            for j, ref in enumerate(CASES[key].references("verification")):
                xr, pr = reference_profile(ref.path)
                ax.plot(1e3 * xr, pr / p0, style.VERIFICATION_STYLES[j % 3], color="k", lw=0.7, label=ref.label)
            for j, ref in enumerate(CASES[key].references("validation")):
                xr, pr = reference_profile(ref.path)
                ax.plot(1e3 * xr, pr / p0, style.VALIDATION_MARKERS[j % 4], color="k", ms=3, mfc="none", ls="none", label=ref.label)
            ax.set_title(CASES[key].name, fontsize=style.FONT_HALF)
            ax.set_xlabel(r"$x$ (mm)")
            ax.set_ylabel(r"$p/p_0$ (-)")
            ax.legend(fontsize=6, frameon=False)
        for ax in axes.flat[len(keys):]:
            ax.set_visible(False)
        fig.tight_layout()
        name = f"grid_pressure_{family.lower().replace(' ', '_')}"
        style.save(fig, name)
        names.append(name)
    return names


def figure_mesh_change(changes: pd.DataFrame) -> str | None:
    if changes.empty:
        return None
    fig, ax = style.new_figure(size=(style.FULL_WIDTH * 0.7, 3.0), font=style.FONT_HALF)
    for family, rows in changes.groupby("family", sort=False):
        color = style.FAMILY_COLORS.get(family, "k")
        for key, r in rows.groupby("case", sort=False):
            ax.loglog(r.h_fine, r.delta_max, "o-", color=color, ms=3, lw=0.8, label=family if key == rows.case.iloc[0] else None)
    h = np.array([changes.h_fine.min(), changes.h_fine.max()])
    ax.loglog(h, changes.delta_max.median() * h / h.mean(), "k--", lw=0.7, label="first order")
    ax.set_xlabel(r"Cell size of the finer mesh $1/(N-1)$ (-)")
    ax.set_ylabel(r"$\max_q \delta_q$ (-)")
    ax.legend(fontsize=6, frameon=False)
    fig.tight_layout()
    style.save(fig, "grid_mesh_change")
    return "grid_mesh_change"


def figure_spread(runs: pd.DataFrame) -> str | None:
    fig, ax = style.new_figure(size=(style.FULL_WIDTH * 0.7, 3.0), font=style.FONT_HALF)
    drawn = False
    for family, keys in FAMILIES.items():
        color = style.FAMILY_COLORS.get(family, "k")
        for j, key in enumerate(keys):
            rows = runs[runs.case == key].sort_values("nodes_level")
            if len(rows) < 2:
                continue
            ax.loglog(1 / (rows.nodes_level - 1), rows.mdot_spread_pct, "o-", color=color, ms=3, lw=0.8,
                      label=family if j == 0 else None)
            drawn = True
    if not drawn:
        plt.close(fig)
        return None
    ax.set_xlabel(r"Cell size $1/(N-1)$ (-)")
    ax.set_ylabel(r"Mass-flow spread (\%)")
    ax.legend(fontsize=6, frameon=False)
    fig.tight_layout()
    style.save(fig, "grid_mdot_spread")
    return "grid_mdot_spread"


def figure_change_per_transit(runs: pd.DataFrame) -> str | None:
    fig, ax = style.new_figure(size=(style.FULL_WIDTH, 3.0), font=style.FONT_HALF)
    drawn = False
    for family, keys in FAMILIES.items():
        color = style.FAMILY_COLORS.get(family, "k")
        for j, key in enumerate(keys):
            path = DATA / "residuals" / f"{run_id(key, LEVELS[family][-1])}.csv"
            if not path.is_file():
                continue
            res = pd.read_csv(path)
            ax.semilogy(res.Transits, res.ChangePerTransit, color=color, lw=0.5, alpha=0.8, label=family if j == 0 else None)
            drawn = True
    if not drawn:
        plt.close(fig)
        return None
    ax.axhline(TOLERANCE, color="k", lw=0.8, ls="--", label="tolerance")
    ax.axhline(LOOSE_FACTOR * TOLERANCE, color="0.5", lw=0.8, ls=":", label=f"{LOOSE_FACTOR:g} $\\times$ tolerance")
    ax.set_xlabel("Acoustic transits (-)")
    ax.set_ylabel("Change per transit $D$ (-)")
    ax.legend(fontsize=6, frameon=False, ncol=2)
    fig.tight_layout()
    style.save(fig, "grid_change_per_transit")
    return "grid_change_per_transit"


# ------------------------------------------------------------------------------------- numbers and preview
def write_numbers(runs, table, att, it, changes) -> None:
    meta = json.loads((DATA / "meta.json").read_text()) if (DATA / "meta.json").exists() else {}
    lines = ["# Numbers of the grid convergence study", "",
             f"Generated by make_grid_latex.py from {DATA}. Tolerance {TOLERANCE:g} per transit, patience "
             f"{PATIENCE:g} transit(s); code version {meta.get('commit', '?')[:10]}"
             + (" with uncommitted changes" if meta.get("uncommitted_changes") else "") + ".", ""]
    total = len(study.all_runs())
    lines += [f"Runs with data: {len(runs)} of {total}. Outcomes: "
              + ", ".join(f"{n} {o}" for o, n in runs.outcome.value_counts().items())
              + f". Wall time of all runs: {runs.wall_hours.sum():.1f} h.", ""]
    incomplete = [k for k in CASES if not complete(runs, k)]
    if incomplete:
        lines += ["Cases without all three meshes (no GCI): " + ", ".join(incomplete), ""]
    if not table.empty:
        lines += ["## Order of convergence", ""]
        for kind, n in table.kind.value_counts().items():
            lines.append(f"- {kind}: {n} of {len(table)} quantities")
        monotone = table[(table.kind == "monotone") & np.isfinite(table.p)]
        if len(monotone):
            lines.append(f"- apparent order of the monotone ones: median {monotone.p.median():.2f}, "
                         f"range {monotone.p.min():.2f} to {monotone.p.max():.2f}")
        lines.append("")
        lines += ["## GCI on the finest mesh", ""]
        for column, label, unit, relative in QUANTITIES:
            rows = table[table.quantity == column]
            if rows.empty:
                continue
            values = 100 * rows.gci_fine / rows.fine.abs() if relative else rows.gci_fine
            worst = rows.iloc[int(np.nanargmax(values.to_numpy()))] if np.isfinite(values).any() else None
            lines.append(f"- {column}: median {np.nanmedian(values):.3g}{' %' if relative else ' ' + unit.replace(chr(92), '')}, "
                         f"largest {np.nanmax(values):.3g} ({worst.case if worst is not None else '-'})")
        lines.append("")
    if not att.empty:
        lines += ["## Pressure deviation against its GCI (finest mesh)", "",
                  "| case | reference | deviation (% p0) | GCI (% p0) | grid share (%) | extrapolated | convergence |",
                  "|---|---|---|---|---|---|---|"]
        for r in att.itertuples():
            lines.append(f"| {r.case} | {r.reference} | {r.fine:.2f} | {r.gci:.3f} | {r.grid_share_pct:.0f} | "
                         f"{r.extrapolated:.2f} | {r.kind} |")
        lines.append("")
    if not it.empty:
        lines += ["## Iteration error (change from the stop of the looser check)", ""]
        lines.append(f"- largest change of the throat mass flow: {np.nanmax(it.dmdot_loose_pct):.3g} %")
        lines.append(f"- largest change of the pressure deviation: {np.nanmax(it.ddp_loose):.3g} % p0")
        lines.append(f"- largest L1 change of the pressure: {np.nanmax(it.l1_p_loose):.2g}")
        if not table.empty:
            ratios = []
            for r in table[table.quantity == "mdot_throat"].itertuples():
                change = it[(it.case == r.case) & (it.nodes_level == r.n_fine)].dmdot_loose_pct
                if len(change) and np.isfinite(change.iloc[0]) and r.gci_fine > 0:
                    ratios.append((change.iloc[0] / (100 * r.gci_fine / abs(r.fine)), r.case))
            if ratios:
                worst = max(ratios)
                lines.append(f"- throat mass flow, finest mesh: change / GCI at most {worst[0]:.3g} ({worst[1]})")
        unconverged = it[~it.outcome.astype(str).str.startswith("converged")]
        if len(unconverged):
            lines.append("- runs that did not stop by the check: "
                         + ", ".join(f"{r.case} N{r.nodes_level} ({r.outcome})" for r in unconverged.itertuples()))
        lines.append("")
    if not changes.empty:
        lines += ["## L1 change between meshes (thesis Eq. mesh_change)", "",
                  "| case | meshes | delta_p | delta_rho | delta_u |", "|---|---|---|---|---|"]
        for r in changes.itertuples():
            lines.append(f"| {r.case} | {r.coarse} -> {r.fine} | {r.delta_p:.2e} | {r.delta_rho:.2e} | {r.delta_u:.2e} |")
    (OUTPUT / "numbers.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("  numbers.md")


def write_preview(figures: list[str]) -> None:
    tables = sorted(p.name for p in (OUTPUT / "tables").glob("tab_grid_*.tex"))
    body = [r"\documentclass[a4paper,10pt]{article}", r"\usepackage[margin=1.5cm,landscape]{geometry}",
            r"\usepackage{booktabs,graphicx}", r"\begin{document}"]
    for t in tables:
        body += [r"\section*{" + t.replace("_", r"\_") + "}", r"{\scriptsize\input{../tables/" + t + "}}", r"\clearpage"]
    for f in figures:
        body += [r"\begin{figure}[p]\centering\includegraphics[width=0.9\linewidth]{../figures/" + f + r".pdf}"
                 r"\caption*{" + f.replace("_", r"\_") + r"}\end{figure}"]
    body.append(r"\end{document}")
    path = OUTPUT / "latex" / "grid_study_preview.tex"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(body) + "\n", encoding="utf-8")
    print("  latex/grid_study_preview.tex")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--thesis-dir", type=Path, help="copy tables/ and figures/ into this folder")
    parser.add_argument("--formats", nargs="+", default=["pdf"])
    args = parser.parse_args()
    style.FORMATS = tuple(args.formats)
    style.FIGURES = OUTPUT / "figures"

    runs = load_runs()
    table = gci_table(runs)
    table.to_csv(OUTPUT / "gci.csv", index=False)
    att = attribution(table) if not table.empty else pd.DataFrame()
    it = iteration_errors(runs)
    changes = mesh_changes(runs)
    print(f"{len(runs)} runs; GCI for {table.case.nunique() if not table.empty else 0} cases")
    for source in ("cioffi", "tammone"):
        if not table.empty:
            table_gci(table, source)
    if not att.empty:
        table_attribution(att)
    table_runs(it)
    figures = figure_pressure(runs)
    figures += [f for f in (figure_mesh_change(changes), figure_spread(runs), figure_change_per_transit(runs)) if f]
    write_numbers(runs, table, att, it, changes)
    write_preview(figures)
    if args.thesis_dir:
        for sub in ("tables", "figures"):
            shutil.copytree(OUTPUT / sub, args.thesis_dir / sub, dirs_exist_ok=True)
        print(f"copied tables/ and figures/ to {args.thesis_dir}")


if __name__ == "__main__":
    main()
