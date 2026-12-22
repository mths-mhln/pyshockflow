"""Case table of Chapter 5: configuration file, reference data and figure settings of every case.

Everything that is specific to a case or to the thesis lives here, so that the other modules only
contain logic. All paths are relative to numerical_experiments/nozzle_steady_two_phase/ (BASE), the
folder in which main.py runs the simulations.

To add a case: add a Case to CASES, put it in a FAMILY, and give it a panel in figures_profiles.py
(PANELS_CIOFFI or PANELS_TAMMONE) and a line in figures_ts.py (TS_LINES).
"""

from __future__ import annotations

import configparser
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

BASE = Path(__file__).resolve().parents[2]          # nozzle_steady_two_phase/
CHAPTER = Path(__file__).resolve().parent            # nozzle_steady_two_phase/thesis_works/chapter_5/
OUTPUT = CHAPTER / "output"                          # figures/, tables/, summary.csv, numbers.md

VER = "verification_data"
VAL = "validation_data"


@dataclass(frozen=True)
class Reference:
    """Reference data of one case, in SI units (x in m).

    kind: "verification" (a 1D model: black line) or "validation" (an experiment: black markers).
    metric: True for the reference against which the pressure deviation of the results table is
    computed; at most one per kind and case.
    """
    path: str
    label: str
    kind: str
    metric: bool = False

    @property
    def exists(self) -> bool:
        return (BASE / self.path).is_file()


@dataclass(frozen=True)
class Case:
    key: str                     # config file stem, e.g. "L1_friction"
    name: str                    # name in the thesis, e.g. "L1-friction"
    family: str                  # set of cases, see FAMILIES
    config: str                  # configuration file, relative to BASE
    pressure: tuple = ()         # Reference objects for the pressure
    phase: tuple = ()            # Reference objects for the liquid mass fraction or vapour quality

    def references(self, kind: str, variable: str = "pressure") -> list[Reference]:
        refs = self.pressure if variable == "pressure" else self.phase
        return [r for r in refs if r.kind == kind and r.exists]

    def metric_reference(self, kind: str) -> Reference | None:
        refs = self.references(kind)
        return next((r for r in refs if r.metric), refs[0] if refs else None)


# ------------------------------------------------------------------------------------- cases
def _lettieri(n: int, variant: str) -> Case:
    other = "smooth" if variant == "friction" else "friction"
    return Case(
        key=f"L{n}_{variant}", name=f"L{n}-{variant}", family="Lettieri",
        config=f"inputs/config_files/lettieri/L{n}_{variant}.ini",
        pressure=(
            Reference(f"{VER}/lettieri/L{n}_{variant}__pressure.csv", f"Cioffi et al., {variant}", "verification", True),
            Reference(f"{VER}/lettieri/L{n}_{other}__pressure.csv", f"Cioffi et al., {other}", "verification"),
            Reference(f"{VAL}/lettieri/L{n}_friction__pressure.csv", "Lettieri et al. (exp.)", "validation", True),
        ),
        phase=(Reference(f"{VER}/lettieri/L{n}_friction__LiquidMassFraction.csv", "Cioffi et al., friction", "verification", True),)
        if variant == "friction" else (),
    )


def _petruccelli(n: int) -> Case:
    # No validation data: Petruccelli et al. is itself a CFD study. Its wall pressure (2D axisymmetric RANS,
    # Hertz-Knudsen phase change), as Cioffi et al. (2025, Fig. 9) plot it, is a second verification line;
    # the deviation of the results table stays against Cioffi's 1D HEM, the model of the tool.
    return Case(
        key=f"P{n}", name=f"P{n}", family="Petruccelli", config=f"inputs/config_files/petruccelli/P{n}.ini",
        pressure=(
            Reference(f"{VER}/petruccelli/P{n}_friction__pressure.csv", "Cioffi et al.", "verification", True),
            Reference(f"{VER}/petruccelli/P{n}__pressure_petruccelli.csv", "Petruccelli et al., CFD", "verification"),
        ),
    )


def _berana(n: int) -> Case:
    return Case(
        key=f"B{n}", name=f"B{n}", family="Berana", config=f"inputs/config_files/berana/B{n}.ini",
        pressure=(
            Reference(f"{VER}/berana/B{n}_friction__pressure.csv", "Cioffi et al.", "verification", True),
            Reference(f"{VAL}/berana/B{n}_pressure.csv", "Berana et al. (exp.)", "validation", True),
        ),
    )


def _nakagawa(key: str, frictionModel: str) -> Case:
    # Tammone (2023, Fig. 3.13 and 3.14): her 1D HEM, isentropic and with a two-phase friction
    # multiplier. The deviation of the results table is taken against the latter, since the
    # isentropic HEM has no friction, which dominates these long, narrow nozzles.
    return Case(
        key=key, name=key.replace("_", "-"), family="Nakagawa", config=f"inputs/config_files/nakagawa/{key}.ini",
        pressure=(
            Reference(f"{VER}/nakagawa/{key}__pressure_isentropic.csv", "Tammone, HEM isentropic", "verification"),
            Reference(f"{VER}/nakagawa/{key}__pressure_{frictionModel.lower()}.csv",
                      f"Tammone, HEM {frictionModel}", "verification", True),
            Reference(f"{VAL}/nakagawa/{key}__pressure.csv", "Nakagawa et al. (exp.)", "validation", True),
        ),
    )


def _zhu_elbel(key: str) -> Case:
    # Tammone (2023, Fig. 3.17): her 1D HEM, isentropic (supersonic branch) and with Richardson's multiplier
    return Case(
        key=key, name=key.replace("_", "-"), family="Zhu and Elbel", config=f"inputs/config_files/zhu_elbel/{key}.ini",
        pressure=(
            Reference(f"{VER}/zhu_elbel/{key}__pressure_isentropic_supersonic.csv", "Tammone, HEM isentropic", "verification"),
            Reference(f"{VER}/zhu_elbel/{key}__pressure_richardson_subsonic.csv", "Tammone, HEM Richardson", "verification", True),
            Reference(f"{VAL}/zhu_elbel/{key}__pressure.csv", "Zhu and Elbel (exp.)", "validation", True),
        ),
    )


def _moby_dick(key: str) -> Case:
    # Tammone (2023, Fig. 3.15) gives no HEM for these cases, only her DEM0 with Richardson's
    # multiplier: a comparison between models rather than a verification.
    return Case(
        key=key, name=key.replace("_", "-"), family="Moby Dick", config=f"inputs/config_files/moby_dick/{key}.ini",
        pressure=(
            Reference(f"{VER}/moby_dick/{key}__pressure.csv", "Tammone, DEM0 Richardson", "verification", True),
            Reference(f"{VAL}/moby_dick/{key}__pressure.csv", "Super Moby Dick (exp.)", "validation", True),
        ),
    )


CASES: dict[str, Case] = {c.key: c for c in (
    _lettieri(1, "smooth"), _lettieri(1, "friction"), _lettieri(5, "smooth"), _lettieri(5, "friction"),
    _petruccelli(1), _petruccelli(2), _petruccelli(3), _petruccelli(4),
    _berana(1), _berana(2), _berana(3),
    _nakagawa("NA_6b", "Richardson"), _nakagawa("NA_7d", "Friedel"), _nakagawa("NA_9b", "Richardson"),
    _zhu_elbel("ZE_2a"), _zhu_elbel("ZE_10a"),
    _moby_dick("MD_20d"), _moby_dick("MD_120a"),
)}

# Sets of cases in the order of the chapter, with the source of their reference data.
FAMILIES: dict[str, list[str]] = {}
for _case in CASES.values():
    FAMILIES.setdefault(_case.family, []).append(_case.key)
SOURCE = {"Lettieri": "cioffi", "Petruccelli": "cioffi", "Berana": "cioffi",
          "Nakagawa": "tammone", "Zhu and Elbel": "tammone", "Moby Dick": "tammone"}
# Reference column of the case table: the origin of each set of cases, with the citation keys of the
# thesis, and whether that study is experimental or numerical.
FAMILY_REFERENCES = {
    "Lettieri": (r"Lettieri et al.\ \cite{lettieri2018}", "experimental"),
    "Petruccelli": (r"Petruccelli et al.\ \cite{petruccelli2025}", "numerical"),
    "Berana": (r"Berana et al.\ \cite{berana2009}", "experimental"),
    "Nakagawa": (r"Nakagawa et al.\ \cite{Nakagawa01112009}", "experimental"),
    "Zhu and Elbel": (r"Zhu \& Elbel\ \cite{ZHU2019258}", "experimental"),
    "Moby Dick": (r"Moby Dick\ \cite{de_lorenzo_benchmark_2017}", "experimental"),
}


# Mass flow rates reported by the sources, in their own units, copied into summary.csv for the text.
# Lettieri: Cioffi et al. (2025, Table 3: their 1D HEM with the HLL scheme, and the 2D CFD of Romei and
# Persico with the mixture model), in kg/(s m) for the half channel per unit depth. Nakagawa and Zhu and
# Elbel: Tammone (2023, Tables 3.8 and 3.9), in kg/s for the nozzle of 3 mm width (Nakagawa) or the
# axisymmetric nozzle (Zhu and Elbel).
REFERENCE_MASS_FLOW = {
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


# ------------------------------------------------------------------------------------- config access
@lru_cache(maxsize=None)
def read_config(key: str) -> configparser.ConfigParser:
    """The configuration file of a case (keys case sensitive)."""
    parser = configparser.ConfigParser()
    parser.optionxform = str
    if not parser.read(BASE / CASES[key].config):
        raise FileNotFoundError(BASE / CASES[key].config)
    return parser


def config_value(key: str, section: str, option: str, fallback: str = "") -> str:
    return read_config(key).get(section, option, fallback=fallback).strip()


def inlet_state(key: str) -> tuple[float, float, str]:
    """(p0, second value, 'T' or 'Q'): a second value between 0 and 1 is a vapour quality, as in the tool."""
    p0, second = (float(v) for v in config_value(key, "BOUNDARY CONDITIONS", "INLET_CONDITIONS_VALUES").split(","))
    return p0, second, ("Q" if 0.0 <= second <= 1.0 else "T")


def results_folder(key: str) -> Path:
    return BASE / "Results" / config_value(key, "OUTPUT", "RESULTS_SUBDIRECTORY_NAME")


def terminal_output(key: str) -> Path:
    """Console output of a run, if it was redirected as in main.py:
    python main.py inputs/config_files/<set>/<case>.ini > terminal_outputs/<set>/<case>.txt"""
    config = Path(CASES[key].config)
    return BASE / "terminal_outputs" / config.parent.name / f"{config.stem}.txt"
