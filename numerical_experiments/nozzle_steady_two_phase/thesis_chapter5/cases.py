"""Case table of Chapter 5: configuration file, results folder and reference data of every case.

All paths are relative to numerical_experiments/nozzle_steady_two_phase/ (BASE below), the
folder in which main.py is run. The legend labels of the reference data are those of
postprocess.py; check them against the thesis before a figure goes in.

Reference mass flow rates (REFERENCE_MASS_FLOW) are not stored in the repository: fill them
in from the papers (see README_AI_CONTEXT.md), with the source in the comment. A value of
None leaves the corresponding columns of the summary table empty.
"""

import configparser
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent

VER = "verification_data"
VAL = "validation_data"


def _lettieri(case, variant):
    return dict(
        group="cioffi",
        config=f"inputs/config_files/lettieri/{case}_{variant}.ini",
        verification=[(f"{VER}/lettieri/{case}_{variant}__pressure.csv", "Cioffi et al.")],
        validation=[(f"{VAL}/lettieri/{case}_friction__pressure.csv", "Lettieri et al. (exp.)")],
        verificationLiquidMassFraction=(
            [(f"{VER}/lettieri/{case}_friction__LiquidMassFraction.csv", "Cioffi et al.")]
            if variant == "friction" else []
        ),
    )


def _petruccelli(n):
    return dict(
        group="cioffi",
        config=f"inputs/config_files/petruccelli/P{n}.ini",
        verification=[(f"{VER}/petruccelli/P{n}_friction__pressure.csv", "Cioffi et al.")],
        validation=[],  # Cioffi et al. give no validation data for the Petruccelli cases
    )


def _berana(n):
    return dict(
        group="cioffi",
        config=f"inputs/config_files/berana/B{n}.ini",
        verification=[(f"{VER}/berana/B{n}_friction__pressure.csv", "Cioffi et al.")],
        validation=[(f"{VAL}/berana/B{n}_pressure.csv", "Berana et al. (exp.)")],
    )


def _nakagawa(case, verification):
    return dict(
        group="tammone",
        config=f"inputs/config_files/nakagawa/{case}.ini",
        verification=[(f"{VER}/nakagawa/{case}__pressure_{suffix}.csv", label) for suffix, label in verification],
        validation=[(f"{VAL}/nakagawa/{case}__pressure.csv", "Nakagawa et al. (exp.)")],
    )


def _zhu_elbel(case):
    return dict(
        group="tammone",
        config=f"inputs/config_files/zhu_elbel/{case}.ini",
        verification=[
            (f"{VER}/zhu_elbel/{case}__pressure_isentropic_subsonic.csv", "Cioffi et al. isentropic, subsonic"),
            (f"{VER}/zhu_elbel/{case}__pressure_richardson_subsonic.csv", "Cioffi et al. Richardson, subsonic"),
        ],
        validation=[(f"{VAL}/zhu_elbel/{case}__pressure.csv", "Zhu and Elbel (exp.)")],
    )


def _moby_dick(case):
    return dict(
        group="tammone",
        config=f"inputs/config_files/moby_dick/{case}.ini",
        verification=[
            (f"{VER}/moby_dick/{case}__pressure.csv", "Tammone"),
            (f"{VER}/moby_dick/{case}__pressure_de_lorenzo.csv", "De Lorenzo et al."),
        ],
        validation=[(f"{VAL}/moby_dick/{case}__pressure.csv", "Super Moby Dick (exp.)")],
    )


_NA_ISENTROPIC_FRICTION = [
    ("isentropic", "Cioffi et al. isentropic"),
    ("richardson", "Cioffi et al. Richardson"),
    ("friedel", "Cioffi et al. Friedel"),
    ("romei_rough", "Romei and Persico, rough walls"),
    ("romei_smooth", "Romei and Persico, smooth walls"),
]

CASES = {
    "L1_smooth": _lettieri("L1", "smooth"),
    "L1_friction": _lettieri("L1", "friction"),
    "L5_smooth": _lettieri("L5", "smooth"),
    "L5_friction": _lettieri("L5", "friction"),
    "P1": _petruccelli(1),
    "P2": _petruccelli(2),
    "P3": _petruccelli(3),
    "P4": _petruccelli(4),
    "B1": _berana(1),
    "B2": _berana(2),
    "B3": _berana(3),
    "NA_6b": _nakagawa("NA_6b", _NA_ISENTROPIC_FRICTION),
    "NA_7d": _nakagawa("NA_7d", [
        ("isentropic", "Cioffi et al. isentropic"),
        ("friedel", "Cioffi et al. Friedel"),
        ("angielczyk_dem0", "Angielczyk et al. DEM0"),
    ]),
    "NA_9b": _nakagawa("NA_9b", _NA_ISENTROPIC_FRICTION),
    "ZE_2a": _zhu_elbel("ZE_2a"),
    "ZE_10a": _zhu_elbel("ZE_10a"),
    "MD_20d": _moby_dick("MD_20d"),
    "MD_120a": _moby_dick("MD_120a"),
}

# Reference mass flow rate [kg/s, or kg/(s m) for planar nozzles of unit depth], with its source.
# TO FILL from the papers; see README_AI_CONTEXT.md. Example: "NA_9b": (0.0xx, "Tammone Table 3.8, exp.").
REFERENCE_MASS_FLOW = {key: None for key in CASES}


def read_config(case):
    """The configuration file of a case as a ConfigParser (keys case sensitive)."""
    parser = configparser.ConfigParser()
    parser.optionxform = str
    parser.read(BASE / CASES[case]["config"])
    return parser


def inlet_state(case):
    """(p0, second value, 'T' or 'Q'): a second value between 0 and 1 is a quality, as in the tool."""
    values = [float(v) for v in read_config(case).get("BOUNDARY CONDITIONS", "INLET_CONDITIONS_VALUES").split(",")]
    p0, second = values
    return p0, second, ("Q" if 0.0 <= second <= 1.0 else "T")


def results_folder(case):
    return BASE / "Results" / read_config(case).get("OUTPUT", "RESULTS_SUBDIRECTORY_NAME")


def existing(pairs):
    """Only the reference files that exist, so that a missing file does not stop a figure."""
    return [(path, label) for path, label in pairs if (BASE / path).is_file()]
