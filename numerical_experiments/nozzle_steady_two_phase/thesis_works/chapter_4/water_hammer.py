"""Water-hammer figure of Chapter 4: start-up of case NA_9b with the linear and the isentropic_choked
initialization.

    python water_hammer.py               # run both cases (about 1 min each with HEOS), then plot
    python water_hammer.py --plot-only   # plot from existing results

The configuration of NA_9b is copied with only INITIALIZATION, WRITE_INTERVAL = 25,
PRINT_INFO_RESIDUALS_BOOL = False and the results folder changed, so that all other settings are
those of the Chapter 5 run of NA_9b (inputs/config_files/nakagawa/NA_9b.ini). Each run is stopped with a STOP file in its
results folder once it has done N_ITERATIONS iterations, so that Results.pik is assembled as at MAX_TIME.

Output: thesis_works/chapter_4/output/water_hammer_NA_9b.pdf (the configurations of both runs in
output/water_hammer_configs/, the results in Results/water_hammer/), and the numbers quoted in Chapter 4 printed to the
console (largest initial mass flow rate against the choked one, the surge peak, the Joukowsky
estimate rho*c*u, and the largest pressure of the isentropic_choked run relative to p0).
"""

import argparse
import configparser
import pickle
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parents[2]  # nozzle_steady_two_phase/, where main.py runs the cases
OUTPUT = Path(__file__).resolve().parent / "output"


def read_config(key: str) -> configparser.ConfigParser:
    """Configuration file of a Nakagawa case (keys case sensitive)."""
    parser = configparser.ConfigParser()
    parser.optionxform = str
    path = BASE / "inputs" / "config_files" / "nakagawa" / f"{key}.ini"
    if not parser.read(path):
        raise FileNotFoundError(path)
    return parser


N_ITERATIONS = 1500
ITERATIONS_SHOWN = [0, 50, 250, 500]
INITIALIZATIONS = ["linear", "isentropic_choked"]
CONFIG_DIR = OUTPUT / "water_hammer_configs"
RESULTS = {init: BASE / "Results" / "water_hammer" / f"NA_9b_{init}" for init in INITIALIZATIONS}
FIGURE = OUTPUT / "water_hammer_NA_9b.pdf"


def write_configs():
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    paths = {}
    for init in INITIALIZATIONS:
        cfg = read_config("NA_9b")
        cfg.set("INITIAL CONDITIONS", "INITIALIZATION", init)
        cfg.set("OUTPUT", "WRITE_INTERVAL", "25")
        cfg.set("OUTPUT", "PRINT_INFO_RESIDUALS_BOOL", "False")
        cfg.set("OUTPUT", "OVERWRITE_RESULTS", "True")
        cfg.set("OUTPUT", "RESULTS_SUBDIRECTORY_NAME", f"water_hammer/NA_9b_{init}")
        paths[init] = CONFIG_DIR / f"NA_9b_{init}.ini"
        with open(paths[init], "w") as file:
            cfg.write(file)
    return paths


def run(paths):
    """Both runs in parallel; each gets a STOP file once its residuals.csv holds N_ITERATIONS rows (the driver
    checks for it every WRITE_INTERVAL iterations; SIGINT cannot be sent to a process on Windows)."""
    procs = {init: subprocess.Popen([sys.executable, "main.py", str(paths[init])], cwd=BASE,
                                    stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
             for init in INITIALIZATIONS}
    stopped = set()
    while any(p.poll() is None for p in procs.values()):
        time.sleep(2)
        for init, proc in procs.items():
            residuals = RESULTS[init] / "residuals.csv"
            if init in stopped or proc.poll() is not None or not residuals.is_file():
                continue
            with open(residuals) as file:
                if sum(1 for _ in file) - 1 >= N_ITERATIONS:
                    (RESULTS[init] / "STOP").touch()
                    stopped.add(init)
    for proc in procs.values():
        proc.wait()


def load(init):
    with open(RESULTS[init] / "Results.pik", "rb") as file:
        return pickle.load(file)


def report(R):
    import CoolProp.CoolProp as CP
    cfg = read_config("NA_9b")
    p0 = float(cfg.get("BOUNDARY CONDITIONS", "INLET_CONDITIONS_VALUES").split(",")[0])
    lin, isc = R["linear"], R["isentropic_choked"]
    area = lin["meshData"]["deviceAreaAtMeshNodes"]
    fs = lin["fluidStateHistory"]
    mdot0 = (fs["Density"][:, 0] * fs["Velocity"][:, 0] * area)[1:-1]
    mChoked = (isc["fluidStateHistory"]["Density"][:, 0] * isc["fluidStateHistory"]["Velocity"][:, 0] * area)[1:-1]
    p = fs["Pressure"][1:-1]
    its = np.asarray(lin["iterIdxHistory"])
    k = int(np.argmax(p[:, its <= 500].max(axis=0)))
    i = int(np.argmax(p[:, k]))
    # Joukowsky rho*c*u with the initial state of the node where the first surge peaks
    rho0, u0, pi0 = fs["Density"][i + 1, 0], fs["Velocity"][i + 1, 0], fs["Pressure"][i + 1, 0]
    c0 = CP.PropsSI("A", "P", pi0, "D", rho0, f"{cfg.get('FLUID', 'FLUID_LIBRARY')}::{cfg.get('FLUID', 'FLUID_NAME')}")
    pIsc = np.asarray(isc["fluidStateHistory"]["Pressure"])[1:-1]
    print(f"largest initial mass flow rate, linear: {mdot0.max():.4g} kg/s = {mdot0.max() / mChoked.mean():.0f} x choked ({mChoked.mean():.4g} kg/s)")
    print(f"largest initial velocity, linear: {np.max(fs['Velocity'][1:-1, 0]):.1f} m/s")
    print(f"first surge (it <= 500): {p[i, k] / 1e6:.1f} MPa = {p[i, k] / p0:.2f} p0 at iteration {its[k]}")
    print(f"Joukowsky rho c u at that node: {rho0 * c0 * u0 / 1e6:.1f} MPa (rho {rho0:.0f}, c {c0:.0f}, u {u0:.1f})")
    print(f"later surges, linear: {p.max() / 1e6:.0f} MPa at iteration {its[int(np.argmax(p.max(axis=0)))]}")
    print(f"isentropic_choked: largest pressure {pIsc.max() / p0:.4f} p0")


def plot(R):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from pyshockflow.post_processing import use_plot_style, TNAVY, TUDELFT_BLUE, LINE_COLORS
    use_plot_style()
    config = read_config("NA_9b")
    p0 = float(config.get("BOUNDARY CONDITIONS", "INLET_CONDITIONS_VALUES").split(",")[0])
    # the contour of a planar nozzle is its half-height; its width is NOZZLE_WIDTH (1 m by default)
    planar = config.get("GEOMETRY", "DEVICE_TOPOLOGY").strip() == "planar"
    contourLabel = r"Half-height $y$ (mm)" if planar else r"Radius $r$ (mm)"
    fig, axs = plt.subplots(3, 1, figsize=(6.2, 6.6), sharex=True)
    sl = slice(1, -1)

    def contour(ax, r):
        g = r["deviceGeometryData"]
        cx, cy = np.asarray(g["deviceX"]) * 1e3, np.asarray(g["deviceY"]) * 1e3
        a2 = ax.twinx()
        a2.fill_between(cx, 0, cy, color="0.85", linewidth=0)
        a2.plot(cx, cy, color="0.3", linewidth=1.0)
        a2.set_ylim(0, cy.max() / 0.35)
        a2.set_ylabel(contourLabel, color="0.4")
        a2.tick_params(axis="y", which="both", colors="0.4")
        ax.tick_params(which="both", right=False)
        ax.set_zorder(a2.get_zorder() + 1)
        ax.patch.set_visible(False)

    ax = axs[0]
    for init, color in zip(INITIALIZATIONS, (TNAVY, TUDELFT_BLUE)):
        r = R[init]
        x, area = r["meshData"]["xMeshNodes"] * 1e3, r["meshData"]["deviceAreaAtMeshNodes"]
        fs = r["fluidStateHistory"]
        ax.semilogy(x[sl], (fs["Density"][:, 0] * fs["Velocity"][:, 0] * area)[sl], color=color, label=init)
    ax.set_ylabel(r"Initial $\dot m = \rho u A$ (kg/s)")
    ax.legend(loc="upper right", title="INITIALIZATION", title_fontproperties={"weight": "bold"}, alignment="left")
    contour(ax, R["linear"])
    ax.text(0.01, 0.92, "(a)", transform=ax.transAxes, fontweight="bold", va="top")
    for ax, init, tag in ((axs[1], "linear", "(b) linear"), (axs[2], "isentropic_choked", "(c) isentropic_choked")):
        r = R[init]
        x, fs = r["meshData"]["xMeshNodes"] * 1e3, r["fluidStateHistory"]
        its, t = list(r["iterIdxHistory"]), r["timeHistory"]
        for n, color in zip(ITERATIONS_SHOWN, LINE_COLORS):
            j = its.index(n)
            ax.plot(x[sl], fs["Pressure"][sl, j] / 1e6, color=color, label=f"it. {n}, $t$ = {t[j] * 1e6:.0f} $\\mu$s")
        ax.axhline(p0 / 1e6, color="0.3", linestyle=":", linewidth=1.0)
        ax.set_ylim(0, 48)
        ax.set_ylabel(r"Pressure $p$ (MPa)")
        ax.legend(loc="upper right")
        contour(ax, r)
        ax.text(0.01, 0.92, tag, transform=ax.transAxes, fontweight="bold", va="top")
    axs[2].set_xlabel(r"Axial position $x$ (mm)")
    FIGURE.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE)
    print("written:", FIGURE)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--plot-only", action="store_true")
    args = parser.parse_args()
    if not args.plot_only:
        run(write_configs())
    R = {init: load(init) for init in INITIALIZATIONS}
    report(R)
    plot(R)


if __name__ == "__main__":
    main()
