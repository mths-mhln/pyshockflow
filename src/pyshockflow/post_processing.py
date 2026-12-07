from __future__ import annotations

import pickle 
import sys
import os
import shutil
import tempfile

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


from scipy.optimize import fsolve
from scipy.interpolate import interp1d
from pathlib import Path, WindowsPath
from rich.table import Table
from rich.console import Console
from dataclasses import dataclass
from typing import Optional, Sequence, Union
PathLike = Union[str, Path]

import pyshockflow
import pyshockflow.post_processing
from thermoplot.thermoplot import thermoplot_cached
from thermoplot.config import Config as ConfigThermoplot
from pyshockflow.driver import Driver, relativeMeshChange
from pyshockflow.config import Config as ConfigPyshockflow
from cycler import cycler
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.transforms import IdentityTransform


# ================================
#  Figure style
# ================================
# Colours of the thesis figures: tudelft-blue (\definecolor{tudelft-blue}{HTML}{00adef})
# and tnavy (tudelft-blue!60!black). Simulations cycle through LINE_COLORS, reference
# data is always drawn in black.
TUDELFT_BLUE = "#00ADEF"
TNAVY = "#00688F"
LINE_COLORS = (TNAVY, TUDELFT_BLUE, "#E03C31", "#EC6842", "#6F1D77", "#009B77")

# Matplotlib settings for all post-processing figures. The serif fonts match the
# Century Schoolbook text of the thesis (TeX Gyre Schola is a free clone of it).
# Font sizes are true to size for a figure of 6.2 inch wide, the text width of the thesis.
PLOT_STYLE = {
    "font.family": "serif",
    "font.serif": ["TeX Gyre Schola", "Century Schoolbook", "C059", "DejaVu Serif"],
    "mathtext.fontset": "custom",
    "mathtext.rm": "serif",
    "mathtext.it": "serif:italic",
    "mathtext.bf": "serif:bold",
    "mathtext.cal": "serif:italic",
    "font.size": 10,
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "axes.linewidth": 0.6,
    "axes.prop_cycle": cycler(color=LINE_COLORS),
    "lines.linewidth": 1.4,
    "lines.markersize": 4,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
    "xtick.minor.visible": True,
    "ytick.minor.visible": True,
    "xtick.major.size": 4,
    "ytick.major.size": 4,
    "xtick.minor.size": 2,
    "ytick.minor.size": 2,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.minor.width": 0.5,
    "ytick.minor.width": 0.5,
    "legend.frameon": True,
    "legend.fancybox": False,
    "legend.edgecolor": "black",
    "legend.framealpha": 1.0,
    "patch.linewidth": 0.6,
    "figure.constrained_layout.use": True,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
    "pdf.fonttype": 42,
}


def use_plot_style(fontSize: float = 10) -> None:
    """Apply PLOT_STYLE to matplotlib. The plotting functions of this module call it
    themselves; call it at the top of a script to give your own figures the same look.

    fontSize sets the text and axis labels (in pt); tick labels and the legend are
    drawn at 0.9 times that size, the same ratio as the default 10/9 pt."""
    plt.rcParams.update(PLOT_STYLE)
    plt.rcParams.update({
        "font.size": fontSize,
        "axes.labelsize": fontSize,
        "xtick.labelsize": 0.9 * fontSize,
        "ytick.labelsize": 0.9 * fontSize,
        "legend.fontsize": 0.9 * fontSize,
        "legend.title_fontsize": 0.9 * fontSize,
    })


def show_figures(block: bool = True) -> None:
    """Tile the windows of all open figures on the screen, then call plt.show().

    Up to four windows go to the right two thirds of the screen, so that the editor on
    the left stays visible; more windows are centred on the whole screen. Of all grids,
    the one that gives the largest windows is used, in the order the figures were made.
    With figures of several simulations (window titles), each simulation gets its own row,
    or its own column if that gives larger windows. Windows are only shrunk to fit, never enlarged. Placing windows needs the TkAgg
    backend; with another backend the figures are shown where the backend puts them."""
    windows = [plt.figure(n).canvas.manager.window for n in plt.get_fignums()]
    if windows and all(hasattr(w, "wm_geometry") for w in windows):
        _tile_windows(windows, side=len(windows) <= 4)
    plt.show(block=block)


def _tile_windows(windows: list, side: bool) -> None:
    for window in windows:
        window.deiconify()
    windows[0].update()

    # Work area: the screen without the taskbar.
    if sys.platform == "win32":
        import ctypes
        import ctypes.wintypes
        rect = ctypes.wintypes.RECT()
        ctypes.windll.user32.SystemParametersInfoW(0x0030, 0, ctypes.byref(rect), 0)  # SPI_GETWORKAREA
        left, top, right, bottom = rect.left, rect.top, rect.right, rect.bottom
    else:
        left, top, right, bottom = 0, 0, windows[0].winfo_screenwidth(), windows[0].winfo_screenheight()
    if side:
        left = right - 2 * (right - left) // 3

    # wm_geometry sets the size of the client area and the position of the frame around it.
    border = windows[0].winfo_rootx() - windows[0].winfo_x()
    title = windows[0].winfo_rooty() - windows[0].winfo_y()
    sizes = [(w.winfo_width() + 2 * border, w.winfo_height() + title + border) for w in windows]
    cellWidth, cellHeight = max(s[0] for s in sizes), max(s[1] for s in sizes)

    # Layouts as the (row, column) of each window. With several simulations (window
    # titles), each gets a row or a column, so that a variable stays in one column or row.
    titles = [w.wm_title() for w in windows]
    groups = list(dict.fromkeys(titles))
    if len(groups) > 1:
        cells = [(groups.index(t), titles[:i].count(t)) for i, t in enumerate(titles)]
        layouts = [cells, [(c, r) for r, c in cells]]
    else:
        layouts = [[divmod(i, c) for i in range(len(windows))] for c in range(1, len(windows) + 1)]

    def scale(layout: list) -> float:
        rows, columns = (1 + max(cell[k] for cell in layout) for k in (0, 1))
        return min(1.0, (right - left) / (columns * cellWidth), (bottom - top) / (rows * cellHeight))

    layout = max(layouts, key=scale)
    s = scale(layout)
    columns = 1 + max(c for _, c in layout)
    cellWidth, cellHeight = int(s * cellWidth), int(s * cellHeight)
    x0 = right - columns * cellWidth if side else left + (right - left - columns * cellWidth) // 2
    for window, (width, height), (row, column) in zip(windows, sizes, layout):
        window.wm_geometry(
            f"{int(s * width) - 2 * border}x{int(s * height) - title - border}"
            f"+{x0 + column * cellWidth}+{top + row * cellHeight}"
        )


# ================================
#  Helpers
# ================================
class HiddenPrints:
    def __enter__(self):
        self._original_stdout = sys.stdout
        sys.stdout = open(os.devnull, 'w')

    def __exit__(self, exc_type, exc_val, exc_tb):
        sys.stdout.close()
        sys.stdout = self._original_stdout


        
def collect_results_by_folder(
    resultsFolders: list[str],
    iterationIndexes: list[int] | None = None,
) -> dict:
    """
    Convert result folder paths into a nested dictionary, where each subdictionary contains the 
    simulation results for the corresponding folder. 
    
    Returns
    -------
    dict
        A dictionary containing the collected simulation results.
    """
    # convert resultsFolders to windowsPath objects
    resultsFolders = [Path(folder) for folder in resultsFolders]

    #instantiate dictionary to store the results histories for each folder. 
    simulationResultsHistories = {}

    if iterationIndexes is not None and len(iterationIndexes) != len(resultsFolders):
        raise ValueError(
            "iterationIndexes must contain one index for each results folder."
        )

    for folderIndex, resultsFolder in enumerate(resultsFolders):
        # check if results files have already been grouped
        if Path(resultsFolder / "Results.pik").is_file():
            with open(str(Path(resultsFolder / "Results.pik")), 'rb') as file:
                simulationResultsHisotry = pickle.load(file)
        elif iterationIndexes is not None:
            iterIdx = iterationIndexes[folderIndex]
            available = sorted(int(f.stem.split("_")[1]) for f in resultsFolder.glob("step_*.pik"))
            if iterIdx == -1:
                iterIdx = available[-1]
            stepPath = resultsFolder / f"step_{iterIdx:06d}.pik"
            if not stepPath.is_file():
                available = sorted(int(f.stem.split("_")[1]) for f in resultsFolder.glob("step_*.pik"))
                raise ValueError(
                    f"\n"
                    f"{resultsFolder}: No results available for iteration index {iterIdx}.\n"
                    f"Available iteration indexes ({len(available)} total):\n"
                    f"{np.array2string(np.asarray(available), threshold=15, edgeitems=7)}\n"
                )
            with tempfile.TemporaryDirectory() as temporaryDirectory:
                temporaryStepPath = Path(temporaryDirectory) / stepPath.name
                shutil.copy2(stepPath, temporaryStepPath)
                for file in [resultsFolder / "model.pik", resultsFolder / "residuals.csv", *resultsFolder.glob("mesh_*.pik")]:
                    shutil.copy2(file, temporaryDirectory)
                simulationResultsHisotry = Driver.assembleResultHistory(
                    Path(temporaryDirectory), verbose=False
                )
        else:
            # if not, apply driver assembleResultHistory() method to the unfinished folder
            # to create a dictionary of similar structure to the grouped results file.
            # this will simplify future operations. 
            simulationResultsHisotry = Driver.assembleResultHistory(resultsFolder, verbose=False)
        resultKey = str(resultsFolder)
        if resultKey in simulationResultsHistories:
            # Keep repeated folders as separate entries for different iterations.
            resultKey = f"{resultKey}::entry-{folderIndex}"
        simulationResultsHistories[resultKey] = simulationResultsHisotry

    return simulationResultsHistories



def extract_results_at_iteration_indexes(simulationResultsHistories: dict, iterationIndexes: list[int]) -> dict:
    """
    Extract the simulation results at specified iteration indexes from the collected results histories.

    Parameters
    ----------
    simulationResultsHistories : dict
        A dictionary containing the collected simulation results for each folder.
    iterationIndexes : list of int
        A list of iteration indexes to extract from each results history.

    Returns
    -------
    dict
        A dictionary containing the extracted simulation results at the specified iteration indexes.
    """
    # extact the iterIdx of interest from each of the results histories. and convert the 
    # collectdResultsHistories dict from a nested dict with subdicts according to the dicts
    # resulting form the assembleResultHistory() method to those resulting from the 
    # saveSingleIterResult() method. Instantiate a new dict with clearer name for this
    simulationResultsAtIterIdxs = {}
    
    for iterIdx, (resultsFolder, iterResultsHistory) in zip(iterationIndexes, simulationResultsHistories.items()):
        resultsFolderPath = Path(resultsFolder.split("::entry-", 1)[0])
        # Check if information is available for the specified iteration index
        if Path(resultsFolderPath / "Results.pik").is_file():
            iterIdxHistory = iterResultsHistory["iterIdxHistory"]
            if iterIdx == -1:
                iterIdx = iterIdxHistory[-1]
        else:
            available = sorted(int(f.stem.split("_")[1]) for f in resultsFolderPath.glob("step_*.pik"))
            if iterIdx == -1:
                iterIdx = available[-1]
        if iterIdx not in iterResultsHistory["iterIdxHistory"]:
            raise ValueError(f"{resultsFolderPath}: No results available for iteration index {iterIdx}. Available iteration indexes are: {np.array2string(np.asarray(iterResultsHistory['iterIdxHistory']), threshold=15, edgeitems=7)}")

        # check if iterationIdxs are specified for all result folders. If not, raise an error.
        if len(iterationIndexes) != len(simulationResultsHistories):
            raise ValueError(f"Number of specified iteration indexes ({len(iterationIndexes)}) does not match the number of result folders ({len(simulationResultsHistories)}). Please specify an iteration index for each result folder.")
        
        # Extract the fluid state of interest for the specified iteration index
        # together with time and iteration index.
        j = np.where(iterResultsHistory["iterIdxHistory"] == iterIdx)[0][0]
        fluidStateAtIterIdx = {key: iterResultsHistory["fluidStateHistory"][key][:, j] for key in iterResultsHistory["fluidStateHistory"].keys()}
        timeAtIterIdx = iterResultsHistory["timeHistory"][j]
        iterIdxAtIterIdx = iterResultsHistory["iterIdxHistory"][j]

        # Fill new dictionary with the extracted information, to be used for plotting.
        simulationResultsAtIterIdxs[resultsFolder] = {
            "config": iterResultsHistory["config"],
            "deviceGeometryData": iterResultsHistory["deviceGeometryData"],
            "meshData": iterResultsHistory["meshData"],
            "iterIdx": iterIdxAtIterIdx,
            "time": timeAtIterIdx,
            "fluidState": fluidStateAtIterIdx
        }

    return simulationResultsAtIterIdxs





# ========================================================
#  Simple Plot showing the nozzle geometry and meshnodes
# ========================================================
def expansion_device_geometry_plot(config: ConfigPyshockflow = None, resultsFolder: dict = None, showGhostNodes: bool = False) -> None:
        """
        Plot the expansion device geometry and numerical grid.

        Arguments
        ---------
        config : Config
            Configuration object containing the simulation settings.

        Returns
        -------
        fig : matplotlib.figure.Figure
            The figure object containing the plot of the expansion device geometry and numerical grid.
        """
        if config is not None:
            # instantiate driver object from config file (already most of the necessary functionality)
            # The driver object has internal procedures that extract the device geometry data
            # and mesh upon initialization, and are accessible as attributes 
            # driver.deviceGeometryData and driver.meshData respectively. 
            with pyshockflow.post_processing.HiddenPrints():
                driver = Driver(config = config)
            deviceX = driver.deviceGeometryData["deviceX"]
            deviceY = driver.deviceGeometryData["deviceY"]
            meshX = driver.meshData["xMeshNodes"]

        elif resultsFolder is not None:
            simulationResultsHistory = collect_results_by_folder([resultsFolder])
            deviceX = simulationResultsHistory[resultsFolder]["deviceGeometryData"]["deviceX"]
            deviceY = simulationResultsHistory[resultsFolder]["deviceGeometryData"]["deviceY"]
            meshX = simulationResultsHistory[resultsFolder]["meshData"]["xMeshNodes"]

        if not showGhostNodes:
            meshX = meshX[1:-1]

        # Scale plot axes according to the nozzle geometry
        x_scale = np.max(deviceX)
        lengthScale = 2*np.max(deviceY)
        lengthRatio = lengthScale / x_scale

        # plot nozzle
        fig = plt.figure(figsize=(12, 12*lengthRatio))
        ax = fig.add_subplot(1, 1, 1)
        ax.plot(deviceX, deviceY, label='Interpolated Nozzle Area', color='blue')
        ax.plot(deviceX, -deviceY, label='Interpolated Nozzle Area', color='blue')
        ax.scatter(meshX, np.zeros_like(meshX), color='red', label='Virtual Mesh Nodes', s=0.5)
        ax.set_xlabel('x [m]', fontsize=12)
        ax.set_ylabel('Area [m^2]', fontsize=12)
        ax.set_title('Nozzle Geometry', fontsize=12)
        ax.tick_params(axis='both', which='major', labelsize=10)
        fig.show()
        fig.tight_layout()

        return fig








# ========================================
#  Fluid state variable profile plots
# ========================================

# ----------------------------
#  Helpers 
# ----------------------------
@dataclass
class VandVSpec:
    """A set of verification or validation data files, keyed by fluid state
    variable name. Variables with no data simply have no key.

    Attributes
    ----------
    paths:
        Mapping from fluid state variable name (must match an entry in
        `fluidStateVarNames`) to a single path, or a sequence of paths, for
        that variable's data file(s).
    legend_labels:
        Optional mapping from fluid state variable name to a matching label,
        or sequence of labels, one per path given for that variable in
        `paths`. If omitted entirely, or omitted for a given variable, each
        path's file stem is used as its legend label instead.

    Examples
    --------
    >>> VandVSpec(paths={"Pressure": "data/p_ref.csv"})
    >>> VandVSpec(
    ...     paths={"Pressure": ("data/p_ref.csv", "data/p_ref2.csv")},
    ...     legend_labels={"Pressure": ("Analytical", "Experimental")},
    ... )
    """

    paths: dict[str, Union[PathLike, Sequence[PathLike]]]
    legend_labels: Optional[dict[str, Union[str, Sequence[str]]]] = None

    def __post_init__(self) -> None:
        # Normalize every entry in `paths` to a tuple of paths.
        normalized_paths: dict[str, tuple] = {}
        for var_name, entry in self.paths.items():
            if isinstance(entry, (str, Path)):
                normalized_paths[var_name] = (entry,)
            else:
                normalized_paths[var_name] = tuple(entry)
        self.paths = normalized_paths

        # Normalize / default legend labels for every variable in `paths`.
        raw_labels = self.legend_labels or {}
        normalized_labels: dict[str, tuple] = {}
        for var_name, var_paths in self.paths.items():
            labels = raw_labels.get(var_name)
            if labels is None:
                labels = tuple(Path(p).stem for p in var_paths)
            elif isinstance(labels, str):
                labels = (labels,)
            else:
                labels = tuple(labels)

            if len(labels) != len(var_paths):
                raise ValueError(
                    f"VandVSpec: variable '{var_name}' has {len(var_paths)} "
                    f"data path(s) but {len(labels)} legend label(s); these "
                    f"must match one-to-one."
                )
            normalized_labels[var_name] = labels
        self.legend_labels = normalized_labels

    def for_variable(self, var_name: str) -> tuple[tuple, tuple]:
        """Return `(paths, legend_labels)` for `var_name`, or `((), ())` if
        this spec has no data for that variable."""
        return self.paths.get(var_name, ()), self.legend_labels.get(var_name, ())


def _process_v_and_v_data(v_and_v_data_paths: list[str]) -> list[dict, dict]:
    """
    Convert CSV files containing verification and validation data into dictionaries for V&V analysis.

    Parameters
    ----------
    v_and_v_data_files : list of str
        List of file paths to the CSV files containing verification and validation data.

    Returns
    -------
    list of dict
        A list containing two dictionaries: one for verification data and one for validation data.
        Each dictionary has keys corresponding to the legend keys extracted from the filenames, and values
        containing the mesh data and fluid state data extracted from the CSV files.
    """
    v_and_v_data = []
    for v_and_v_data_path in v_and_v_data_paths:
        df = pd.read_csv(v_and_v_data_path)
        v_and_v_data.append({
            df.columns[0]: df.iloc[:, 0].values,
            df.columns[1]: df.iloc[:, 1].values
        })

    return v_and_v_data


def _load_v_and_v_data(spec: Optional[VandVSpec], var_name: str):
    """Fetch parsed records and legend labels for one variable from an
    optional `VandVSpec`. Returns `([], ())` if there's nothing to plot.
    """
    if spec is None:
        return [], ()

    paths, labels = spec.for_variable(var_name)
    if not paths:
        return [], ()

    return _process_v_and_v_data(paths), labels


#: Axis label of each supported fluid state variable, and the factor that converts
#: the stored SI value to the plotted unit.
_AXIS_LABELS = {
    "Density": (r"Density $\rho$ (kg/m$^3$)", 1.0),
    "Pressure": (r"Static pressure $p$ (bar)", 1e-5),
    "Velocity": (r"Velocity $u$ (m/s)", 1.0),
    "internalEnergy": (r"Internal energy $e$ (kJ/kg)", 1e-3),
    "Mach": (r"Mach number $M$ (-)", 1.0),
    "Entropy": (r"Entropy $s$ (kJ/(kg$\,$K))", 1e-3),
    "Temperature": (r"Temperature $T$ (K)", 1.0),
    "Quality": (r"Vapour quality $x$ (-)", 1.0),
    "LiquidMassFraction": (r"Liquid mass fraction $y_\mathrm{L}$ (-)", 1.0),
}

#: Fluid state variables that can be read straight off the stored fluid
#: state, vs. ones that require deriving via the fluid model.
_DIRECT_FLUID_STATE_VARS = {"Density", "Pressure", "Velocity", "internalEnergy"}

#: Variable names that are stored under a different key in the fluid state.
_STORED_KEYS = {"internalEnergy": "staticInternalEnergy"}


def _compute_fluid_state_var_profile(
    fluidStateVarName: str,
    resultsAtIterIdx: dict,
    showGhostNodes: bool = False,
) -> np.ndarray:
    """Extract or derive the requested fluid state variable's spatial
    profile (interior mesh nodes only) for a single simulation snapshot."""
    fluidState = resultsAtIterIdx["fluidState"]

    node_slice = slice(None) if showGhostNodes else slice(1, -1)

    if fluidStateVarName in _DIRECT_FLUID_STATE_VARS:
        return fluidState[_STORED_KEYS.get(fluidStateVarName, fluidStateVarName)][node_slice]

    # Derived quantities require instantiating the driver/fluid model used
    # for that simulation.
    with pyshockflow.post_processing.HiddenPrints():
        driver = Driver(config=resultsAtIterIdx["config"])

    velocity = fluidState["Velocity"][node_slice]
    pressure = fluidState["Pressure"][node_slice]
    density = fluidState["Density"][node_slice]

    if fluidStateVarName == "Mach":
        return driver.fluidModel.computeMach_u_p_rho(velocity, pressure, density)
    if fluidStateVarName == "Entropy":
        return driver.fluidModel.computeEntropy_p_rho(pressure, density)
    if fluidStateVarName == "Temperature":
        return driver.fluidModel.computeTemperature_p_rho(pressure, density)
    if fluidStateVarName == "Quality":
        return driver.fluidModel.computeQuality_p_rho(pressure, density)
    if fluidStateVarName == "LiquidMassFraction":
        return 1 - driver.fluidModel.computeQuality_p_rho(pressure, density)

    raise ValueError(
        f"Unsupported fluidStateVarName '{fluidStateVarName}'. Supported "
        f"variables are: {sorted(_AXIS_LABELS)}."
    )


class _LegendHeaderRule(Line2D):
    """Horizontal rule that separates the title of a legend from its entries. Its
    position is computed when the figure is drawn, so that it follows the legend."""

    def __init__(self, legend):
        frame = legend.get_frame()
        super().__init__(
            [], [], color=frame.get_edgecolor(), linewidth=frame.get_linewidth(),
            transform=IdentityTransform(), zorder=10,
        )
        self.set_clip_on(False)
        self.set_in_layout(False)
        self._legend = legend

    def draw(self, renderer):
        frameBox = self._legend.get_frame().get_window_extent(renderer)
        titleBox = self._legend.get_title().get_window_extent(renderer)
        # Halfway the gap between the title and the first entry.
        gap = self._legend.labelspacing * self._legend._fontsize * renderer.points_to_pixels(1.0)
        y = titleBox.y0 - 0.5 * gap
        self.set_data([frameBox.x0, frameBox.x1], [y, y])
        super().draw(renderer)


#: Colours of the nodes by phase: liquid, two-phase mixture, vapour (or supercritical).
PHASE_COLORS = np.array(["tab:blue", "orchid", "tab:red"])


def _phase_colors(quality) -> np.ndarray:
    """Colour of every node by its phase, from the vapour quality: liquid (quality 0),
    two-phase mixture, vapour or supercritical (quality 1)."""
    quality = np.asarray(quality)
    return PHASE_COLORS[(quality > 0).astype(int) + (quality >= 1)]


def _add_phase_legend_entries(ax) -> None:
    """Add a legend entry for the colour of every phase."""
    for color, label in zip(PHASE_COLORS, ("liquid", "two-phase mixture", "vapour")):
        ax.plot([], [], ls="none", marker="o", color=color, label=label)


def _sorted_v_and_v_record(record: dict) -> tuple[np.ndarray, np.ndarray]:
    """Return the (x, value) arrays of a V&V record, sorted along x, so that
    digitized data can be drawn as a line."""
    x = np.asarray(record["deviceX"], dtype=float)
    values = np.asarray(record[list(record.keys())[1]], dtype=float)
    order = np.argsort(x, kind="stable")
    return x[order], values[order]


def _case_path(resultsFolder: str, resultsAtIterIdx: dict) -> Path:
    """Relative path that identifies the case a result belongs to, taken from the
    config file it was run with: "inputs/config_files/lettieri/L1_friction.ini"
    gives "lettieri/L1_friction". Results whose config does not record its file
    path fall back to the results folder relative to "Results"."""
    configFile = getattr(resultsAtIterIdx["config"], "config_file", None)
    if configFile:
        parts = Path(configFile).with_suffix("").parts
        if "config_files" in parts:
            lastIndex = len(parts) - 1 - parts[::-1].index("config_files")
            if lastIndex < len(parts) - 1:
                return Path(*parts[lastIndex + 1:])
        return Path(parts[-1])

    parts = Path(resultsFolder.split("::entry-", 1)[0]).parts
    if "Results" in parts and parts[-1] != "Results":
        return Path(*parts[parts.index("Results") + 1:])
    return Path(parts[-1])


def _figure_output_folder(figuresFolder: Path, casePaths: list[Path]) -> Path:
    """Folder of a figure. A figure of a single case goes to <figuresFolder>/<case path>/,
    e.g. Figures/lettieri/L1_friction/. A figure that compares several cases goes to a
    "compare__<case>__<case>" folder inside the deepest folder the cases share,
    e.g. Figures/lettieri/compare__L1_friction__L5_friction/."""
    casePaths = list(dict.fromkeys(casePaths))
    if len(casePaths) == 1:
        return figuresFolder / casePaths[0]
    commonParts = []
    for partsAtLevel in zip(*(casePath.parent.parts for casePath in casePaths)):
        if len(set(partsAtLevel)) > 1:
            break
        commonParts.append(partsAtLevel[0])
    return figuresFolder.joinpath(*commonParts, "compare__" + "__".join(casePath.name for casePath in casePaths))


def _figure_output_path(
    figuresFolder: Path, selectedItems: list, fluidStateVarName: str
) -> Path:
    """Output path (without extension) of a profile figure, in the folder given by
    _figure_output_folder(). The file name holds the variable and the plotted
    iteration(s), e.g. Pressure__iter_0_2500."""
    outputFolder = _figure_output_folder(
        figuresFolder,
        [_case_path(resultsFolder, resultsAtIterIdx) for resultsFolder, resultsAtIterIdx in selectedItems],
    )
    iterIdxs = list(dict.fromkeys(int(resultsAtIterIdx["iterIdx"]) for _, resultsAtIterIdx in selectedItems))
    fileName = f"{fluidStateVarName}__iter_{'_'.join(str(i) for i in iterIdxs)}"
    return outputFolder / fileName


def _save_figure(fig: plt.Figure, outputPath: Path, figureFormats: tuple[str, ...]) -> None:
    """Save fig as outputPath.<format> for every format in figureFormats."""
    outputPath.parent.mkdir(parents=True, exist_ok=True)
    for figureFormat in figureFormats:
        savePath = outputPath.with_name(f"{outputPath.name}.{figureFormat.lstrip('.')}")
        fig.savefig(savePath)
        print(f"Saved figure: {savePath}")


# -----------------------------
#  Main logic
# -----------------------------
def generate_fluid_state_var_profile_figs(
    resultsFolders: list[str],
    fluidStateVarNames: list[str],
    iterationIndexes: Optional[list[int]] = None,
    simulationLegendLabels: Optional[list[str]] = None,
    verificationData: Optional[VandVSpec] = None,
    validationData: Optional[VandVSpec] = None,
    showNozzleGeometry: bool = False,
    showGhostNodes: bool = False,
    separatePlots: bool = False,
    saveFigures: bool = True,
    figuresFolder: str | Path = "Figures",
    figureFormats: tuple[str, ...] = ("pdf",),
    simulationColors: Optional[list[str]] = None,
    simulationLineStyles: Optional[list[str]] = None,
    showIterationInLegend: bool = False,
    legendTitle: Optional[str] = None,
    legendLocation: str = "best",
    transparentLegend: bool | float = False,
    xUnit: str = "auto",
    figureSize: tuple[float, float] = (6.2, 3.1),
    fontSize: float = 10,
    meshSequencing: bool = False,
    showPhases: bool = False,
) -> list[plt.Figure]:
    """Plot spatial profiles of one or more fluid state variables across one
    or more simulation results, optionally overlaid with verification and/or
    validation data.

    For each variable in `fluidStateVarNames`, a single figure is produced
    containing one line per results folder (all such simulations must share
    the same nozzle geometry, since they are plotted on the same axes for
    comparison). Verification data is drawn as black dashed lines,
    validation data as black markers. Calling this function applies
    PLOT_STYLE to matplotlib (see use_plot_style()).

    Parameters
    ----------
    resultsFolders:
        List of paths to simulation results folders.
    fluidStateVarNames:
        Fluid state variables to plot. One figure is generated per entry.
        Supported values: "Density", "Pressure", "Velocity",
        "internalEnergy", "Mach", "Entropy", "Temperature", "Quality",
        "LiquidMassFraction".
    iterationIndexes:
        Iteration index to plot for each results folder (same order/length
        as `resultsFolders`). -1 selects the last stored iteration. Required unless meshSequencing=True.
    simulationLegendLabels:
        Legend label for each results folder (same order/length). Defaults
        to the folder paths if not given.
    verificationData, validationData:
        Optional `VandVSpec` instances describing reference data to overlay,
        keyed by the fluid state variable name they apply to. A variable
        in `fluidStateVarNames` with no matching entry in the spec is simply
        plotted without an overlay. Data files are in SI units.
    showNozzleGeometry:
        If True, draws the nozzle contour as a shaded silhouette at the bottom
        of the figure, with its own axis on the right.
    showGhostNodes:
        If True, ghost nodes are included in the profiles.
    separatePlots:
        If True, each simulation is plotted on its own figure instead of
        all sharing one set of axes.
    saveFigures:
        If True, saves each figure under `figuresFolder`, in a folder named after
        the config file of the plotted results (relative to "config_files")::

            Figures/lettieri/L1_friction/Pressure__iter_0_2500.pdf

        A figure comparing several cases is saved in the deepest folder they share::

            Figures/lettieri/compare__L1_friction__L5_friction/Pressure__iter_2500.pdf
            
        The file name holds the variable and the plotted iteration index(es).
        Figures in the same folder with other iteration index(es) are removed.
    figuresFolder:
        Root folder of the saved figures, relative to the working directory
        (like "Results").
    figureFormats:
        File formats to save each figure in, e.g. ("pdf", "png").
    simulationColors, simulationLineStyles:
        Optional colour and line style of each simulation (same order/length
        as `resultsFolders`), e.g. ["0.5", TNAVY] and ["--", "-"] to show an
        initial field next to the converged solution. Defaults to LINE_COLORS
        and solid lines.
    showIterationInLegend:
        If True, the iteration index is appended to each simulation label.
    legendTitle:
        Optional header of the legend box, drawn in bold, e.g. "Case L1".
    legendLocation:
        Matplotlib location string of the legend.
    transparentLegend:
        If True, the legend box gets a see-through background, so that curves
        behind it stay visible; its border stays black. Pass a number between
        0 and 1 instead to set the opacity of the background yourself
        (True equals 0, i.e. fully transparent).
    xUnit:
        Unit of the axial position: "m", "mm", or "auto" (mm for devices
        shorter than 1 m).
    figureSize:
        Figure size in inches. The default width equals the thesis text width,
        so that the fonts appear at their true size.
    fontSize:
        Size in pt of the axis labels; tick labels and the legend are drawn at
        0.9 times this size. The size is true in the document only when the figure
        is included at its own width: a figure scaled to half the text width shows
        its text at half size, so either set figureSize to the width it is shown
        at, e.g. (3.05, 2.4) for side-by-side subfigures, or raise fontSize.
    meshSequencing:
        If True, plots for each results folder the converged state on every
        mesh of the mesh sequencing, each on its own nodes and labelled with its
        number of nodes and coloured from light (coarsest) to dark (finest), to
        show how the solution converged with the number of nodes.
        iterationIndexes, simulationColors and simulationLineStyles are then
        ignored. Needs results saved with sequencingSnapshots.
    showPhases:
        If True, the nodes are coloured by their phase, from the vapour quality:
        liquid blue, two-phase mixture orchid, vapour (or supercritical) red.

    Returns
    -------
    list[matplotlib.figure.Figure]
        One figure per entry in `fluidStateVarNames` (or per simulation per
        variable if `separatePlots` is True), in the same order.

    Raises
    ------
    ValueError
        If input lengths are inconsistent, if the simulations don't share a
        common nozzle geometry, or if provided verification/validation data
        does not actually contain the variable it's associated with.
    """
    if iterationIndexes is None and not meshSequencing:
        raise ValueError("iterationIndexes must be specified when meshSequencing=False.")
    # Load only the requested step files when the simulation is unfinished
    # (all of them for mesh sequencing, which needs the last step of every mesh).
    simulationResultsHistories = collect_results_by_folder(
        resultsFolders, iterationIndexes=None if meshSequencing else iterationIndexes
    )

    if simulationLegendLabels is None:
        simulationLegendLabels = list(simulationResultsHistories.keys())

    if len(simulationLegendLabels) < len(simulationResultsHistories):
        raise ValueError("simulationLegendLabels must be specified for all result folders. These must match one-to-one in order.")
    elif len(simulationLegendLabels) > len(simulationResultsHistories):
        raise ValueError("Too many simulationLegendLabels specified for the number of result folders. These must match one-to-one in order.")

    for name, values in (("simulationColors", simulationColors), ("simulationLineStyles", simulationLineStyles)):
        if values is not None and len(values) != len(simulationResultsHistories):
            raise ValueError(f"{name} must contain one entry for each results folder.")

    unsupported = set(fluidStateVarNames) - set(_AXIS_LABELS)
    if unsupported:
        raise ValueError(
            f"Unsupported fluidStateVarNames: {sorted(unsupported)}. "
            f"Supported variables are: {sorted(_AXIS_LABELS)}."
        )

    if meshSequencing:
        # One curve per mesh: the last stored state on that mesh, coarsest mesh first.
        # Coloured from light (coarsest mesh) to dark (finest mesh) per results folder.
        simulationResultsAtIterIdxs, sequencingLabels, sequencingColors = {}, [], []
        sequencingColorMap = LinearSegmentedColormap.from_list("sequencing", ["#B3E6FA", TUDELFT_BLUE, TNAVY])
        for (resultsFolder, history), label in zip(simulationResultsHistories.items(), simulationLegendLabels):
            if "sequencingSnapshots" not in history:
                raise ValueError(f"{resultsFolder}: results hold no per-mesh states (sequencingSnapshots), so meshSequencing=True is not possible.")
            sequencingColors += list(sequencingColorMap(np.linspace(1, 0, len(history["sequencingSnapshots"]))[::-1]))
            for snapshot in history["sequencingSnapshots"]:
                numNodes = snapshot["meshData"]["numMeshNodes"] - 2
                simulationResultsAtIterIdxs[f"{resultsFolder}::entry-mesh{numNodes}"] = {
                    "config": history["config"], "deviceGeometryData": history["deviceGeometryData"], **snapshot
                }
                sequencingLabels.append(f"{label}, {numNodes} nodes")
        simulationLegendLabels = sequencingLabels
        simulationColors, simulationLineStyles = sequencingColors, None
    else:
        simulationResultsAtIterIdxs = extract_results_at_iteration_indexes(
            simulationResultsHistories, iterationIndexes
        )

    # All simulations being compared on one figure must share a nozzle geometry.
    nozzleGeometries = [
        resultsAtIterIdx["deviceGeometryData"]["deviceY"]
        for resultsAtIterIdx in simulationResultsAtIterIdxs.values()
    ]
    if not separatePlots and not all(
        np.array_equal(nozzleGeometries[0], geom) for geom in nozzleGeometries
    ):
        raise ValueError(
            "Multiple results folders were specified with differing nozzle "
            "geometries. generate_fluid_state_var_profile_figs() plots all "
            "simulations on shared axes, which requires identical nozzle "
            "geometries. Call it separately per geometry instead."
        )

    # Unit of the axial position (and of the nozzle contour).
    if xUnit == "auto":
        deviceLength = next(iter(simulationResultsAtIterIdxs.values()))["deviceGeometryData"]["deviceLength"]
        xUnit = "mm" if deviceLength < 1.0 else "m"
    if xUnit not in ("m", "mm"):
        raise ValueError(f"xUnit must be 'm', 'mm' or 'auto', got '{xUnit}'.")
    xScale = 1e3 if xUnit == "mm" else 1.0

    node_slice = slice(None) if showGhostNodes else slice(1, -1)
    fluidStateVarProfileFigs = []

    use_plot_style(fontSize)
    for fluidStateVarName in fluidStateVarNames:
        axisLabel, valueScale = _AXIS_LABELS[fluidStateVarName]
        simulation_items = list(simulationResultsAtIterIdxs.items())
        plot_items = (
            [simulation_items]
            if not separatePlots
            else [[simulation_item] for simulation_item in simulation_items]
        )

        for plot_index, selected_items in enumerate(plot_items):
            fig, ax = plt.subplots(figsize=figureSize)

            verificationRecords, verificationLabels = _load_v_and_v_data(
                verificationData, fluidStateVarName
            )
            validationRecords, validationLabels = _load_v_and_v_data(
                validationData, fluidStateVarName
            )

            # Each V&V record's second key should describe the variable of interest.
            if not all(fluidStateVarName in list(record.keys())[1] for record in verificationRecords):
                raise ValueError(
                    f"Verification data provided for '{fluidStateVarName}', but not all "
                    f"verification data files contain this variable. Found variables: "
                    f"{[list(record.keys())[1] for record in verificationRecords]}."
                )
            if not all(fluidStateVarName in list(record.keys())[1] for record in validationRecords):
                raise ValueError(
                    f"Validation data provided for '{fluidStateVarName}', but not all "
                    f"validation data files contain this variable. Found variables: "
                    f"{[list(record.keys())[1] for record in validationRecords]}."
                )

            last_resultsFolder = None
            last_resultsAtIterIdx = None
            plot_labels = (
                simulationLegendLabels
                if not separatePlots
                else [simulationLegendLabels[plot_index]]
            )

            # Simulation results.
            for item_index, (simLabel, (resultsFolder, resultsAtIterIdx)) in enumerate(
                zip(plot_labels, selected_items)
            ):
                simIndex = plot_index if separatePlots else item_index
                profile = _compute_fluid_state_var_profile(
                    fluidStateVarName, resultsAtIterIdx, showGhostNodes=showGhostNodes
                )
                label = simLabel
                if showIterationInLegend:
                    label = f"{simLabel} (iteration {resultsAtIterIdx['iterIdx']})"

                xNodes = resultsAtIterIdx["meshData"]["xMeshNodes"][node_slice] * xScale
                ax.plot(
                    xNodes,
                    profile * valueScale,
                    color=simulationColors[simIndex] if simulationColors else LINE_COLORS[simIndex % len(LINE_COLORS)],
                    linestyle=simulationLineStyles[simIndex] if simulationLineStyles else "-",
                    label=label,
                    zorder=3,
                )
                if showPhases:
                    quality = _compute_fluid_state_var_profile("Quality", resultsAtIterIdx, showGhostNodes=showGhostNodes)
                    ax.scatter(xNodes, profile * valueScale, s=6, zorder=3, color=_phase_colors(quality))

                last_resultsFolder = resultsFolder
                last_resultsAtIterIdx = resultsAtIterIdx

            # Reference data: verification as black dashed lines, validation as black markers.
            verification_items = list(zip(verificationRecords, verificationLabels))
            validation_items = list(zip(validationRecords, validationLabels))
            if separatePlots:
                verification_items = verification_items[plot_index:plot_index + 1]
                validation_items = validation_items[plot_index:plot_index + 1]

            for i, (record, label) in enumerate(verification_items):
                xRef, valueRef = _sorted_v_and_v_record(record)
                ax.plot(
                    xRef * xScale, valueRef * valueScale,
                    color="black", linewidth=1.1, linestyle=("--", "-.", ":")[i % 3],
                    label=label, zorder=4,
                )
            for i, (record, label) in enumerate(validation_items):
                xRef, valueRef = _sorted_v_and_v_record(record)
                ax.plot(
                    xRef * xScale, valueRef * valueScale,
                    color="black", linestyle="none", marker=("s", "o", "^", "D")[i % 4],
                    markersize=4, label=label, zorder=5,
                )
            if showPhases:
                _add_phase_legend_entries(ax)

            ax.set_xlabel(rf"Axial position $x$ ({xUnit})")
            ax.set_ylabel(axisLabel)

            # Nozzle contour as a shaded silhouette in the lower part of the figure,
            # on its own axis to the right.
            if showNozzleGeometry:
                geometry = last_resultsAtIterIdx["deviceGeometryData"]
                contourX = np.asarray(geometry["deviceX"]) * xScale
                contourY = np.asarray(geometry["deviceY"]) * xScale
                axGeometry = ax.twinx()
                # The geometry is context, so it is drawn in grey, apart from the
                # coloured profiles. Its axis is grey too, to show which curve it belongs to.
                axGeometry.fill_between(contourX, 0, contourY, color="0.85", linewidth=0)
                axGeometry.plot(contourX, contourY, color="0.3", linewidth=1.5)
                axGeometry.set_ylim(0, contourY.max() / 0.35)
                topology = last_resultsAtIterIdx["config"].deviceTopology()
                contourName = r"Half-height $y$" if topology == "planar" else r"Radius $r$"
                axGeometry.set_ylabel(f"{contourName} ({xUnit})", color="0.4")
                axGeometry.tick_params(axis="y", which="both", colors="0.4")
                # Draw the profiles on top of the silhouette, and keep the right ticks
                # for the contour axis only.
                ax.tick_params(which="both", right=False)
                ax.set_zorder(axGeometry.get_zorder() + 1)
                ax.patch.set_visible(False)

            legend = ax.legend(
                loc=legendLocation, title=legendTitle,
                title_fontproperties={"weight": "bold"}, alignment="left",
            )
            if transparentLegend is not False:
                # Make only the background see-through: the alpha of the whole frame
                # would fade its border as well.
                backgroundAlpha = 0.0 if transparentLegend is True else float(transparentLegend)
                frame = legend.get_frame()
                frame.set_alpha(None)
                frame.set_facecolor((1.0, 1.0, 1.0, backgroundAlpha))
            if legendTitle:
                # Added to the figure rather than the axes, so that the automatic legend
                # placement does not try to avoid it.
                fig.add_artist(_LegendHeaderRule(legend))

            # Let the axis span exactly the computational domain.
            domainX = last_resultsAtIterIdx["meshData"]["xMeshNodes"][node_slice] * xScale
            ax.set_xlim(domainX.min(), domainX.max())

            if saveFigures:
                outputPath = _figure_output_path(Path(figuresFolder), selected_items, fluidStateVarName)
                # Remove figures in this folder that belong to other iteration indexes.
                iterationTag = outputPath.name.split("__iter_", 1)[1]
                for oldFigure in outputPath.parent.glob("*__iter_*.*"):
                    if oldFigure.stem.split("__iter_", 1)[1] != iterationTag:
                        oldFigure.unlink()
                        print(f"Removed figure: {oldFigure}")
                _save_figure(fig, outputPath, figureFormats)

            # Window titles only exist on interactive backends.
            try:
                manager = fig.canvas.manager
                manager.set_window_title(f"{last_resultsFolder}: Simulation Results")
            except AttributeError:
                pass

            fluidStateVarProfileFigs.append(fig)

    return fluidStateVarProfileFigs



# ====================
#  Animation
# ====================
"""Smooth MP4 animation of PyShockFlow profiles (pre-rendered, hardware-decoded).

pip install imageio-ffmpeg   # bundles an ffmpeg binary, no system install needed
"""
import contextlib
import io
from pathlib import Path

import imageio_ffmpeg
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg

from pyshockflow.driver import Driver
from pyshockflow.post_processing import collect_results_by_folder

# NOTE: deliberately NO matplotlib.use("Agg") here.
# Setting the backend at import time breaks interactive plotting
# (fig.show / plt.show) for the rest of the module.

_STATE_FIELDS = (
    ("Density", "Density", "kg/m^3"),
    ("Pressure", "Pressure", "Pa"),
    ("Velocity", "Velocity", "m/s"),
    ("Internal energy", "staticInternalEnergy", "J/kg"),
    ("Temperature", "Temperature", "K"),
    ("Entropy", "Entropy", "J/(kg K)"),
    ("Mach", "Mach", "-"),
)

_PROFILE_LABELS = {
    "Density": ("Density", "kg/m^3"),
    "Pressure": ("Pressure", "Pa"),
    "Velocity": ("Velocity", "m/s"),
    "staticInternalEnergy": ("Internal energy", "J/kg"),
    "Temperature": ("Temperature", "K"),
    "Entropy": ("Entropy", "J/(kg K)"),
    "Mach": ("Mach", "-"),
    "Quality": ("Vapour quality", "-"),
    "LiquidMassFraction": ("Liquid mass fraction", "-"),
}

_CONVERGENCE_VARIABLES = ("Density", "Velocity", "Pressure", "staticInternalEnergy")


def _profile_key(variable: str) -> str:
    return "staticInternalEnergy" if variable == "internalEnergy" else variable


def _node_slice(show_ghost_nodes: bool) -> slice:
    return slice(None) if show_ghost_nodes else slice(1, -1)


def _unconverged_masks(
    history: dict,
    config,
    show_ghost_nodes: bool,
) -> np.ndarray:
    """Convergence test for every stored frame at once.

    Returns a boolean array of shape (nodes, frames).  Entry [i, k] is True
    when node i failed the configured convergence test in any of the last
    ``convergencePatience()`` transitions between stored snapshots ending at
    frame k.  Frames with fewer than ``patience`` preceding transitions are
    treated as unconverged, because the requested patience cannot be
    established.
    """
    patience = config.convergencePatience()
    tolerance = config.convergenceTolerance()
    fluid_history = history["fluidStateHistory"]
    n_nodes, n_frames = np.asarray(fluid_history["Density"]).shape

    changed = np.zeros((n_nodes, max(n_frames - 1, 0)), dtype=bool)
    for name in _CONVERGENCE_VARIABLES:
        values = np.asarray(fluid_history[name])
        scale = np.max(np.abs(values[:, :-1]), axis=0) + 1e-300
        changed |= np.abs(np.diff(values, axis=1)) / scale >= tolerance

    csum = np.concatenate(
        [np.zeros((n_nodes, 1), dtype=np.int32), np.cumsum(changed, axis=1, dtype=np.int32)],
        axis=1,
    )
    masks = np.ones((n_nodes, n_frames), dtype=bool)
    if n_frames > patience:
        masks[:, patience:] = (csum[:, patience:] - csum[:, : n_frames - patience]) > 0

    return masks[_node_slice(show_ghost_nodes)]


def render_profile_video(
    results_folder: str,
    fluid_state_var_names: list[str],
    speed: float = 1.0,          # < 1 slows the video (every stored step is held 1/speed frames);
                                 # > 1 skips stored steps (faster playback)
    fps: int = 60,               # playback frame rate of the video
    show_ghost_nodes: bool = False,
    show_unconverged_nodes: bool = False,
    size_px: tuple[int, int] | None = None,
    start_iteration: int | None = None,
    stop_iteration: int | None = None,
    figures_folder: str | Path = "Figures",
    show_phases: bool = False,
) -> str:
    """Render a video of the profiles of one or more fluid state variables during the
    time marching, and return its path.

    Every variable gets its own panel, and all panels show the same iteration in every
    frame. Up to three panels are stacked with a shared x-axis; more fill two columns.
    ``size_px`` defaults to 1280 x 720 pixels for one panel and grows with the number
    of panels.

    The video goes to the folder of the profile figures of the case,
    <figures_folder>/<case path>/, as <results folder>__<variables>__video_<first>_<last>,
    e.g. Figures/moby_dick/MD_20d/output_MD_20d__Pressure_Density__video_0_50000.mp4.
    The results folder is part of the name because several runs can share one config
    file.

    ``start_iteration`` and ``stop_iteration`` limit the video to the stored
    iterations between them, both included; by default the first and the last
    stored iteration. Each must be a stored iteration (a multiple of
    ``WRITE_INTERVAL``) or -1, the last stored iteration; otherwise a ValueError
    lists all stored iterations.
    For an unfinished run only the step files in the range are read.

    Temperature, Entropy, Mach, Quality and LiquidMassFraction (1 - Quality) are derived
    with the fluid model, only for the stored steps that appear in the video.

    With ``show_phases=True`` the nodes are coloured by their phase, from the vapour
    quality: liquid blue, two-phase mixture orchid, vapour (or supercritical) red.
    """
    if isinstance(fluid_state_var_names, str):
        fluid_state_var_names = [fluid_state_var_names]
    unsupported = [name for name in fluid_state_var_names if name not in _PROFILE_LABELS]
    if unsupported or not fluid_state_var_names:
        raise ValueError(f"fluid_state_var_names must hold one or more of {sorted(_PROFILE_LABELS)}, got {fluid_state_var_names}")
    if show_phases and show_unconverged_nodes:
        raise ValueError("show_phases and show_unconverged_nodes both colour the nodes; choose one.")

    history, kept, first, last = _video_history(results_folder, speed, start_iteration, stop_iteration)
    iters = np.asarray(history["iterIdxHistory"])[kept]
    times = np.asarray(history["timeHistory"])[kept]
    config = history["config"]
    nodes = _node_slice(show_ghost_nodes)
    x = np.asarray(history["meshData"]["xMeshNodes"])[nodes]

    # The convergence test compares successive stored steps, so it needs all of them.
    masks = _unconverged_masks(history, config, show_ghost_nodes) if show_unconverged_nodes else None
    if masks is not None:
        masks = masks[:, kept]

    # --- batched state computation (one fluid-model call per property) ---
    fh = history["fluidStateHistory"]
    p, rho, u = (np.asarray(fh[n])[nodes][:, kept] for n in ("Pressure", "Density", "Velocity"))
    derived = ("Temperature", "Entropy", "Mach", "Quality", "LiquidMassFraction")
    fm = None
    if show_phases or any(_profile_key(name) in derived for name in fluid_state_var_names):
        with contextlib.redirect_stdout(io.StringIO()):
            fm = Driver(config=config).fluidModel
    quality = None   # shared by Quality, LiquidMassFraction and show_phases
    profiles = []
    for name in fluid_state_var_names:
        key = _profile_key(name)
        if key not in derived:
            profiles.append(np.asarray(fh[key])[nodes][:, kept])
            continue
        with np.errstate(invalid="ignore", divide="ignore"):
            if key == "Temperature":
                prof = fm.computeTemperature_p_rho(p.ravel(), rho.ravel())
            elif key == "Entropy":
                prof = fm.computeEntropy_p_rho(p.ravel(), rho.ravel())
            elif key == "Mach":
                prof = fm.computeMach_u_p_rho(u.ravel(), p.ravel(), rho.ravel())
            else:
                if quality is None:
                    quality = np.asarray(fm.computeQuality_p_rho(p.ravel(), rho.ravel()))
                prof = quality if key == "Quality" else 1 - quality
        profiles.append(np.asarray(prof).reshape(p.shape))

    phaseColors = None
    if show_phases:
        if quality is None:
            quality = np.asarray(fm.computeQuality_p_rho(p.ravel(), rho.ravel()))
        phaseColors = _phase_colors(quality).reshape(p.shape)

    # --- static figure, built once; only artists' data change per frame ---
    # Up to three panels in one column, so that the profiles line up in x; more in two columns.
    n = len(fluid_state_var_names)
    columns = 1 if n <= 3 else 2
    rows = -(-n // columns)
    if size_px is None:
        size_px = (1280 if columns == 1 else 1920, max(720, 400 * rows))
    dpi = 100
    fig, axes = plt.subplots(rows, columns, sharex=True, squeeze=False, layout="constrained",
                             figsize=(size_px[0] / dpi, size_px[1] / dpi), dpi=dpi)
    lines, points = [], []
    for i, (ax, name, prof) in enumerate(zip(axes.flat, fluid_state_var_names, profiles)):
        finite = prof[np.isfinite(prof)]
        lo, hi = float(finite.min()), float(finite.max())
        pad = 0.05 * (hi - lo) if hi > lo else max(abs(lo) * 0.05, 1.0)
        ax.set_xlim(x.min(), x.max())
        ax.set_ylim(lo - pad, hi + pad)
        label, unit = _PROFILE_LABELS[name]
        ax.set_ylabel(f"{label} [{unit}]" if unit != "-" else label)
        ax.grid(alpha=0.3)
        if i + columns >= n:   # lowest panel of its column
            ax.xaxis.set_tick_params(labelbottom=True)
            ax.set_xlabel("x [m]")
        lines.append(ax.plot(x, prof[:, 0], lw=1.2, color="0.7" if show_phases else "tab:blue")[0])
        points.append(ax.scatter(x, prof[:, 0], s=10, zorder=3, color="green"))
    for ax in axes.flat[n:]:
        ax.set_visible(False)
    if show_phases:
        _add_phase_legend_entries(axes.flat[0])
        axes.flat[0].legend()
    title = fig.suptitle("")

    def update(k: int):
        for line, pts, prof in zip(lines, points, profiles):
            y = prof[:, k]
            line.set_ydata(y)
            pts.set_offsets(np.column_stack([x, y]))
            if masks is not None:
                pts.set_color(np.where(masks[:, k], "red", "green"))
            if phaseColors is not None:
                pts.set_color(phaseColors[:, k])
        title.set_text(f"iteration {iters[k]}, time {times[k]:.6g} s")

    fileName = f"{Path(results_folder).name}__{'_'.join(fluid_state_var_names)}__video_{first}_{last}"
    moving = [*lines, *points, title] + ([axes.flat[0].get_legend()] if show_phases else [])
    return _write_video(fig, update, moving, kept.size, fps, speed, results_folder, history, fileName, figures_folder)


def render_expansion_thermoplot_video(
    results_folder: str,
    thermoplot_config_file_path: str,
    zoom: bool = True,
    speed: float = 1.0,
    fps: int = 60,
    show_ghost_nodes: bool = False,
    start_iteration: int | None = None,
    stop_iteration: int | None = None,
    figures_folder: str | Path = "Figures",
    show_phases: bool = False,
) -> str:
    """Render a video of the expansion path in the T-s diagram of Thermoplot during the time
    marching, and return its path. It is saved like the profile video, as
    <results folder>__expansion_path__video_<first>_<last>; ``speed``, ``fps``,
    ``start_iteration``, ``stop_iteration`` and ``show_phases`` work as in render_profile_video.

    With ``zoom=True`` the diagram spans the expansion paths of all frames, with a margin of
    10 % of their span on every side, so that the expansion is centred. With ``zoom=False``
    the ranges of the Thermoplot config file are used. The ranges are the same in every
    frame, so that the isolines are computed only once (and cached by Thermoplot).
    """
    history, kept, first, last = _video_history(results_folder, speed, start_iteration, stop_iteration)
    config = history["config"]
    settings = ConfigThermoplot(config_file=thermoplot_config_file_path)
    settings.get_thermoplot_settings()
    if settings.diagram_type != "TS" or settings.thermoplot_settings["fluid_name"].lower() != config.fluidName().lower():
        raise ValueError(f"{thermoplot_config_file_path} must be a TS diagram of {config.fluidName()}.")
    iters = np.asarray(history["iterIdxHistory"])[kept]
    times = np.asarray(history["timeHistory"])[kept]

    fh = history["fluidStateHistory"]
    nodes = _node_slice(show_ghost_nodes)
    p, rho = (np.asarray(fh[n])[nodes][:, kept] for n in ("Pressure", "Density"))
    with contextlib.redirect_stdout(io.StringIO()):
        fm = Driver(config=config).fluidModel
    with np.errstate(invalid="ignore", divide="ignore"):
        s = np.asarray(fm.computeEntropy_p_rho(p.ravel(), rho.ravel()), dtype=float).reshape(p.shape)
        T = np.asarray(fm.computeTemperature_p_rho(p.ravel(), rho.ravel()), dtype=float).reshape(p.shape)
        if show_phases:
            phaseColors = _phase_colors(fm.computeQuality_p_rho(p.ravel(), rho.ravel())).reshape(p.shape)

    overwriteSettings = None
    if zoom:
        finite = np.isfinite(s) & np.isfinite(T)
        overwriteSettings = {}
        for key, values in (("S_range", s[finite]), ("T_range", T[finite])):
            lo, hi = float(values.min()), float(values.max())
            pad = 0.1 * (hi - lo) if hi > lo else 0.01 * abs(lo)
            overwriteSettings[key] = [lo - pad, hi + pad]
    fig = thermoplot_cached(thermoplot_config_file_path, thermoplot_overwrite_settings=overwriteSettings)
    ax = fig.get_axes()[0]
    path, = ax.plot(s[:, 0], T[:, 0], color=LINE_COLORS[0], marker="o", markersize=2, zorder=10)
    if show_phases:
        points = ax.scatter(s[:, 0], T[:, 0], s=10, zorder=10, color=phaseColors[:, 0])
        _add_phase_legend_entries(ax)
        ax.legend(loc="upper right")
    # Only the text that changes every frame would need a new LaTeX run per frame, so it is
    # set without LaTeX; matplotlib compiles the fixed labels of the diagram once and caches them.
    title = ax.text(0.02, 0.98, "", transform=ax.transAxes, va="top", usetex=False, zorder=11,
                    bbox=dict(facecolor="white", edgecolor="0.5"))

    def update(k: int):
        path.set_data(s[:, k], T[:, k])
        if show_phases:
            points.set_offsets(np.column_stack([s[:, k], T[:, k]]))
            points.set_color(phaseColors[:, k])
        title.set_text(f"iteration {iters[k]}, time {times[k]:.6g} s")

    fileName = f"{Path(results_folder).name}__expansion_path__video_{first}_{last}"
    moving = [path, title] + ([points, ax.get_legend()] if show_phases else [])
    return _write_video(fig, update, moving, kept.size, fps, speed, results_folder, history, fileName, figures_folder)


def _video_history(results_folder: str, speed: float, start_iteration: int | None, stop_iteration: int | None):
    """Return (history, kept, first, last) for a video: the history of the stored steps from
    start_iteration to stop_iteration, both included (by default the first and the last stored
    step), and the indexes of the steps that appear in the video (kept), one frame each. For an
    unfinished run only the step files in the range are read."""
    if speed <= 0:
        raise ValueError("speed must be a positive number")
    folder = Path(results_folder)
    if (folder / "Results.pik").is_file():
        history = next(iter(collect_results_by_folder([results_folder]).values()))
        available = np.asarray(history["iterIdxHistory"])
    else:
        history = None
        available = np.array(sorted(int(f.stem.split("_")[1]) for f in folder.glob("step_*.pik")))
    first = available[0] if start_iteration is None else start_iteration
    last = available[-1] if stop_iteration is None else stop_iteration
    first, last = (available[-1] if value == -1 else value for value in (first, last))   # -1: last stored step
    for name, value in (("start_iteration", first), ("stop_iteration", last)):
        if value not in available:
            raise ValueError(
                f"\n{results_folder}: {name}={value} is not a stored iteration.\n"
                f"Available iteration indexes ({available.size} total):\n"
                f"{np.array2string(available, threshold=sys.maxsize)}\n"
            )
    if first > last:
        raise ValueError(f"start_iteration ({first}) is after stop_iteration ({last}).")

    if history is None:
        history = Driver.assembleResultHistory(folder, verbose=False, iterIdxRange=(first, last))
    else:
        keep = (available >= first) & (available <= last)
        history["iterIdxHistory"] = available[keep]
        history["timeHistory"] = np.asarray(history["timeHistory"])[keep]
        history["fluidStateHistory"] = {
            name: np.asarray(values)[:, keep] for name, values in history["fluidStateHistory"].items()
        }

    # speed >= 1: every int(speed)-th stored step; speed < 1: every stored step, which _write_video
    # holds for 1/speed frames. Only the kept steps are evaluated, which matters for the
    # properties from the fluid model.
    kept = np.arange(0, len(history["iterIdxHistory"]), int(round(speed)) if speed >= 1 else 1)
    return history, kept, first, last


def _write_video(fig, update, moving, numFrames, fps, speed, results_folder, history, fileName, figures_folder) -> str:
    """Write the frames update(0), ..., update(numFrames - 1) to
    <figures_folder>/<case path>/<fileName>.mp4, close the figure and return the path of the video.

    The figure is drawn in full only once. Every frame restores that background and redraws only
    the moving artists on it (blitting), which is many times faster than drawing the whole figure,
    with its axes, ticks and labels, again. Below speed 1, FFmpeg holds every frame for 1/speed
    frames of the video, by reading the frames at fps * speed, instead of receiving the same
    frame 1/speed times."""
    outputFolder = _figure_output_folder(Path(figures_folder), [_case_path(results_folder, history)])
    outputFolder.mkdir(parents=True, exist_ok=True)
    # The extension is appended, since a results folder such as output_P1_0.5 may contain a dot.
    outputPath = f"{outputFolder / fileName}.mp4"

    canvas = FigureCanvasAgg(fig)       # an Agg canvas whatever the backend, for its pixel buffer
    update(0)                           # the layout makes room for the text of the first frame
    for artist in moving:
        artist.set_animated(True)       # left out of the full draw
    canvas.draw()
    background = canvas.copy_from_bbox(fig.bbox)
    moving = sorted(moving, key=lambda artist: artist.get_zorder())   # the order of a full draw
    video = imageio_ffmpeg.write_frames(
        outputPath, canvas.get_width_height(), pix_fmt_in="rgba", fps=fps * min(speed, 1.0),
        codec="libx264", quality=None, macro_block_size=2, ffmpeg_log_level="error",
        output_params=["-r", str(fps), "-crf", "20", "-preset", "veryfast", "-movflags", "+faststart"],
    )
    video.send(None)
    for k in range(numFrames):
        update(k)
        canvas.restore_region(background)
        for artist in moving:
            fig.draw_artist(artist)
        video.send(canvas.buffer_rgba())
    video.close()
    plt.close(fig)
    print(f"Saved video: {outputPath}")
    return outputPath







# ==========================================
#  Verification and Validation Metrics
# ==========================================
def compute_v_and_v_metrics(
    resultsFolders: list[str],
    fluidStateVarNames: list[str],
    verificationData: VandVSpec = None,
    validationData: VandVSpec = None,
) -> dict:
    """Compare each simulation result folder against its corresponding
    verification and/or validation data file, matched by position.
 
    Parameters
    ----------
    resultsFolders:
        Simulation result folders to compare, each at its final stored
        iteration.
    fluidStateVarNames:
        Fluid state variables that verification/validation data is allowed
        to be for; each supplied data file's variable is checked against
        this list.
    verificationData, validationData:
        Optional `VandVSpec` objects. Their files are flattened in the
        declared variable/path order and matched one-to-one with
        `resultsFolders`. At least one of the two must be given.
 
    Returns
    -------
    dict
        `{resultsFolder: {"verification": {...}, "validation": {...}}}`,
        with only the keys for which data was supplied. Each `{...}` holds
        "variable", "absolute_error" and "relative_error".
    """
    if verificationData is None and validationData is None:
        raise ValueError("At least one of verificationData or validationData must be provided.")

    def _records_in_order(spec: Optional[VandVSpec]) -> list[dict]:
        if spec is None:
            return []
        records = []
        for variable, paths in spec.paths.items():
            records.extend(_process_v_and_v_data(paths))
        return records

    verificationRecords = _records_in_order(verificationData)
    validationRecords = _records_in_order(validationData)
    if verificationData is not None and len(verificationRecords) != len(resultsFolders):
        raise ValueError(
            f"verificationData ({len(verificationRecords)} entries) must match "
            f"resultsFolders ({len(resultsFolders)} entries)."
        )
    if validationData is not None and len(validationRecords) != len(resultsFolders):
        raise ValueError(
            f"validationData ({len(validationRecords)} entries) must match "
            f"resultsFolders ({len(resultsFolders)} entries)."
        )

    simulationResultsHistories = collect_results_by_folder(resultsFolders, iterationIndexes=[-1]*len(resultsFolders))
    finalIterationIndexes = [
        history["iterIdxHistory"][-1] for history in simulationResultsHistories.values()
    ]
    resultsAtFinalIdxs = extract_results_at_iteration_indexes(
        simulationResultsHistories, finalIterationIndexes
    )

    table = Table(title="Verification and Validation")
    table.add_column("Results Folder", style="blue")
    table.add_column("Variable", style="cyan")
    table.add_column("Type", style="yellow")
    table.add_column("Max Absolute Error", justify="right", style="magenta")
    table.add_column("Max Relative Error", justify="right", style="green")
 
    v_and_v_metrics = {}
 
    for i, (resultsFolder, resultsAtIterIdx) in enumerate(resultsAtFinalIdxs.items()):
        xMeshNodes = resultsAtIterIdx["meshData"]["xMeshNodes"][1:-1]
        entry = {}
 
        for kind, records in (("verification", verificationRecords), ("validation", validationRecords)):
            if not records:
                continue

            record = records[i]
            var = list(record.keys())[1]
            if var not in fluidStateVarNames:
                raise ValueError(
                    f"{kind.capitalize()} data for result '{resultsFolders[i]}' is "
                    f"for variable '{var}', "
                    f"which is not in fluidStateVarNames {fluidStateVarNames}."
                )
 
            simulationProfile = _compute_fluid_state_var_profile(var, resultsAtIterIdx)
            referenceX = record["deviceX"]
            referenceValue = record[var]
 
            if np.array_equal(referenceX, xMeshNodes):
                simulationAtReference = simulationProfile
            else:
                interpolant = interp1d(
                    xMeshNodes, simulationProfile, kind="linear", fill_value="extrapolate"
                )
                simulationAtReference = interpolant(referenceX)
 
            absolute_error = simulationAtReference - referenceValue
            relative_error = np.abs(absolute_error) / np.abs(referenceValue)
 
            entry[kind] = {
                "variable": var,
                "absolute_error": absolute_error,
                "relative_error": relative_error,
            }
 
            table.add_row(
                str(resultsFolder),
                var,
                kind.capitalize(),
                f"{np.max(np.abs(absolute_error)):.3e}",
                f"{float(np.max(relative_error)*100):.1f} %",
            )
 
        v_and_v_metrics[resultsFolder] = entry
 
    Console().print(table)

    return v_and_v_metrics



# ==========================================
#  Mesh Sequencing and Residuals
# ==========================================
_SEQUENCING_VARIABLES = ("Density", "Velocity", "Pressure")
_SEQUENCING_METHOD_STYLES = {"l1_norm": ("-", r"$L^1$ norm"), "l2_norm": ("--", r"$L^2$ norm"), "vertical": (":", "maximum")}
_SEQUENCING_VARIABLE_MARKERS = {"Density": "o", "Velocity": "s", "Pressure": "^", "max": "o"}


def compute_mesh_sequencing_changes(
    resultsFolders: list[str],
    methods: Sequence[str] = ("l1_norm",),
) -> dict:
    """Relative change of the density, velocity and pressure between every two
    successive meshes of one or more mesh-sequencing runs, computed as the solver
    does (pyshockflow.driver.relativeMeshChange), so that the stopping criterion can be
    evaluated afterwards in another norm or with another tolerance. The values are
    printed as a table.

    Parameters
    ----------
    resultsFolders:
        Results folders of runs with mesh sequencing.
    methods:
        Norms in which the change is computed: "l1_norm", "l2_norm" and/or "vertical".

    Returns
    -------
    dict
        {resultsFolder: {"config": Config, "numMeshNodes": array, method: {"Density": array,
        "Velocity": array, "Pressure": array, "max": array}}}, with one entry per
        refinement and numMeshNodes the number of interior nodes of the finer mesh. "max" is
        the maximum over the three variables, the value the solver compares with
        RELATIVE_MESH_SEQUENCING_TOLERANCE.
    """
    table = Table(title="Relative change between successive meshes")
    table.add_column("Results Folder", style="blue")
    table.add_column("Nodes", justify="right")
    table.add_column("Norm", style="cyan")
    for variable in _SEQUENCING_VARIABLES:
        table.add_column(variable, justify="right")
    table.add_column("max", justify="right", style="magenta")

    changes = {}
    for resultsFolder, history in collect_results_by_folder(resultsFolders).items():
        snapshots = history["sequencingSnapshots"]
        if len(snapshots) < 2:
            raise ValueError(f"{resultsFolder}: results hold fewer than two meshes, so no change between meshes can be computed.")
        changes[resultsFolder] = {
            "config": history["config"],
            "numMeshNodes": np.array([snapshot["meshData"]["numMeshNodes"] - 2 for snapshot in snapshots[1:]]),
        }
        for method in methods:
            values = {
                variable: np.array([
                    relativeMeshChange(
                        new["meshData"]["xMeshNodes"], new["fluidState"][variable],
                        old["meshData"]["xMeshNodes"], old["fluidState"][variable], method,
                    )
                    for old, new in zip(snapshots[:-1], snapshots[1:])
                ])
                for variable in _SEQUENCING_VARIABLES
            }
            values["max"] = np.max([values[variable] for variable in _SEQUENCING_VARIABLES], axis=0)
            changes[resultsFolder][method] = values
        for i, numNodes in enumerate(changes[resultsFolder]["numMeshNodes"]):
            for method in methods:
                table.add_row(
                    str(resultsFolder), str(numNodes), method,
                    *(f"{changes[resultsFolder][method][key][i]:.3e}" for key in (*_SEQUENCING_VARIABLES, "max")),
                )

    Console().print(table)
    return changes


def generate_mesh_sequencing_convergence_fig(
    resultsFolders: list[str],
    simulationLegendLabels: Optional[list[str]] = None,
    methods: Sequence[str] = ("l1_norm",),
    perVariable: bool = False,
    legendTitle: Optional[str] = None,
    legendLocation: str = "best",
    saveFigures: bool = True,
    figuresFolder: str | Path = "Figures",
    figureFormats: tuple[str, ...] = ("pdf",),
    figureSize: tuple[float, float] = (6.2, 3.1),
    fontSize: float = 10,
) -> plt.Figure:
    """Plot the relative change between successive meshes of one or more mesh-sequencing
    runs against the number of nodes of the finer mesh, on logarithmic axes, with the
    tolerance (RELATIVE_MESH_SEQUENCING_TOLERANCE) as a dashed black line. The changes
    are computed with compute_mesh_sequencing_changes(), which also prints them.

    Every run has its own colour and every norm its own line style: solid for
    "l1_norm", dashed for "l2_norm" and dotted for "vertical". By default, the maximum
    over the density, velocity and pressure is drawn, the value the solver compares with
    the tolerance. With perVariable=True, the three variables are drawn separately
    instead, with circles, squares and triangles, to show whether the normalisation puts
    them on the same scale. Since the number of nodes doubles per refinement, a slope
    of -1 means first-order convergence.

    Parameters
    ----------
    resultsFolders:
        Results folders of runs with mesh sequencing.
    simulationLegendLabels:
        Legend label of each results folder (same order/length). Defaults to the
        folder paths.
    methods:
        Norms to draw: "l1_norm", "l2_norm" and/or "vertical".
    perVariable:
        If True, draws the density, velocity and pressure separately instead of their
        maximum.
    legendTitle, legendLocation:
        Optional header of the legend box and matplotlib location string of the legend.
    saveFigures:
        If True, saves the figure as
        <figuresFolder>/<case path>/mesh_sequencing__<methods>[__per_variable].<format>,
        with the case path as in generate_fluid_state_var_profile_figs(), and a
        "compare__" folder for several cases.
    figuresFolder, figureFormats, figureSize, fontSize:
        As in generate_fluid_state_var_profile_figs().

    Returns
    -------
    matplotlib.figure.Figure
    """
    changes = compute_mesh_sequencing_changes(resultsFolders, methods)
    if simulationLegendLabels is None:
        simulationLegendLabels = list(changes.keys())
    if len(simulationLegendLabels) != len(changes):
        raise ValueError("simulationLegendLabels must contain one label for each results folder.")

    use_plot_style(fontSize)
    fig, ax = plt.subplots(figsize=figureSize)
    variables = _SEQUENCING_VARIABLES if perVariable else ("max",)
    for simIndex, change in enumerate(changes.values()):
        for method in methods:
            for variable in variables:
                ax.plot(
                    change["numMeshNodes"], change[method][variable],
                    color=LINE_COLORS[simIndex % len(LINE_COLORS)], linestyle=_SEQUENCING_METHOD_STYLES[method][0],
                    marker=_SEQUENCING_VARIABLE_MARKERS[variable], zorder=3,
                )

    # The legend explains the colours (runs), line styles (norms) and markers (variables)
    # in separate columns, rather than every combination.
    groups = []
    if len(changes) > 1 or (len(methods) == 1 and not perVariable):
        groups.append([
            Line2D([], [], color=LINE_COLORS[i % len(LINE_COLORS)], marker=None if perVariable else "o", label=label)
            for i, label in enumerate(simulationLegendLabels)
        ])
    if len(methods) > 1:
        groups.append([
            Line2D([], [], color="black", linestyle=_SEQUENCING_METHOD_STYLES[method][0], label=_SEQUENCING_METHOD_STYLES[method][1])
            for method in methods
        ])
    if perVariable:
        groups.append([
            Line2D([], [], color="black", linestyle="none", marker=_SEQUENCING_VARIABLE_MARKERS[variable], label=variable.lower())
            for variable in _SEQUENCING_VARIABLES
        ])
    for tolerance in sorted({change["config"].relativeMeshSequencingTolerance() for change in changes.values()}):
        groups[0].append(ax.axhline(tolerance, color="black", linestyle="--", linewidth=1.0, label=f"Tolerance {tolerance:g}", zorder=2))
    # Blank entries fill up the shorter groups, so that every group is one column.
    numRows = max(len(group) for group in groups)
    handles = [handle for group in groups for handle in group + [Line2D([], [], linestyle="none")] * (numRows - len(group))]

    allNodes = sorted({int(n) for change in changes.values() for n in change["numMeshNodes"]})
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks(allNodes, [str(n) for n in allNodes])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlabel("Number of nodes")
    ax.set_ylabel("Relative change to the previous mesh")
    legend = ax.legend(
        handles=handles, ncols=len(groups), loc=legendLocation,
        title=legendTitle, title_fontproperties={"weight": "bold"}, alignment="left",
    )
    if legendTitle:
        fig.add_artist(_LegendHeaderRule(legend))

    if saveFigures:
        outputFolder = _figure_output_folder(
            Path(figuresFolder),
            [_case_path(resultsFolder, change) for resultsFolder, change in changes.items()],
        )
        fileName = "mesh_sequencing__" + "_".join(methods) + ("__per_variable" if perVariable else "")
        _save_figure(fig, outputFolder / fileName, figureFormats)

    return fig


def generate_residual_history_figs(
    resultsFolders: list[str],
    scaled: bool = True,
    legendTitle: Optional[str] = None,
    legendLocation: str = "best",
    saveFigures: bool = True,
    figuresFolder: str | Path = "Figures",
    figureFormats: tuple[str, ...] = ("pdf",),
    figureSize: tuple[float, float] = (6.2, 3.1),
    fontSize: float = 10,
) -> list[plt.Figure]:
    """Plot for every results folder the residuals of the mass, momentum and energy
    equation against the iteration, on one logarithmic axis.

    The residual of an equation is the change of its conservative variable in one time
    step, and its norm is the 2-norm over the interior nodes divided by their number,
    the quantity of which the console prints the logarithm. The three conservative
    variables differ in unit and size (kg/m^3, kg/(m^2 s) and J/m^3), so that their
    residuals differ by orders of magnitude. With scaled=True, each residual is divided
    by its largest value in the first five iterations, so that all three start near one
    and their decrease can be compared in orders of magnitude.

    For a mesh-sequencing run, a dotted vertical line marks every refinement, labelled
    with the number of nodes of the new mesh. The residual of a given imbalance falls
    by a factor of about 2.8 with every refinement, since the time step halves and the
    norm is divided by twice as many nodes, so the levels reached on different meshes
    cannot be compared directly.

    Parameters
    ----------
    resultsFolders:
        Results folders to plot, one figure each.
    scaled:
        If True, divides each residual by its largest value in the first five iterations.
    legendTitle, legendLocation:
        Optional header of the legend box and matplotlib location string of the legend.
    saveFigures:
        If True, saves every figure as <figuresFolder>/<case path>/residuals.<format>,
        with the case path as in generate_fluid_state_var_profile_figs().
    figuresFolder, figureFormats, figureSize, fontSize:
        As in generate_fluid_state_var_profile_figs().

    Returns
    -------
    list[matplotlib.figure.Figure]
        One figure per results folder, in the same order.
    """
    use_plot_style(fontSize)
    figures = []
    for resultsFolder, history in collect_results_by_folder(resultsFolders).items():
        residuals = history["residualHistory"]
        if len(residuals["iterIdx"]) == 0:
            raise ValueError(f"{resultsFolder}: no residuals were saved for this run.")

        fig, ax = plt.subplots(figsize=figureSize)
        for color, equation in zip(LINE_COLORS, ("Mass", "Momentum", "Energy")):
            values = residuals[equation] / (np.max(residuals[equation][:5]) if scaled else 1.0)
            ax.plot(residuals["iterIdx"], values, color=color, linewidth=1.0, label=equation, zorder=3)

        # The last iteration on every mesh but the finest is the iteration index of its snapshot.
        snapshots = history["sequencingSnapshots"]
        for snapshot, nextSnapshot in zip(snapshots[:-1], snapshots[1:]):
            ax.axvline(snapshot["iterIdx"] + 1, color="0.5", linestyle=":", linewidth=0.8, zorder=2)
            ax.text(
                snapshot["iterIdx"] + 1, 0.97, f"{nextSnapshot['meshData']['numMeshNodes'] - 2} nodes ",
                transform=ax.get_xaxis_transform(), rotation=90, ha="right", va="top",
                fontsize="x-small", color="0.4",
            )

        ax.set_yscale("log")
        ax.set_xlim(residuals["iterIdx"][0], residuals["iterIdx"][-1])
        ax.set_xlabel("Iteration")
        ax.set_ylabel("Scaled residual" if scaled else "Residual")
        legend = ax.legend(loc=legendLocation, title=legendTitle, title_fontproperties={"weight": "bold"}, alignment="left")
        if legendTitle:
            fig.add_artist(_LegendHeaderRule(legend))

        if saveFigures:
            outputFolder = _figure_output_folder(Path(figuresFolder), [_case_path(resultsFolder, history)])
            _save_figure(fig, outputFolder / "residuals", figureFormats)
        figures.append(fig)

    return figures








# ==========================================
#  Expansion Path Thermoplot
# ==========================================
def generate_expansion_thermoplot(
    resultsFolders: list[str], 
    iterationIndexes: list[int],
    simulationLegendLabels: list[str],
    thermoplotConfigFilePath: str,
    showGhostNodes: bool = False,
    separatePlots: bool = False,
    showPhases: bool = False,
    ) -> type[plt.Figure]:
    """
    Plot expansion paths from multiple simulation results on a single thermoplot.

    Args:
        thermoplotConfigFilePath: Path to the thermoplot configuration file.
        resultsFolders: List of paths to the results folders.
        iterationIndexes: List of iteration indexes to plot.
        simulationLegendLabels: List of labels for each expansion path.
        thermoplotConfigFilePath: Path to the thermoplot configuration file.
        showPhases: If True, the nodes are coloured by their phase, as in
            generate_fluid_state_var_profile_figs.
    """
    # Extract simulationResultsHistories from resultsFolders
    simulationResultsHistories = collect_results_by_folder(
        resultsFolders, iterationIndexes=iterationIndexes
    )

    # extact the iterIdx of interest from each of the results histories. and convert the 
    # collectdResultsHistories dict from a nested dict with subdicts according to the dicts
    # resulting form the assembleResultHistory() method to those resulting from the 
    # saveSingleIterResult() method. Instantiate a new dict with clearer name for this
    simulationResultsAtIterIdxs = extract_results_at_iteration_indexes(simulationResultsHistories, iterationIndexes)

    # if multiple results folders are specified, the results of each will be
    # plotted on the same figure for comparison. This only makes sense if the 
    # original simulations for which results are stored in the results folders
    # were performed with the same working fluid.
    workingFluids = []
    for resultsAtIterIdx in simulationResultsAtIterIdxs.values():
        workingFluids.append(resultsAtIterIdx["config"].fluidName())
        if not all(fluid == workingFluids[0] for fluid in workingFluids):
            raise ValueError("""
            Multiple results folders were specified. The thermoplot_expansion_plot()
            function is written to plot the results of multiple simulations on the same figure for comparison.
            For proper functionality, the working fluids of the simulations must be identical. 
            For simulations with different working fluids, please call the thermoplot_expansion_plot() 
            function separately for each results folder.
            """)

    # collect entropy and temperature arrays across all simulation files,
    # tracking global min/max to set thermoplot axis limits
    all_entropy = []
    all_temperature = []
    all_phase_colors = []

    for resultsAtIterIdx in simulationResultsAtIterIdxs.values():
        with pyshockflow.post_processing.HiddenPrints():
            driver = Driver(config=resultsAtIterIdx["config"])

        node_slice = slice(None) if showGhostNodes else slice(1, -1)
        pressure = resultsAtIterIdx["fluidState"]['Pressure'][node_slice]
        density = resultsAtIterIdx["fluidState"]['Density'][node_slice]
        entropy = driver.fluidModel.computeEntropy_p_rho(pressure, density)
        temperature = driver.fluidModel.computeTemperature_p_rho(pressure, density)

        # nodes with nan or inf entropy or temperature are left out of the expansion path
        finite = np.isfinite(entropy) & np.isfinite(temperature)
        all_entropy.append(entropy[finite])
        all_temperature.append(temperature[finite])
        if showPhases:
            all_phase_colors.append(_phase_colors(driver.fluidModel.computeQuality_p_rho(pressure, density))[finite])

    # adapt thermoplot limits to span all expansion paths with margin
    global_entropy_min = min(s.min() for s in all_entropy)
    global_entropy_max = max(s.max() for s in all_entropy)
    global_temp_min    = min(t.min() for t in all_temperature)
    global_temp_max    = max(t.max() for t in all_temperature)

    thermoplot_overwrite_settings = {
        "S_range": [global_entropy_min * 0.80, global_entropy_max * 1.2],
        "T_range": [global_temp_min    * 0.80, global_temp_max    * 1.2],
    }

    # working fluid can be obtained from any of the config files
    # and should match with that specified in the thermoplot config file.
    config = next(iter(simulationResultsAtIterIdxs.values()))["config"]
    config_thermoplot = ConfigThermoplot(config_file=thermoplotConfigFilePath)
    config_thermoplot.get_thermoplot_settings()
    if config.fluidName() != config_thermoplot.thermoplot_settings["fluid_name"]:
        raise ValueError(f"""
            Working fluid in simulation results ({config.fluidName()}) does not 
            match working fluid in thermoplot config file ({config.thermoplot_settings['fluid_name']}).
            Please ensure that the thermoplot config file is set up for the correct working fluid for 
            the simulation results you are trying to analyze.
            """)

    # get plot background and plot each expansion path
    color_cycle = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    figures = []
    plot_items = zip(all_entropy, all_temperature, simulationLegendLabels)
    for i, (entropy, temperature, label) in enumerate(plot_items):
        # one figure per expansion path, or one figure for all of them
        if separatePlots or i == 0:
            fig = thermoplot_cached(
                thermoplotConfigFilePath,
                thermoplot_overwrite_settings=thermoplot_overwrite_settings,
            )
            ax = fig.get_axes()[0]
            try:
                manager = fig.canvas.manager
                window_name = resultsFolders[i] if separatePlots else "Multiple simulations"
                manager.set_window_title(f"{window_name}: Expansion Path")
            except AttributeError:
                pass
            figures.append(fig)
        color = color_cycle[i % len(color_cycle)]
        ax.plot(entropy, temperature, color=color, marker='o', markersize=2, label=label)
        if showPhases:
            ax.scatter(entropy, temperature, s=6, zorder=3, color=all_phase_colors[i])
        # legend once all expansion paths of the figure are drawn
        if separatePlots or i == len(all_entropy) - 1:
            if showPhases:
                _add_phase_legend_entries(ax)
            ax.legend()

    return figures if separatePlots else figures[0]








# ========================================================
#  Legacy
# ========================================================
def construct_ideal_expansion_path(pickleFilePath: type[WindowsPath]) -> np.ndarray:
    with open(str(pickleFilePath), 'rb') as file:
        simulationResults = pickle.load(file)
    config = simulationResults['config']

    # if solution is computed using ideal gas model compute also reference from nozzle 
    # theory to check validity of results.
    if config.fluidModelType() == "ideal": 
        xMeshNodes = simulationResults["meshData"]["xMeshNodes"][1:-1]
        deviceAreaRatio =  simulationResults['meshData']['deviceAreaAtMeshNodes'][1:-1] / np.min(simulationResults['meshData']['Area Tube'])
        with pyshockflow.post_processing.HiddenPrints():
            driver = Driver(config=config)
        gammaFluid = driver.fluidModel.gmma
        def machFunction(machLocal, areaRatioLocal, gammaFluid):
            residual = areaRatioLocal - 1/machLocal * (2/(gammaFluid+1) * \
                       (1 + (gammaFluid-1)/2 * machLocal**2))**((gammaFluid+1)/(2*(gammaFluid-1)))
            return residual

        theoreticalMach = np.zeros(len(xMeshNodes))
        idThroat = np.argmin(deviceAreaRatio)
        for iPoint in range(len(xMeshNodes)):
            if iPoint < idThroat:
                theoreticalMach[iPoint] = fsolve(machFunction, 0.1, args=(deviceAreaRatio[iPoint], gammaFluid))[0]
            else:
                theoreticalMach[iPoint] = fsolve(machFunction, 1.2, args=(deviceAreaRatio[iPoint], gammaFluid))[0]
    else:
        raise ValueError("construct_ideal_expansion_path is only applicable for" \
        " ideal gas models. The fluid model type is: %s" %(config.fluidModelType()))
    return np.column_stack((xMeshNodes, theoreticalMach))



