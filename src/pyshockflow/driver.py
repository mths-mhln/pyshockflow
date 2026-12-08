# To the person extending this code. Please spend time making the 
# code readable, maintainable, documented, modular, and self-explanatory. 
# Quick and dirty code will significantly impede future development. 
# a little extra time spent on these things goes a long way.
# I tried my best refactoring what I was given to these standards, 
# and holding myself to them. I hope you do the same. 


import os
import re
import pickle
import sys
import copy
import shutil
from time import time as wallTime
from functools import lru_cache

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path

from pyshockflow import RiemannProblem
from pyshockflow import FluidIdeal, FluidReal
from pyshockflow.advection_roe import (
    computeFluxRoeBaseMUSCL,
    computeFluxRoeBaseNoMUSCL,
    computeFluxRoeArabiMUSCL, 
    computeFluxRoeArabiNoMUSCL,
    computeFluxRoeVinokurMUSCL,
    computeFluxRoeVinokurNoMUSCL,
)

from pyshockflow.math_utils import (
    getConservativesFromFluidState,
    getFluidStateFromConservatives,
    computeAdvectionFluxFromConservatives
)


def relativeMeshChange(xNew, valuesNew, xOld, valuesOld, method):
    """
    Relative change of a fluid state variable between two successive meshes of the
    mesh sequencing. The solution on the previous mesh is interpolated linearly onto
    the interior nodes of the new mesh, and the difference e is measured relative to
    the solution on the new mesh, in the same norm:

        "l1_norm":   integral |e| dx         / integral |new| dx
        "l2_norm":   sqrt(integral e^2 dx)   / sqrt(integral new^2 dx)
        "vertical":  max |e|                 / max |new|

    The integrals are evaluated with the trapezoidal rule, which weights every node
    with the length of the nozzle it represents, the discrete norms of LeVeque (2002),
    Finite Volume Methods for Hyperbolic Problems, eq. (8.3). Without these weights,
    the norm would grow with the number of nodes. A shock that moves by a distance d
    between two meshes changes the L1 norm by d times the jump, so that the L1 norm
    goes to zero as the shock position converges, whereas the maximum stays of the
    order of the jump on every mesh.

    Arguments
    ---------
    xNew, valuesNew : np.ndarray
        Node positions and values on the new (finer) mesh, halo nodes included.
    xOld, valuesOld : np.ndarray
        Node positions and values on the previous (coarser) mesh, halo nodes included.
    method : str
        "l1_norm", "l2_norm" or "vertical".

    Returns
    -------
    float
        The relative change.
    """
    x = xNew[1:-1]
    new = valuesNew[1:-1]
    difference = np.abs(new - np.interp(x, xOld, valuesOld))
    if method == "vertical":
        return np.max(difference) / (np.max(np.abs(new)) + 1e-300)
    p = {"l1_norm": 1, "l2_norm": 2}[method]
    return (np.trapezoid(difference**p, x) / (np.trapezoid(np.abs(new)**p, x) + 1e-300)) ** (1 / p)


class Driver:
    def __init__(self, config=None, restartFilePath=None):
        """
        Initialize the Driver object for a new simulation or to continue a previous
        simulation from a restart file.

        Arguments
        ---------
        config : Config
            Config object containing the user-specified simulation parameters. Originally
            read from a config file by a Config object.
        restartFilePath : str, optional
            The path to the restart file, which contains the simulation data from a
            previous step. If not provided, a configuration file must be specified.

        Returns
        -------
        None, stores all the relevant information as attributes of the Driver class.
        """
        if config is None and restartFilePath is None:
            raise ValueError(
                "Either a configuration file path or a restart file path must be provided."
            )
        if restartFilePath is None:
            # Prepare Driver object to start a new simulation from scratch based
            # on the configuration options provided by the user.
            self.prepareCleanStart(config)
        else:
            # Prepare Driver object to continue simulation from a previous step.
            # If user specifies a config file as well, the old simulation configuration
            # options stored in the restart file will be overwritten by the new ones.
            self.prepareRestart(config, restartFilePath)
            

    # =========================================================================
    #  Configure simulation
    # =========================================================================

    def prepareCleanStart(self, config):
        """
        Prepare a fresh simulation from scratch: read config, build mesh, instantiate
        the fluid model, initialize the fluid state, and set boundary conditions.

        Arguments
        ---------
        config : Config
            Config object containing the user-specified simulation parameters.

        Returns
        -------
        None, but populates all attributes needed by solve().
        """
        self._printWelcomeBanner(config)

        deviceGeometryData = self.extractDeviceGeometricalFeatures(config)
        meshData           = self.generateMesh(config, deviceGeometryData)
        fluidModel         = self.instantiateFluidModel(config)
        fluidState         = self.initializeFluidStateArrays(config, deviceGeometryData, meshData, fluidModel)
        fluidState         = self.setBoundaryConditions(config, fluidModel, fluidState)

        # Conservative variables are derived from the fluidState variables; initialise them
        # so that updateSolution() can operate on them from the very first step.
        conservativeState  = self._conservativesFromFluidState(fluidState, fluidModel)

        # Output paths - created fresh (never from a previous run).
        resultsSubdirPath = self._prepareResultsSubdirPath(config, restartFilePath=None)

        # Pack everything the solver needs into attributes.
        self.config              = config
        self.meshData            = meshData
        self.deviceGeometryData  = deviceGeometryData
        self.fluidModel          = fluidModel
        self.fluidState          = fluidState
        self.conservativeState   = conservativeState
        self.resultsSubdirPath   = resultsSubdirPath
        self.time                = 0.0
        self.iterationIndex      = 0
        self.restartFilePath     = None


    @staticmethod
    def _selectRestartFile(restartFilePath):
        """Select a saved iteration when restarting from a result directory or history."""
        restartPath = Path(restartFilePath)
        if restartPath.is_file() and restartPath.name != "Results.pik":
            return restartPath, None

        resultsPath = restartPath / "Results.pik" if restartPath.is_dir() else restartPath
        if resultsPath.is_file():
            with open(resultsPath, "rb") as file:
                results = pickle.load(file)
            available = np.asarray(results["iterIdxHistory"], dtype=int)
            restartSource = resultsPath
        elif restartPath.is_dir():
            available = np.asarray(
                sorted(int(path.stem.split("_")[1]) for path in restartPath.glob("step_*.pik")),
                dtype=int,
            )
            restartSource = restartPath
        else:
            raise FileNotFoundError(f"Restart path not found: {restartFilePath}")

        if available.size == 0:
            raise ValueError(f"No restart iterations found in {restartSource}.")

        print(
            f"Available restart iterations ({len(available)} total):\n"
            f"{np.array2string(available, threshold=15, edgeitems=7)}"
        )
        availableSet = set(available.tolist())
        while True:
            try:
                iterationIndex = int(input("Select the restart iteration: "))
            except ValueError:
                print("Please enter one of the available iteration indexes.")
                continue
            if iterationIndex in availableSet:
                break
            print("Please enter one of the available iteration indexes.")

        if restartSource.name == "Results.pik":
            return restartSource, iterationIndex
        return restartSource / f"step_{iterationIndex:06d}.pik", None


    @staticmethod
    def _materializeRestartHistory(resultsPath, restartIteration):
        """Restore grouped history entries up to the selected restart iteration."""
        with open(resultsPath, "rb") as file:
            results = pickle.load(file)

        iterationIndexes = np.asarray(results["iterIdxHistory"], dtype=int)
        selected = np.flatnonzero(iterationIndexes == restartIteration)
        if selected.size == 0:
            raise ValueError(f"No results available for iteration index {restartIteration}.")

        selected = selected[0]
        outputDirectory = Path(resultsPath).parent
        for historyIndex in range(selected + 1):
            iterationIndex = int(iterationIndexes[historyIndex])
            saveSingleIterResult(
                results["config"], results["deviceGeometryData"], results["meshData"],
                {variable: values[:, historyIndex] for variable, values in results["fluidStateHistory"].items()},
                outputDirectory, iterationIndex, results["timeHistory"][historyIndex],
            )
        pd.DataFrame(results["residualHistory"]).to_csv(outputDirectory / "residuals.csv", index=False)

        Path(resultsPath).unlink()
        return outputDirectory / f"step_{restartIteration:06d}.pik"


    def prepareRestart(self, config, restartFilePath):
        """
        Prepare a simulation that continues from a previously saved restart file.
        The geometry, mesh, fluid model and output paths are rebuilt from config;
        the fluid state (and time counter) are taken from the restart file.

        Arguments
        ---------
        config : Config or None
            Config object containing the user-specified simulation parameters.  When
            None the configuration stored inside the restart file is used.
        restartFilePath : str
            Path to the pickle restart file produced by saveSingleIterResults().

        Returns
        -------
        None, but populates all attributes needed by solve().
        """
        restartFilePath, restartIteration = self._selectRestartFile(restartFilePath)
        if restartIteration is not None:
            restartFilePath = self._materializeRestartHistory(restartFilePath, restartIteration)
        timeElapsed, fluidStateRestart, configRestart, iterationIndex, meshData = \
            self.extractRestartData(restartFilePath, restartIteration)

        # Allow the user to override the stored config by supplying a new file.
        config = config if config is not None else configRestart

        self._printWelcomeBanner(config)

        print(
            f"""Restarting simulation from file {restartFilePath} \n \
            at iteration {iterationIndex} and time elapsed {timeElapsed:.6e} s"""
        )

        deviceGeometryData = self.extractDeviceGeometricalFeatures(config)
        fluidModel         = self.instantiateFluidModel(config)

        # Fluid state comes from the restart file, not from initializeFluidStateArrays.
        fluidState         = fluidStateRestart
        expectedNodes = meshData["numMeshNodes"]
        for variable, values in fluidState.items():
            if np.ndim(values) == 1 and len(values) != expectedNodes:
                raise ValueError(
                    f"Restart mesh has {expectedNodes} nodes, but fluid state "
                    f"'{variable}' has {len(values)} values."
                )
        fluidState         = self.setBoundaryConditions(config, fluidModel, fluidState)

        # Conservative variables are derived from the fluidState variables; initialise them
        # according to the restart fluid state so that updateSolution() can operate on them.
        conservativeState  = self._conservativesFromFluidState(fluidState, fluidModel)

        # Append new iterations to the same directory as the restart file.
        resultsSubdirPath = self._prepareResultsSubdirPath(config, restartFilePath)

        # Pack everything the solver needs into attributes.
        self.config             = config
        self.meshData           = meshData
        self.deviceGeometryData = deviceGeometryData
        self.fluidModel         = fluidModel
        self.fluidState         = fluidState
        self.conservativeState  = conservativeState
        self.resultsSubdirPath  = resultsSubdirPath
        self.time               = timeElapsed
        self.iterationIndex     = iterationIndex
        self.restartFilePath    = restartFilePath

    @staticmethod
    def _printWelcomeBanner(config):
        """Print the welcome banner and basic simulation information to stdout."""
        print("\n" + "=" * 80)
        print(" " * 25 + " WELCOME TO PYSHOCKTUBE ")
        print(" " * 18 + "Fluid Dynamics Simulation for Shock Tubes")
        print("=" * 80)
        print()
        print("=" * 80)
        print(" " * 32 + "SIMULATION DATA")
        print("Fluid name:                                  %s" % config.fluidName())
        print("Fluid treatment:                             %s" % config.fluidModelType())
        if config.fluidModelType() == "ideal":
            print("Fluid cp/cv ratio [-]:                       %.6e" % config.fluidGamma())
            print("Fluid gas constant [J/kgK]:                  %.6e" % config.gasRConstant())
        print("Boundary Conditions Left:                    %s" % config.boundaryConditions()[0])
        print("Boundary Conditions Right:                   %s" % config.boundaryConditions()[1])
        print("=" * 80)


    # =========================================================================
    #  Helper functions for extraction of expansion device geometrical features
    #  and generation of the 1D mesh at which the governing equations will be solved.
    # =========================================================================

    def extractDeviceGeometricalFeatures(self, config):
        """
        Extract geometrical features of the expansion device under consideration from
        the user-specified CSV file. Depending on the expansion device under consideration
        the data extraction method differs. Please refer to the PyShockFlow input
        documentation for the required format of the expansion device geometry file,
        for each type of geometry.

        Arguments
        ---------
        config : Config
            The configuration object containing the simulation parameters.

        Returns
        -------
        Nozzle geometry:
            geometryData : dict
                A dictionary containing the extracted geometrical features.
                - deviceX : np.1darray
                    The physical distance along the nozzle.
                - deviceArea : np.1darray
                    The area of the nozzle cross-section at each point.

        Shock tube geometry:
            geometryData : dict
                A dictionary containing the extracted geometrical features.
                - deviceX : np.1darray
                    The physical length of the shock tube.
                - deviceArea : np.1darray
                    The area of the shock tube cross-section, assumed to be uniform.
                - shockTubeInterfaceLoc : float
                    The location of the interface between the high-pressure and
                    low-pressure regions.
        """
        # Extract the path to the CSV file containing the geometrical features from config.
        deviceGeometryFilePath = config.deviceGeometryFilePath()

        # Instantiate geometryData dictionary.
        deviceGeometryData = {}

        # Extract nozzle ordinates (physical distance along the nozzle) 
        deviceGeometryCSVDataFrame = pd.read_csv(deviceGeometryFilePath)
        deviceGeometryDataArray = deviceGeometryCSVDataFrame.to_numpy()

        # sort nozzleData based on x ordinate
        deviceGeometryDataArray = deviceGeometryDataArray[np.argsort(deviceGeometryDataArray[:, 0])]

        # extract x ordinate
        deviceGeometryData["deviceX"] = deviceGeometryDataArray[:, 0]

        # coordinate is either the device radius, or the local circular cross-sectional
        # area of the device. generateMesh interpolates the given one.
        deviceGeometryData["geometryColumn"] = deviceGeometryCSVDataFrame.columns[1]
        if deviceGeometryCSVDataFrame.columns[1] == "y":
            deviceGeometryData["deviceY"] = deviceGeometryDataArray[:, 1]
            if config.deviceTopology() == "planar":
                deviceGeometryData["deviceArea"] = 2 * deviceGeometryData["deviceY"]
            elif config.deviceTopology() == "axissymmetric":
                deviceGeometryData["deviceArea"] = np.pi * deviceGeometryData["deviceY"] ** 2
        elif deviceGeometryCSVDataFrame.columns[1] == "A":
            deviceGeometryData["deviceArea"] = deviceGeometryDataArray[:, 1]
            if config.deviceTopology() == "planar":
                deviceGeometryData["deviceY"] = deviceGeometryData["deviceArea"] / 2
            elif config.deviceTopology() == "axissymmetric":
                deviceGeometryData["deviceY"] = np.sqrt(deviceGeometryData["deviceArea"] / np.pi)
        # According to the shock tube input data format requirements, the second data row
        # (disregarding the header) contains the interface location.
        if config.expansionDeviceType() == "shocktube":
            deviceGeometryData["shockTubeInterfaceLoc"] = deviceGeometryDataArray[1, 0]

        # Generate some QoL information.
        deviceGeometryData["deviceLength"] = deviceGeometryData["deviceX"][-1] - deviceGeometryData["deviceX"][0]

        return deviceGeometryData


    def generateMesh(self, config, deviceGeometryData, meshScale=1):
        """
        Build the 1D mesh node positions along the shock tube. Generation is based on the
        expansion device start and end coordinates (taken from the geometry data) and the
        mesh specifications provided by the user in the configuration file. The mesh consists
        of physical domain nodes and halo nodes, at which boundary conditions will be imposed.

        If mesh refinement is enabled, the refinement zone uses a fixed number of uniformly-
        spaced nodes (numMeshNodesRef). Outside the refinement zone, spacing transitions
        linearly from dx_refined (at the refinement boundary) to dx_uniform (the spacing that
        would result from placing `numMeshNodes` points uniformly over the full domain),
        ensuring a smooth transition without an abrupt jump.

        Arguments
        ---------
        config : Config
            The configuration object containing the mesh specifications.
        deviceGeometryData : dict
            A dictionary containing the geometrical features of the expansion device.

        Returns
        -------
        meshData : dict
            A dictionary containing the generated mesh data:
            xMeshNodes: np.1darray
                The physical positions of the mesh nodes along the 1D axis, including halo nodes.
            numMeshNodes: int
                The total number of mesh nodes, including halo nodes.
            meshNodeSpacing: np.1darray
                The physical width of each mesh cell, computed as the average of the distances
                to the neighboring nodes. Halo nodes are included.
            deviceAreaAtMeshNodes: np.1darray
                The cross-sectional area of the expansion device, interpolated at the mesh node positions.
            dAreaDx: np.1darray
                The gradient of the cross-sectional area along the 1D axis, computed using central differences.
        """
        def _build_outside_section(start, end, n_points, dx_near, dx_far, direction):
            """
            Build a 1D mesh section with linearly varying spacing, transitioning smoothly
            from dx_near (at the refinement boundary) to dx_far (at the domain edge).

            Arguments
            ---------
            start, end : float
                Endpoints of this section.
            n_points : int
                Number of nodes including both endpoints.
            dx_near : float
                Spacing at the refinement boundary.
            dx_far : float
                Spacing at the domain edge.
            direction : str
                'upstream' (refinement on the right) or 'downstream' (refinement on the left).

            Returns
            -------
            coords : numpy array
                Node positions for this section.
            """
            if n_points <= 1:
                return np.array([start])

            # Spacing array runs from dx_far (domain edge) to dx_near (refinement side),
            # so the finest spacing is always adjacent to the refinement zone.
            spacings = np.linspace(dx_far, dx_near, n_points - 1)

            if direction == "upstream":
                # Refinement is on the right: build right-to-left from the refinement
                # boundary, then reverse so coords run left-to-right.
                coords = [end]
                for dx in reversed(spacings):
                    coords.append(coords[-1] - dx)
                coords = np.array(list(reversed(coords)))
            else:
                # Refinement is on the left: build left-to-right from the refinement boundary.
                coords = [start]
                for dx in spacings:
                    coords.append(coords[-1] + dx)
                coords = np.array(coords)

            # Rescale to enforce exact endpoints, correcting for floating-point drift
            # without altering the relative node distribution.
            coords = start + (coords - coords[0]) / (coords[-1] - coords[0]) * (end - start)

            return coords

        # Instantiate meshData dictionary.
        meshData = {}

        # Extract length of the expansion device computational domain and number
        # of mesh nodes the user wants to place in it.
        length       = deviceGeometryData["deviceLength"]
        numMeshNodes = config.numberOfMeshNodes()*meshScale

        # Check if mesh refinement is enabled in the configuration file.
        isMeshRefined = config.meshRefinementBool()

        if not isMeshRefined:
            xMeshNodes = np.linspace(deviceGeometryData["deviceX"][0], deviceGeometryData["deviceX"][-1], numMeshNodes)
        else:
            refinementCoords = config.refinementBoundaries()
            print("Mesh is refined between the two boundaries [m]: ", refinementCoords)

            numMeshNodesRef = config.numberOfRefMeshNodes()*meshScale
            x0_ref, x1_ref = refinementCoords

            # dx_refined: uniform spacing inside the refinement zone, used as the fine
            # anchor for the linear interpolation in the outside sections.
            dx_refined = (x1_ref - x0_ref) / numMeshNodesRef

            # dx_uniform: spacing of a hypothetical uniform mesh with `numMeshNodes` points
            # over the full domain, used as the coarse anchor for the linear interpolation.
            dx_uniform = length / (numMeshNodes - 1)

            # Build the refinement zone; endpoints are shared with the outside sections.
            xRefinement = np.linspace(x0_ref, x1_ref, numMeshNodesRef + 1)

            lengthUpstream   = x0_ref
            lengthDownstream = length - x1_ref
            lengthTotal      = lengthUpstream + lengthDownstream

            has_upstream   = lengthUpstream   > 0
            has_downstream = lengthDownstream > 0

            if has_upstream and has_downstream:
                # Split `numMeshNodes` proportionally by section length.
                n_upstream   = max(2, round(numMeshNodes * lengthUpstream   / lengthTotal))
                n_downstream = max(2, round(numMeshNodes * lengthDownstream / lengthTotal))

                xUpstream   = _build_outside_section(
                    0, x0_ref, n_upstream, dx_refined, dx_uniform, "upstream"
                )
                xDownstream = _build_outside_section(
                    x1_ref, length, n_downstream, dx_refined, dx_uniform, "downstream"
                )

                # Drop the last node of xUpstream and xRefinement to avoid duplicating
                # the shared boundary nodes at x0_ref and x1_ref.
                xMeshNodes = np.concatenate((xUpstream[:-1], xRefinement[:-1], xDownstream))

            elif has_upstream:
                # Refinement ends at the right edge of the domain.
                xUpstream = _build_outside_section(
                    0, x0_ref, max(2, numMeshNodes), dx_refined, dx_uniform, "upstream"
                )
                xMeshNodes = np.concatenate((xUpstream[:-1], xRefinement))

            elif has_downstream:
                # Refinement starts at the left edge of the domain.
                xDownstream = _build_outside_section(
                    x1_ref, length, max(2, numMeshNodes), dx_refined, dx_uniform, "downstream"
                )
                xMeshNodes = np.concatenate((xRefinement[:-1], xDownstream))

            else:
                raise ValueError(
                    "The refinement zone covers the entire domain. "
                    "Nothing is left to mesh outside it."
                )

        # Physical domain mesh is built; add halo nodes.  A halo node is placed one
        # cell-width beyond each end of the physical domain.
        xHaloLeft  = xMeshNodes[0]  - (xMeshNodes[1]  - xMeshNodes[0])
        xHaloRight = xMeshNodes[-1] + (xMeshNodes[-1] - xMeshNodes[-2])
        xMeshNodes = np.concatenate(([xHaloLeft], xMeshNodes, [xHaloRight]))

        # Save physical positions of mesh nodes in the meshData dictionary.
        meshData["xMeshNodes"] = xMeshNodes

        # interpolate y coordinate at mesh nodes
        meshData["yMeshNodes"] = np.interp(xMeshNodes, deviceGeometryData["deviceX"], deviceGeometryData["deviceY"])

        # Total number of mesh nodes (physical + 2 halo nodes).
        meshData["numMeshNodes"] = len(xMeshNodes)

        # meshNodeSpacing: the physical width of each mesh cell.  np.gradient gives
        # second-order central differences in the interior and one-sided differences
        # at the boundaries, 
        meshData["meshNodeSpacing"] = np.gradient(xMeshNodes)

        # Cross-sectional area at the mesh nodes. Between two points of a geometry file
        # with straight walls, y varies linearly, but the area of an axisymmetric device
        # quadratically. If the file gives y, the area therefore follows from the
        # interpolated y, as interpolating the area would overestimate it (up to 11x near
        # the throat of the three-point Nakagawa nozzles). np.interp keeps y and the area
        # constant outside the physical domain, which prevents spurious area gradients
        # in the halo nodes.
        if deviceGeometryData["geometryColumn"] == "y" and config.deviceTopology() == "axissymmetric":
            meshData["deviceAreaAtMeshNodes"] = np.pi * meshData["yMeshNodes"] ** 2
        else:
            meshData["deviceAreaAtMeshNodes"] = np.interp(
                xMeshNodes, deviceGeometryData["deviceX"], deviceGeometryData["deviceArea"]
            )

        # Pre-compute the area gradient along x; it appears in the quasi-1D source
        # terms and is cheaper to compute once here than every residual evaluation.
        meshData["dAreaDx"] = np.gradient(
            meshData["deviceAreaAtMeshNodes"], xMeshNodes
        )

        return meshData


    # =========================================================================
    #  Helper functions for configuration of the fluid model used for 
    #  extracting fluid thermodynamic properties. 
    # =========================================================================

    def instantiateFluidModel(self, config):
        """
        Instantiate the fluid model based on the user-specified configuration options.
        The fluid model is used to compute thermodynamic properties of the working fluid,
        such as density, pressure, temperature and energy.

        Arguments
        ---------
        config : Config
            The configuration object containing the simulation parameters.

        Returns
        -------
        fluid : FluidIdeal or FluidReal
            An instance of the fluid model class, capable of computing thermodynamic
            properties.
        """
        fluidModelType = config.fluidModelType()

        if fluidModelType == "ideal":
            gmma = config.fluidGamma()
            Rgas = config.gasRConstant()
            if config.wallFrictionModellingBool():
                mu = config.fluidViscosity() 
                return FluidIdeal(gmma, Rgas, mu)
            else:
                return FluidIdeal(gmma, Rgas)

        elif fluidModelType == "real":
            fluidName    = config.fluidName()
            fluidLibrary = config.fluidLibrary()
            return FluidReal(fluidName, fluidLibrary, config.fluidPropertyExtractionMethod(), False,
                             config.twoPhaseSoundSpeedModel(), config.triplePointClampBool())
        


    # =========================================================================
    #  Helper functions for initialization of the fluid state at the mesh nodes.
    # =========================================================================

    def initializeFluidStateArrays(self, config, deviceGeometryData, meshData, fluidModel):
        """
        Initialize fluid state arrays at the mesh nodes. The fluid state arrays comprise
        four variables of interest: density, velocity, pressure and energy.

        For nozzle geometries, INITIALIZATION in the configuration file selects the
        initial state: linear (static pressure linear between the inlet and the outlet),
        isentropic_choked (steady isentropic flow with the choked mass flow) or uniform
        (a user-specified state throughout the geometry).

        For shocktube geometries, the fluid thermodynamic state is initialized based on
        user-specified initial conditions that specify the thermodynamic state of the
        working fluid on each side of the interface. Conditions are assumed to be
        uniform on each side of the interface.

        Note: throughout the logic, it will often seem that the code assumes certain 
        information to be available, without any logic being included to ensure 
        this is actaully the case. For example, for _imposeInitialConditionsNozzleUniform
        it may seem that it is assumed that config.initialPressure() is available, 
        While it is not for _imposeInitialConditionsNozzleLinear. This is because
        the logic that ensures this iformation is available/ the logic that forces the 
        user to specify the necessary infomration is included in config.py. A good understanding
        of config.py is hence necessary to understand the inner workings of this method.

        Arguments
        ---------
        config : Config
            The configuration object containing the simulation parameters.
        meshData : dict
            Mesh data dictionary produced by generateMesh().
        fluidModel : FluidIdeal or FluidReal
            An instance of the fluid model class.

        Returns
        -------
        fluidState : dict
            A dictionary containing the fluid state variables at each mesh node:
            - Density: np.1darray
                Density at each mesh node.
            - Velocity: np.1darray
                Velocity at each mesh node.
            - Pressure: np.1darray
                Pressure at each mesh node.
            - StaticInternalEnergy: np.1darray
                Static internal energy at each mesh node.

            each mapping to a np.1darray of length meshData['numMeshNodes'].
        """
        # Instantiate fluid state dict and arrays.
        fluidState = {
            key: np.zeros(meshData["numMeshNodes"])
            for key in ("Density", "Velocity", "Pressure", 'staticInternalEnergy')
        }

        # ------------------------------------------------------------------
        # shocktube initialization
        # ------------------------------------------------------------------
        def _imposeInitialConditionsShocktube(config, deviceGeometryData, meshData, fluidModel, fluidState):
            """
            Initialize fluid state variables on either side of the interface for shocktube
            experiments.  Thermodynamic state is specified via (p, rho) if density is
            provided in the config, otherwise via (p, T).  The interface is imposed
            through a vectorised np.where on the mesh node positions.

            Arguments
            ---------
            config : Config
            fluidModel : FluidIdeal or FluidReal
            fluidState : dict (modified in-place and returned)

            Returns
            -------
            fluidState : dict
                Dictionary containing the fluid state variables at each mesh node, initialized
                according to the left and right initial conditions.
                - Density: np.1darray
                - Velocity: np.1darray
                - Pressure: np.1darray
                - StaticInternalEnergy: np.1darray
            """
            pL, pR = config.initialPressureLeft(), config.initialPressureRight()
            vL, vR = config.initialVelocityLeft(), config.initialVelocityRight()

            # Use density if provided, otherwise temperature; compute the other from
            # the specified quantity together with the pressure.
            try:
                rhoL, rhoR = config.initialDensityLeft(), config.initialDensityRight()
                TL = fluidModel.computeTemperature_p_rho(pL, rhoL)
                TR = fluidModel.computeTemperature_p_rho(pR, rhoR)
            except Exception:
                TL, TR = config.initialTemperatureLeft(), config.initialTemperatureRight()
                rhoL   = fluidModel.computeDensity_p_T(pL, TL)
                rhoR   = fluidModel.computeDensity_p_T(pR, TR)

            # Compute static internal energy from the thermodynamic state.
            eL = fluidModel.computeInternalEnergy_p_rho(pL, rhoL)
            eR = fluidModel.computeInternalEnergy_p_rho(pR, rhoR)

            # Group in dictionary to simplify the loop below.
            initialConditions = {
                "Density":  (rhoL, rhoR),
                "Velocity": (vL,   vR),
                "Pressure": (pL,   pR),
                'staticInternalEnergy':   (eL,   eR),
            }

            xInterface = deviceGeometryData["shockTubeInterfaceLoc"]
            for key, (valueL, valueR) in initialConditions.items():
                fluidState[key] = np.where(
                    meshData["xMeshNodes"] <= xInterface, valueL, valueR
                )
            print(f"Initial L/R density values [kg/m3]:     ({rhoL:.6e}, {rhoR:.6e})")
            print(f"Initial L/R velocity values [m/s]:      ({vL:.6e}, {vR:.6e})")
            print(f"Initial L/R pressure values [Pa]:       ({pL:.6e}, {pR:.6e})")
            print(f"Initial L/R temperature values [K]:     ({TL:.6e}, {TR:.6e})")
            print(f"Initial L/R energy values [J/kg]:       ({eL:.6e}, {eR:.6e})")

            return fluidState

        # ------------------------------------------------------------------
        # linear pressure nozzle initialization
        # ------------------------------------------------------------------
        def _imposeInitialConditionsNozzleLinear(config, meshData, fluidModel, fluidState):
            """
            Method reserved for nozzle flow experiments.  Following the advice of
            Cioffi et al. (2025) "A Hyperbolic One-Dimensional Model for Two-Phase
            Flows in Converging-Diverging Nozzles", the flow field is initialized in
            a linear fashion from inlet to outlet.

            Arguments
            ---------
            config : Config
            meshData : dict
            fluidModel : FluidIdeal or FluidReal
            fluidState : dict (modified in-place and returned)

            Returns
            -------
            fluidState : dict
                Dictionary containing the fluid state variables at each mesh node, initialized
                linearly from the inlet to the outlet.
                - Density: np.1darray
                - Velocity: np.1darray
                - Pressure: np.1darray
                - StaticInternalEnergy: np.1darray
            """
            inletIdx = None  # index (0 or -1) of whichever side is the inlet

            # Determine which type of total inlet variables were specified so that
            # the correct initialization can be performed further below.
            inletConditionsValues = config.inletConditionsValues()
            inletConditionsVars = _inferInletConditionVars(config, inletConditionsValues)

            # Impose boundary conditions at each edge of the domain, tracking which
            # edge is the inlet.
            for iHalo, iInternal in [(0, 1), (-1, -2)]:
                btype = config.boundaryConditions()[0 if iHalo == 0 else 1]

                if btype == "inlet":
                    # The velocity field is still zero, so the inlet halo node receives
                    # the total state: its static pressure equals the total pressure.
                    fluidState = _applyInletBC(
                        iHalo, iInternal, fluidModel, fluidState,
                        inletConditionsVars, inletConditionsValues,
                    )
                    inletIdx = iHalo

                elif btype == "outlet":
                    fluidState["Pressure"][iHalo] = config.outletConditionsValues()

                elif btype == "transparent":
                    # For transparent BCs, seed with a fraction of the inlet pressure
                    # just to get a smooth initial field; this gets overwritten later
                    # by the transparent BC call inside setBoundaryConditions().
                    fluidState["Pressure"][iHalo] = inletConditionsValues[0] / 5

            # Initialize static pressure linearly across the domain from the two edge values.
            fluidState["Pressure"] = np.interp(
                meshData["xMeshNodes"],
                [meshData["xMeshNodes"][0], meshData["xMeshNodes"][-1]],
                [fluidState["Pressure"][0],  fluidState["Pressure"][-1]],
            )

            if config.fluidModelType() == "real":
                # Initialize density and energy assuming isentropic expansion from the inlet.
                inletEntropy = fluidModel.computeEntropy_p_rho(
                    fluidState["Pressure"][inletIdx], fluidState["Density"][inletIdx]
                )
                staticEntropyField = np.full_like(fluidState["Pressure"], inletEntropy)
                fluidState["Density"] = fluidModel.computeDensity_p_s(
                    fluidState["Pressure"], staticEntropyField
                )

            if config.fluidModelType() == "ideal":
                # Initialize density assuming isentropic expansion from the inlet. 
                # for ideal fluid modelling, use the isentropic expansion equations for this. 
                fluidState["Density"] = fluidModel.computeDensityIsentropic_p1_p2_rho1(
                    fluidState["Pressure"][inletIdx], fluidState["Pressure"], fluidState["Density"][inletIdx]
                )

            # If the density field contains NaNs, the outlet pressure is likely too low
            # (e.g. because of the /10 seed for a transparent BC).  Bisect to find the
            # lowest pressure that still gives valid density, then re-initialize.
            if np.isnan(fluidState["Density"]).any():
                pressureBad  = fluidState["Pressure"][-1]
                pressureGood = fluidState["Pressure"][inletIdx]

                # Build a scalar density function necessary for bisection method.
                if config.fluidModelType() == "real":
                    # Real fluid: density from (p, s).
                    def _densityFromPressure(p_scalar):
                        return fluidModel.computeDensity_p_s(p_scalar, inletEntropy)
                elif config.fluidModelType() == "ideal":
                    # Ideal fluid: isentropic relation from inlet reference state.
                    rhoInlet = fluidState["Density"][inletIdx]
                    pInlet   = fluidState["Pressure"][inletIdx]
                    def _densityFromPressure(p_scalar):
                        return fluidModel.computeDensityIsentropic_p1_p2_rho1(
                            pInlet, p_scalar, rhoInlet
                        )

                if np.isnan(_densityFromPressure(pressureGood)):
                    raise RuntimeError(
                        "Cannot recover from NaN density field: inlet conditions also yield "
                        "NaN density (check inlet pressure / entropy / reference state)."
                    )

                for _ in range(50):  # bisection - 50 iterations is far more than enough
                    pressureMid  = 0.5 * (pressureBad + pressureGood)
                    densityMid   = _densityFromPressure(pressureMid)
                    if np.isnan(densityMid):
                        pressureBad  = pressureMid
                    else:
                        pressureGood = pressureMid

                pressureTest = pressureGood  # lowest converged pressure giving valid density

                print(
                    "Warning: The initialized density field contains NaN values. "
                    "Outlet BC is of transmissive kind; the outlet pressure imposed "
                    "(necessary for velocity initialization) was likely too low. "
                    f"Adjusting the outlet pressure to {pressureTest:.6e} Pa for initialization."
                )
                fluidState["Pressure"][-1] = pressureTest
                fluidState["Pressure"] = np.interp(
                    meshData["xMeshNodes"],
                    [meshData["xMeshNodes"][0], meshData["xMeshNodes"][-1]],
                    [fluidState["Pressure"][0],  fluidState["Pressure"][-1]],
                )

                # compute density using similar method as that used for the bisection method.
                if config.fluidModelType() == "real":
                    fluidState["Density"] = fluidModel.computeDensity_p_s(
                        fluidState["Pressure"], staticEntropyField
                    )
                elif config.fluidModelType() == "ideal":
                    fluidState["Density"] = fluidModel.computeDensityIsentropic_p1_p2_rho1(
                        fluidState["Pressure"][inletIdx], fluidState["Pressure"], rhoInlet
                    )

            fluidState['staticInternalEnergy'] = fluidModel.computeInternalEnergy_p_rho(
                fluidState["Pressure"], fluidState["Density"]
            )

            # Initialize velocity.
            # Total inlet conditions: u_i = sqrt(2*(e_t - e_s)), where e_s is
            # evaluated from the local pressure and the inlet entropy.
            if inletConditionsVars == "ptTt":
                totalTemperature = inletConditionsValues[1]
                if config.fluidModelType() == "real":
                    totalEnthalpy = fluidModel.computeEnthalpy_p_T(
                        fluidState["Pressure"][inletIdx], totalTemperature
                    )
                else:
                    totalEnthalpy = fluidModel.computeEnthalpy_T(totalTemperature)
            elif inletConditionsVars == "ptQ":
                if config.fluidModelType() == "real":
                    totalPressure, staticQuality = inletConditionsValues[:2]
                    staticEntropy = fluidModel.computeEntropy_p_Q(fluidState["Pressure"][inletIdx], staticQuality)
                    totalEnthalpy = fluidModel.computeEnthalpy_p_s(totalPressure, staticEntropy)
                else:
                    raise NotImplementedError(
                        "Total inlet conditions specified via (pt, Qt) are not supported "
                        "for ideal fluid models."
                    )

            # compute the total enthalpy variation along the device
            totalEnthalpyField = np.full_like(fluidState["Pressure"], totalEnthalpy)

            # compute the static enthalpy variation along the device
            if config.fluidModelType() == "real":
                # assuming isentropic expansion; requires extrapolation of inlet entropy
                # in case of real gas model which has been computed before
                staticEnthalpyField = fluidModel.computeEnthalpy_p_s(
                    fluidState["Pressure"], staticEntropyField
                )
                # one could also use the method below. The isentropic assumption
                # was made when the static density was computed thorughout the flow
                # domain. However, the code can be left as-is :)
            if config.fluidModelType() == "ideal":
                # under ideal gas assumptions the enthlapy is computed from the
                # temperature only:
                staticEnthalpyField = fluidState["staticInternalEnergy"] + \
                    fluidState["Pressure"] / fluidState["Density"]

            massFlowDirection = _inferInitialMassFlowDirection(config)
            fluidState["Velocity"] = massFlowDirection * np.sqrt(
                2 * (totalEnthalpyField - staticEnthalpyField)
            )
            return fluidState

        # ------------------------------------------------------------------
        # isentropic choked nozzle initialization
        # ------------------------------------------------------------------
        def _imposeInitialConditionsNozzleIsentropicChoked(config, meshData, fluidModel, fluidState):
            """
            Initialize the nozzle with the steady isentropic flow that carries the choked
            mass flow, such that rho*u*A is the same at every node.

            On the isentrope of the inlet total state (s0, h0), the mass flux is
            G(p) = rho(p, s0) * sqrt(2 (h0 - h(p, s0))). It vanishes at the total pressure
            and at low pressure; at its maximum G*, dG/dp = 0 gives u^2 = (dp/drho)_s, the
            sound speed of the equation of state, so the choked mass flow is G* times the
            throat area. Every node gets the pressure at which G(p) = mdot / A: the subsonic
            root upstream of the throat and the supersonic root downstream. With an outlet,
            the subsonic root is used downstream as well, so that the outlet starts subsonic
            and imposes its pressure; a supersonic outlet would ignore it. If an outlet
            pressure above the throat pressure p* allows a smaller mass flow, G(p_out) * A_out,
            the flow is not choked. For a (pt, Q) inlet, the isentrope
            through (pt, Q) is used.

            Arguments
            ---------
            config : Config
            meshData : dict
            fluidModel : FluidReal
            fluidState : dict (modified in-place and returned)

            Returns
            -------
            fluidState : dict
            """
            bcs = config.boundaryConditions()
            iInlet, iInternal = (0, 1) if bcs[0] == "inlet" else (-1, -2)

            # With the velocity still zero, the inlet halo node receives the inlet total state.
            inletConditionsValues = config.inletConditionsValues()
            fluidState = _applyInletBC(
                iInlet, iInternal, fluidModel, fluidState,
                _inferInletConditionVars(config, inletConditionsValues), inletConditionsValues,
            )
            p0, rho0 = fluidState["Pressure"][iInlet], fluidState["Density"][iInlet]
            s0 = fluidModel.computeEntropy_p_rho(p0, rho0)
            h0 = fluidModel.computeEnthalpy_p_rho(p0, rho0)

            # Mass flux on the isentrope, from the total pressure down to 1e-3 of it. Pressures
            # without a valid state (e.g. below the triple point) are left out.
            pTable = np.geomspace(p0, 1e-3 * p0, 2000)
            sTable = np.full_like(pTable, s0)
            hTable = fluidModel.computeEnthalpy_p_s(pTable, sTable)
            GTable = fluidModel.computeDensity_p_s(pTable, sTable) * np.sqrt(np.maximum(2 * (h0 - hTable), 0))
            valid = np.isfinite(GTable)
            pTable, GTable = pTable[valid], GTable[valid]
            kStar = np.argmax(GTable)

            area = meshData["deviceAreaAtMeshNodes"]
            iThroat = np.argmin(area[1:-1]) + 1
            massFlow, choked = GTable[kStar] * area[iThroat], True
            if "outlet" in bcs:
                pOut, iOut = config.outletConditionsValues(), (-1 if iInlet == 0 else 0)
                if pOut > pTable[kStar]:
                    GOut = np.interp(pOut, pTable[kStar::-1], GTable[kStar::-1])
                    if GOut * area[iOut] < massFlow:
                        massFlow, choked = GOut * area[iOut], False

            # Pressure at which G(p) = mdot / A on each branch. The pressure table decreases,
            # so G increases on the subsonic branch and decreases on the supersonic one;
            # np.maximum.accumulate removes noise that would break the monotonicity np.interp
            # needs. G^2 is interpolated instead of G, since it is linear in p - p0 near the
            # total pressure, where the converging part of a nozzle with a large contraction lies.
            G2, G2Table = (massFlow / area) ** 2, GTable ** 2
            pSubsonic = np.interp(G2, np.maximum.accumulate(G2Table[:kStar + 1]), pTable[:kStar + 1])
            pSupersonic = np.interp(G2, np.maximum.accumulate(G2Table[kStar:][::-1]), pTable[kStar:][::-1])
            nodes = np.arange(area.size)
            downstream = nodes > iThroat if iInlet == 0 else nodes < iThroat
            fluidState["Pressure"] = np.where(choked & downstream & ("outlet" not in bcs), pSupersonic, pSubsonic)
            if choked and np.any(fluidState["Pressure"] <= pTable[-1]):
                print(f"Note: the isentrope has no valid state below {pTable[-1]:.6e} Pa; the nodes that "
                      f"would expand further are initialized at this pressure.")

            # The velocity follows from the mass flow, so that rho*u*A is the same at every node,
            # also where the pressure is limited by the table.
            fluidState["Density"] = fluidModel.computeDensity_p_s(
                fluidState["Pressure"], np.full_like(fluidState["Pressure"], s0)
            )
            fluidState["Velocity"] = _inferInitialMassFlowDirection(config) * massFlow / (fluidState["Density"] * area)
            fluidState["staticInternalEnergy"] = fluidModel.computeInternalEnergy_p_rho(
                fluidState["Pressure"], fluidState["Density"]
            )

            print(f"Isentropic initial mass flow [kg/s]: {massFlow:.6e} ({'choked' if choked else 'subsonic'}), "
                  f"throat pressure p* [Pa]: {pTable[kStar]:.6e}")
            return fluidState

        # ------------------------------------------------------------------
        # uniform thdy quantities nozzle initialization
        # ------------------------------------------------------------------
        def _imposeInitialConditionsNozzleUniform(config, fluidModel, fluidState):
            """
            Initialize fluid state variables uniformly across the nozzle domain from
            user-specified values in the configuration file.  Supports two specification
            modes:
            - (pressure, density, velocity)
            - (pressure, temperature, velocity)
            The internal energy is derived from whichever pair is provided.

            Arguments
            ---------
            config : Config
            fluidModel : FluidIdeal or FluidReal
            fluidState : dict  (modified in-place and returned)

            Returns
            -------
            fluidState : dict
                Dictionary containing the fluid state variables at each mesh node, initialized
                uniformly from the user-specified values.
                - Density: np.1darray
                - Velocity: np.1darray
                - Pressure: np.1darray
                - StaticInternalEnergy: np.1darray
            """
            p = config.initialPressure()
            v = config.initialVelocity()

            try:
                rho = config.initialDensity()
                T   = fluidModel.computeTemperature_p_rho(p, rho)
            except Exception:
                T   = config.initialTemperature()
                rho = fluidModel.computeDensity_p_T(p, T)

            e = fluidModel.computeInternalEnergy_p_rho(p, rho)

            for key, value in zip(
                ("Density", "Velocity", "Pressure", 'staticInternalEnergy'),
                (rho,       v,          p,           e),
            ):
                fluidState[key][:] = value

            print(f"Uniform initial density    [kg/m3]: {rho:.6e}")
            print(f"Uniform initial velocity   [m/s]:   {v:.6e}")
            print(f"Uniform initial pressure   [Pa]:    {p:.6e}")
            print(f"Uniform initial temperature [K]:    {T:.6e}")
            print(f"Uniform initial energy     [J/kg]:  {e:.6e}")

            return fluidState

        # ------------------------------------------------------------------
        # Dispatch to the correct initialization helper.
        # ------------------------------------------------------------------
        deviceType = config.expansionDeviceType()

        if deviceType == "shocktube":
            fluidState = _imposeInitialConditionsShocktube(config, deviceGeometryData, meshData, fluidModel, fluidState)

        elif deviceType == "nozzle":
            # config.py ensures that linear and isentropic_choked have an inlet, and that
            # uniform has a fully specified initial state.
            initialization = config.nozzleInitialization()
            if initialization == "linear":
                fluidState = _imposeInitialConditionsNozzleLinear(
                    config, meshData, fluidModel, fluidState
                )
            elif initialization == "isentropic_choked":
                fluidState = _imposeInitialConditionsNozzleIsentropicChoked(
                    config, meshData, fluidModel, fluidState
                )
            else:
                fluidState = _imposeInitialConditionsNozzleUniform(
                    config, fluidModel, fluidState
                )

        return fluidState


    # =========================================================================
    #  Helper functions for imposing boundary conditions on the fluid state arrays.
    # =========================================================================

    def setBoundaryConditions(self, config, fluidModel, fluidState):
        """
        Evaluate and impose boundary conditions on the halo nodes of the fluid state
        arrays.  Implementation follows the ghost-node method described in Toro,
        "Riemann Solvers and Numerical Methods for Fluid Dynamics", 3rd ed., §6.3.3.

        Each halo node (index 0 for the left boundary, index -1 for the right boundary)
        is filled according to the boundary condition type specified in the configuration
        file.  The specific fill value depends on the type:

        - reflective   : mirror the neighbouring interior node, negating velocity.
        - transparent  : copy the neighbouring interior node unchanged (zero-gradient).
        - periodic     : copy from the opposite end of the physical domain.
        - inlet        : compute from total inlet conditions.
        - outlet       : impose a fixed back-pressure; fall back to transparent if supersonic.

        Arguments
        ---------
        config : Config
            The configuration object containing the boundary condition types and values.
        fluidModel : FluidIdeal or FluidReal
            An instance of the fluid model class, used for thermodynamic lookups.
        fluidState : dict
            The current fluid state (fluid state variables).  Modified in-place and
            returned so the calling code can keep a clean data-flow style.

        Returns
        -------
        fluidState : dict
            The fluid state dict with halo nodes updated according to the BCs.
            - Density: np.1darray
            - Velocity: np.1darray
            - Pressure: np.1darray
            - StaticInternalEnergy: np.1darray
        """
        bcLeft, bcRight = [bc for bc in config.boundaryConditions()]

        # Apply left boundary condition.
        if bcLeft == "reflective":
            fluidState = _applyReflectiveBC("left", fluidState)
        elif bcLeft == "transparent":
            fluidState = _applyTransparentBC("left", fluidState)
        elif bcLeft == "periodic":
            fluidState = _applyPeriodicBC("left", fluidState)
        elif bcLeft == "inlet":
            inletConditionsValues = config.inletConditionsValues()
            inletConditionsVars = _inferInletConditionVars(config, inletConditionsValues)
            fluidState = _applyInletBC(
                0, 1, fluidModel, fluidState, inletConditionsVars, inletConditionsValues,
            )
        elif bcLeft == "outlet":
            fluidState = _applyOutletBC("left", 0, 1, config, fluidModel, fluidState)

        # Apply right boundary condition.
        if bcRight == "reflective":
            fluidState = _applyReflectiveBC("right", fluidState)
        elif bcRight == "transparent":
            fluidState = _applyTransparentBC("right", fluidState)
        elif bcRight == "periodic":
            fluidState = _applyPeriodicBC("right", fluidState)
        elif bcRight == "inlet":
            inletConditionsValues = config.inletConditionsValues()
            inletConditionsVars = _inferInletConditionVars(config, inletConditionsValues)
            fluidState = _applyInletBC(
                -1, -2, fluidModel, fluidState, inletConditionsVars, inletConditionsValues,
            )
        elif bcRight == "outlet":
            fluidState = _applyOutletBC("right", -1, -2, config, fluidModel, fluidState)

        return fluidState


    # =========================================================================
    #  Restart I/O
    # =========================================================================

    @staticmethod
    def extractRestartData(restartFilePath, restartIteration=None):
        """
        Extract restart data from a previously saved simulation step.  The output
        pickle file produced by assembleSingleIterResults() doubles as the restart file.

        Arguments
        ---------
        restartFilePath : str
            Path to the pickle restart file.

        Returns
        -------
        timeElapsed : float
            Physical time elapsed at the saved step.
        fluidStateRestart : dict
            Fluid state variable arrays at the saved step.
        configRestart : Config
            Configuration object stored alongside the results.
        iterationIndex : int
            Iteration counter at the saved step.
        """
        if Path(restartFilePath).name == "Results.pik":
            with open(restartFilePath, "rb") as fh:
                restartData = pickle.load(fh)
        else:
            restartData = loadSingleIterResult(restartFilePath)

        configRestart      = restartData["config"]
        if "time" in restartData:
            timeElapsed = restartData["time"]
            fluidStateRestart = restartData["fluidState"]
            iterationIndex = restartData["iterIdx"]
        else:
            iterationIndexes = np.asarray(restartData["iterIdxHistory"], dtype=int)
            selectedIndex = -1 if restartIteration is None else np.where(
                iterationIndexes == restartIteration
            )[0][0]
            timeElapsed = restartData["timeHistory"][selectedIndex]
            fluidStateRestart = {
                variable: values[:, selectedIndex]
                for variable, values in restartData["fluidStateHistory"].items()
            }
            iterationIndex = iterationIndexes[selectedIndex]
        meshData = restartData["meshData"]

        return timeElapsed, fluidStateRestart, configRestart, iterationIndex, meshData


    # =========================================================================
    #  Output paths
    # =========================================================================

    @staticmethod
    def _prepareResultsSubdirPath(config, restartFilePath):
        """
        Prepare and return the subdirectory path for in which to store simulation results.
        The user specifies the name of the subdirectory in the configuration file.
        When the solve() method is executed for a clean start, a "Results" directory 
        will automatically be created in the working directory in which the solve() 
        method is executed, and the results of solve() will be written into a 
        subdirectory of "Results", with the name of said subdirectory being that 
        specified in the configuration file. If overwrite is disabled and the
        directory already exists, a counter suffix is appended until a unique name
        is found.

        This method only serves to prepare the output directory path, but not yet
        to create or overwrite existing result directories. This will be done in the 
        solve() method.

        Arguments
        ---------
        config : Config
            The configuration object.
        meshData : dict
            Used only to read the node count for the directory name.
        restartFilePath : str or None
            Path to the restart file, or None for a clean start.

        Returns
        -------
        resultsSubdirPath : Path
            The (created) directory in which the results will be written.
        """
        if restartFilePath is not None:
            # Append new iteration files to the same folder as the restart file.
            return Path(restartFilePath).parent

        # we impose the parent dir to be called "Results"
        resultsSubdirPardirName = Path("Results")
        resultsSubdirPardirName.mkdir(parents=True, exist_ok=True)
        resultsSubdirPath = resultsSubdirPardirName / config.resultsSubdirectoryName()

        if not config.overwriteResults():
            counter = 1
            candidate = resultsSubdirPath
            while candidate.exists():
                candidate = resultsSubdirPardirName / f"{config.resultsSubdirectoryName()}_{counter}"
                counter += 1
            resultsSubdirPath = candidate

        return resultsSubdirPath


    # =========================================================================
    # conservative <-> fluid state conversion
    # =========================================================================

    @staticmethod
    def _conservativesFromFluidState(fluidState, fluidModel):
        """
        Compute conservative variables from the fluid state and return them as a
        dictionary with keys 'u1', 'u2', 'u3'. Wrapper function to make pre-processing
        code more compact.

        Arguments
        ---------
        fluidState : dict
            Current fluid state variable arrays.
        fluidModel : FluidIdeal or FluidReal

        Returns
        -------
        conservativeState : dict
        """
        # only the conservatives at the boundary must be computed, since the 
        # interior node conservative states are a direct result from numerical
        # integration of the governing equations.  

        u1, u2, u3 = getConservativesFromFluidState(
            fluidState["Density"],
            fluidState["Velocity"],
            fluidState["Pressure"],
            fluidModel,
        )
        return {"u1": u1, "u2": u2, "u3": u3}


    # =========================================================================
    #  Solver
    # =========================================================================
    def solve(self):
        """
        Advance the simulation in time using an explicit forward-Euler scheme.

        The numerical flux at each cell interface is computed using the scheme
        specified in the configuration file ('godunov', 'roe', 'roe_arabi', or
        'roe_vinokur').  Optional MUSCL reconstruction with a flux limiter can be
        activated to achieve second-order spatial accuracy.

        The loop runs until the physical time reaches timeMax, or until the solution
        has converged (all fluid state variables change by less than 1e-5 over 20
        consecutive iterations), in which case the timestep is advanced to timeMax
        in one shot to finalise the run.

        Returns
        -------
        None, but writes result files to self.resultsSubdirPath at intervals specified
        by writeInterval in the configuration file.
        """
        # Unpack all instance attributes.
        config              = self.config
        deviceGeometryData  = self.deviceGeometryData
        meshData            = self.meshData
        fluidModel          = self.fluidModel
        fluidState          = self.fluidState
        conservativeState   = self.conservativeState
        time                = self.time
        iterationIndex      = self.iterationIndex
        resultsSubdirPath   = self.resultsSubdirPath
        restartFilePath     = self.restartFilePath

        # Read solver settings from config.
        entropyFixActiveBool    = config.entropyFixActiveBool()
        if entropyFixActiveBool:
            entropyFixCoefficient = config.entropyFixCoefficient()
        else:
            entropyFixCoefficient = None
        advectionScheme       = config.numericalScheme()
        musclActiveBool       = config.MUSCLReconstructionBool()
        writeInterval         = config.writeInterval()
        printResiduals        = config.printInfoResidualsBool()
        timeMax               = config.maxTime()
        cflMax                = config.CFLMax()
        expansionDeviceType   = config.expansionDeviceType()
        timeSteppingMethod    = config.timeSteppingMethod()
        fluidModelType        = config.fluidModelType()
        fluidLibrary          = config.fluidLibrary() if fluidModelType == "real" else None
        if musclActiveBool:
            limiter = config.MUSCLReconstructionFluxLimiter()
        else:
            limiter = None    

        print()
        print("=" * 80)
        print(" " * 33 + "START SOLVER")
        print("Numerical flux method: %s"  % advectionScheme)
        print("MUSCL reconstruction:  %s"  % musclActiveBool)
        print("Entropy fix active:    %s"  % entropyFixActiveBool)
        if fluidModelType == "real":
            print("Real Gas model, library: %s" % fluidLibrary)
        else:
            print("Ideal Gas model")
        if entropyFixActiveBool:
            print("Entropy fix coefficient: %s" % entropyFixCoefficient)
        print("=" * 80)
        print()

        # prepare output directory
        self.prepareOutputDirectory(config, resultsSubdirPath, restartFilePath, iterationIndex)

        if config.meshSequencingBool():
            sequencingVars = ("Density", "Velocity", "Pressure")
            sequencingLevel = int(meshData.get("sequencingLevel", 0))
            if restartFilePath is not None and "sequencingLevel" not in meshData and not config.meshRefinementBool():
                baseNodes = config.numberOfMeshNodes()
                refinedNodes = meshData["numMeshNodes"] - 2
                levelEstimate = refinedNodes / baseNodes
                if levelEstimate >= 1 and np.isclose(levelEstimate, 2 ** round(np.log2(levelEstimate))):
                    sequencingLevel = round(np.log2(levelEstimate))
            meshData["sequencingLevel"] = sequencingLevel
            if restartFilePath is not None:
                sequencingPrev = (
                    meshData["xMeshNodes"].copy(),
                    {v: fluidState[v].copy() for v in sequencingVars},
                )
            else:
                sequencingPrev = None

        # Save the initial state (iteration 0, t = 0) for a clean start; a restart
        # already has its initial file so we skip this.
        if time == 0.0 and restartFilePath is None:
            saveSingleIterResult(
                config, deviceGeometryData, meshData, fluidState, resultsSubdirPath, 0, 0.0
            )

        # Keep a copy of the previous step's fluid state variables for the convergence check.
        fluidStateOld   = copy.deepcopy(fluidState)
        convergenceHist = []
        convergedSimulation = False

        # -----------------------------------------
        # Iterative solution of governing equations
        # -----------------------------------------
        while time < timeMax:
            iterationIndex += 1
            # compute more fluid states that are re-used throughout a single iteration
            # the two-phase mask is computed once per iteration and reused by the sound
            # speed, the viscosity and the Roe-Arabi scheme (always False for an ideal fluid).
            fluidState["twoPhaseMask"] = fluidModel.computeTwoPhaseMask_p_rho(
                fluidState["Pressure"], fluidState["Density"]
            )
            fluidState["soundSpeed"] = fluidModel.computeSoundSpeed_p_rho(
                fluidState["Pressure"], fluidState["Density"], fluidState["twoPhaseMask"]
            )

            # Compute the CFL-limited timestep and clip it so we land exactly on timeMax.
            # Local stepping advances each cell with its own CFL-limited time.
            dt      = computeTimeStep(fluidState, meshData, cflMax, timeSteppingMethod)
            dt      = np.minimum(dt, timeMax - time)
            timeStep = np.min(dt)
            newTime = time + timeStep
            # Compute residuals (finite-volume right-hand side).
            residuals = computeResiduals(
                config, meshData, fluidState, 
                fluidModel, dt,advectionScheme, musclActiveBool, 
                limiter, entropyFixActiveBool, entropyFixCoefficient,
                expansionDeviceType
            )
            
            # Update conservative variables with the residuals, then recover fluid state variables.
            conservativeState, fluidState = updateSolution(
                conservativeState, fluidState, residuals, fluidModel
            )

            # Save the residual norm of each conservation equation, then print progress: the
            # RMS over the interior nodes of the rate of change dU/dt (the increment / dt).
            residualNorms = np.sqrt(np.mean((residuals / np.reshape(dt, (-1, 1))) ** 2, axis=0))
            with open(resultsSubdirPath / "residuals.csv", "a") as file:
                file.write(f"{iterationIndex},{residualNorms[0]:.10e},{residualNorms[1]:.10e},{residualNorms[2]:.10e}\n")
            if printResiduals:
                _printInfoResiduals(iterationIndex, newTime, timeMax, residualNorms)
            else:
                print(
                    f"Iteration: {iterationIndex}, "
                    f"Progress in Time {(newTime / timeMax * 100):.3f} %"
                )

            # Check for NaNs / Infs and abort with a diagnostic if found.
            diverged = checkSimulationStatus(fluidState, meshData, fluidModel, dt)
            if diverged:
                # save diverged step for analysis
                saveSingleIterResult(
                    config, deviceGeometryData, meshData, fluidState, resultsSubdirPath, iterationIndex, newTime
                )
                # exit the simulation
                sys.exit("Simulation diverged. Check the output files for the last step for diagnostics.")

            # Re-impose boundary conditions on the halo nodes.
            fluidState = self.setBoundaryConditions(config, fluidModel, fluidState)            

            # ------------------------------------------------------------------
            # Convergence check: if all fluid state variables have changed by less
            # than convergenceTolerance (relative) for 20 consecutive iterations,
            # jump straight to timeMax to finalise the run.
            # ------------------------------------------------------------------
            if expansionDeviceType == "nozzle":
                # if inletBC, percentage of meshondes next to inletBC to ignore for convergence check
                percentageInletBC = 0
                nInletBCNodes = int(percentageInletBC / 100 * meshData["numMeshNodes"])
                if config.boundaryConditions()[0] == "inlet":
                    sliceToCheck = slice(nInletBCNodes, None)
                elif config.boundaryConditions()[1] == "inlet":
                    sliceToCheck = slice(None, -nInletBCNodes)
                else:
                    sliceToCheck = slice(None)  # check all nodes if no inlet BC is present

                # early stopping upon convergence of the fluid state for nozzle geometries. 
                converged = all(
                    np.max(
                        np.abs(fluidState[var][sliceToCheck] - fluidStateOld[var][sliceToCheck])
                        / (np.max(np.abs(fluidStateOld[var][sliceToCheck])) + 1e-300)
                    ) < config.convergenceTolerance()
                    for var in ("Density", "Velocity", "Pressure", 'staticInternalEnergy')
                )
                
                convergenceHist = convergenceHist + [True] if converged else []
                if len(convergenceHist) >= config.convergencePatience():
                    if not config.meshSequencingBool():
                        newTime = timeMax
                        convergedSimulation = True
                    else:
                        xOld = meshData["xMeshNodes"]
                        if sequencingPrev is not None:
                            # Change relative to the previous (coarser) converged solution.
                            relDiff = max(
                                relativeMeshChange(
                                    xOld, fluidState[v], sequencingPrev[0], sequencingPrev[1][v],
                                    config.toleranceCalculationMethod(),
                                )
                                for v in sequencingVars
                            )
                            print(f"Mesh sequencing: {meshData['numMeshNodes']} nodes, change vs previous mesh: {relDiff:.3e}")
                            if relDiff < config.relativeMeshSequencingTolerance():
                                newTime = timeMax
                                convergedSimulation = True

                        if not convergedSimulation:
                            # Keep the converged coarse state, then bump the index so the
                            # new mesh's files cannot overwrite it.
                            saveSingleIterResult(
                                config, deviceGeometryData, meshData, fluidState,
                                resultsSubdirPath, iterationIndex, newTime
                            )
                            iterationIndex += 1
                            sequencingPrev = (xOld, {v: fluidState[v].copy() for v in sequencingVars})

                            sequencingLevel += 1
                            meshData = self.generateMesh(config, deviceGeometryData, 2 ** sequencingLevel)
                            meshData["sequencingLevel"] = sequencingLevel
                            fluidState = {v: np.interp(meshData["xMeshNodes"], *sequencingPrev[:1], sequencingPrev[1][v])
                                            for v in sequencingVars}
                            fluidState["staticInternalEnergy"] = fluidModel.computeInternalEnergy_p_rho(
                                fluidState["Pressure"], fluidState["Density"]
                            )
                            fluidState = self.setBoundaryConditions(config, fluidModel, fluidState)
                            conservativeState = self._conservativesFromFluidState(fluidState, fluidModel)
                            convergenceHist = []
                            print(f"Mesh sequencing: refining mesh to {meshData['numMeshNodes']} nodes, restarting from interpolated state")

            # Periodic file output.
            if iterationIndex % writeInterval == 0:
                saveSingleIterResult(
                    config, deviceGeometryData, meshData, fluidState, resultsSubdirPath, iterationIndex, time
                )

            # Advance physical time.
            time          = newTime
            fluidStateOld = copy.deepcopy(fluidState)
            self.meshData = meshData

            

        # if nozzle simulation ended without converging due to time limit exceeding, inform the user
        # about this with a fair warning, suggesting to increase the time limit.
        if not convergedSimulation and expansionDeviceType == "nozzle":
            print("=" * 80)
            print("Warning: The simulation ended due to reaching the maximum time limit without convergence.")
            print("Consider increasing the maximum simulation time in the configuration file.")
            print("=" * 80)

        # Save the final state regardless of whether writeInterval aligns with it.
        saveSingleIterResult(
            config, deviceGeometryData, meshData, fluidState, resultsSubdirPath, iterationIndex, time
        )

        # Update Driver attributes so the object reflects the final simulation state.
        self.fluidState        = fluidState
        self.conservativeState = conservativeState
        self.time              = time
        self.iterationIndex    = iterationIndex

        print(" " * 34 + "END SOLVER")
        print("=" * 80)
        print(" " * 25 + "FINAL ASSEMBLY OF THE RESULTS")

        # assemble all singleIterResults into a single dictionary. File saving is 
        # performed separately due to reasons explained in the assembleResultHistory() docstring.
        singleIterResultsHistory = self.assembleResultHistory(resultsSubdirPath)
        print("Replacing all individual files with a single pickle (this could take a while) ...")
        shutil.rmtree(resultsSubdirPath)
        os.makedirs(resultsSubdirPath, exist_ok=True)
        with open(resultsSubdirPath / 'Results.pik', 'wb') as file:
            pickle.dump(singleIterResultsHistory, file)
        print(f"Regrouped all the times in a single file: {resultsSubdirPath / 'Results.pik'}")

        
        print(" " * 34 + "END ASSEMBLER")
        print("=" * 80)


# =============================================================================
#  Additional helper functions
# =============================================================================
    def prepareOutputDirectory(self, config, resultsSubdirPath, restartFilePath, iterationIndex):
        """
        Four possible scenario's:
        1) Clean start, overwriteResults = True: remove existing resultsSubdirPath 
           if it exists, then create a new empty directory.
        2) Clean start, overwriteResults = False: create resultsSubdirPath 
        3) Restart, resultsSubdirPath does not exist: create resultsSubdirPath, 
           then copy over all files from the restart file's directory to the new 
           output directory, but only the iteridx%write_interval == 0 files, to 
           comply with the new config file's write frequency desires.
        4) Restart, resultsSubdirPath exists: remove any file with higher step 
           number than restartfile, and keep the rest. Then check if output before 
           restart iter idx is already present in the new directory. If not, copy 
           over the iteridx%write_interval == 0 files  from the restart file's
           directory to the new output directory, to comply with the new config
           file's write frequency desires.
        In all four, residuals.csv is prepared, to which every iteration appends its residuals:
        empty for a clean start, and for a restart the rows of the restart file's folder up to
        the restart iteration.

        Arguments
        ---------
        config : Config
            The configuration object.
        resultsSubdirPath : Path
            The (created) directory in which the results will be written.
        restartFilePath : str or None
            Path to the restart file, or None for a clean start.
        iterationIndex : int
            The iteration index at which the simulation is starting (0 for a clean start).

        Returns
        -------
        None, but creates or modifies the resultsSubdirPath according to the scenario.
        """
        # generate results directory according to user specifications. 
        if config.overwriteResults() and self.time == 0.0:
            # remove subdirectory with name = resultsSubdirectoryName if it 
            # exists within the directory where the solve() method is executed, 
            # and if it is a directory. Then instantiate a new empty directory 
            # with the same name.
            if resultsSubdirPath.exists() and resultsSubdirPath.is_dir():
                # refuse to remove the folder of a simulation that is still running
                residualsPath = resultsSubdirPath / "residuals.csv"
                if residualsPath.exists() and (age := wallTime() - residualsPath.stat().st_mtime) < 5:
                    raise RuntimeError(
                        f"A simulation was detected to be running in {resultsSubdirPath}: it wrote its "
                        f"residuals {age:.1f} s ago. Only simulations that stopped writing residuals at "
                        f"least 5 s ago can be overwritten, also with OVERWRITE_RESULTS = True. Change "
                        f"RESULTS_SUBDIRECTORY_NAME or stop the running simulation."
                    )
                shutil.rmtree(resultsSubdirPath)
            resultsSubdirPath.mkdir(parents=True, exist_ok=True)
        elif self.time == 0.0:
            # create resultsSubdirPath
            resultsSubdirPath.mkdir(parents=True, exist_ok=True)
        elif self.time > 0.0 and not resultsSubdirPath.exists():
            # restart case: resultsSubdirPath already exists, but
            # config file points the sim results to go to a new
            # directory. 
            resultsSubdirPath.mkdir(parents=True, exist_ok=True)
            # resultsSubdirPath can not exist due to new config file
            # pointing to a new output directory. In that case, copy over
            # every file from the restart file's directory to the new output directory,
            # but only the iteridx%write_interval == 0 files, to comply with the 
            # new config file's write frequency desires.
            writeInterval = config.writeInterval()
            restartFilePath = Path(restartFilePath)
            restartFileIterIdx = iterationIndex
            for file in restartFilePath.parent.glob(f"step_*.pik"):
                baseName = file.stem
                if int(str(baseName).split("_")[-1]) <= int(restartFileIterIdx) and int(str(baseName).split("_")[-1]) % writeInterval == 0:
                    try:
                        shutil.copy(file, resultsSubdirPath)
                    except shutil.SameFileError:
                        # If the source and destination are the same file, skip copying.
                        pass
            # The step files need the model and mesh files they refer to.
            for file in [restartFilePath.parent / "model.pik", *restartFilePath.parent.glob("mesh_*.pik")]:
                shutil.copy(file, resultsSubdirPath)
        elif self.time > 0.0 and resultsSubdirPath.exists():
            # restart case: resultsSubdirPath already exists, and
            # config file points the sim results to go to the same
            # directory. Remove any file with higher step number than 
            # restartfile, and keep the rest.
            for file in resultsSubdirPath.glob(f"step_*.pik"):
                baseName = file.stem
                if int(str(baseName).split("_")[-1]) > int(iterationIndex):
                    file.unlink()
            # Check if output before restart iter idx is already present 
            # in the new directory. If not, copy over every file from the 
            # restart file's directory to the new output directory,
            # but only the iteridx%write_interval == 0 files, to comply 
            # with the new config file's write frequency desires.
            writeInterval = config.writeInterval()
            restartFilePath = Path(restartFilePath)
            restartFileIterIdx = iterationIndex
            for file in restartFilePath.parent.glob(f"step_*.pik"):
                baseName = file.stem
                if int(str(baseName).split("_")[-1]) <= int(restartFileIterIdx) and int(str(baseName).split("_")[-1]) % writeInterval == 0:
                    try:
                        shutil.copy(file, resultsSubdirPath)
                    except shutil.SameFileError:
                        # If the source and destination are the same file, skip copying.
                        pass
            # The step files need the model and mesh files they refer to.
            for file in [restartFilePath.parent / "model.pik", *restartFilePath.parent.glob("mesh_*.pik")]:
                try:
                    shutil.copy(file, resultsSubdirPath)
                except shutil.SameFileError:
                    pass

        # Every iteration appends its residuals to residuals.csv: a clean start begins a new
        # file, a restart continues the file of the restart up to the restart iteration.
        residualsPath = resultsSubdirPath / "residuals.csv"
        if self.time == 0.0:
            residualsPath.write_text("iterIdx,Mass,Momentum,Energy\n")
        else:
            residuals = pd.read_csv(Path(restartFilePath).parent / "residuals.csv")
            residuals[residuals["iterIdx"] <= iterationIndex].to_csv(residualsPath, index=False)


    @staticmethod
    def assembleResultHistory(ResultsSubdirPath, verbose=True, iterIdxRange=None):
        """
        At every iteration of the solver logic, information of interest is generated. 
        This information is of interest for simulation restart, or post-processing purposes.
        At the end of the simulation, all the information of interest is regrouped in a single file,
        to avoid having a large number of files in the results folder. This method groups all
        data generated during simulation in a single dictionary, and returns said dictionary. 
        Saving of the data will be done separately in the solve() method, such that this method
        can be used during post-processing steps to group simulation results of unfinished simulation
        steps as well, since otherwise different logical processes must be launched for unfinished (
        bunch of step.pik files) or finished (one big results.pik file) simulations. This makes 
        The post-processing most intuitive at small cost to intuition in the Driver logic imo. 
        Infomration in the grouped file:
        1) config: the configuration for which the governing equations were solved. 
        2) deviceGeometryData: the geometry of the expansion device through which the governing
           equations were solved.
        3) meshData: the mesh data for which the governing equations were solved.
        4) fluidStateHistory: the history of the fluid state variables at every simulation iteration.
        5) timeHistory: the history of the physical time at every simulation iteration.
        6) sequencingSnapshots: the last saved state on every mesh, coarsest mesh first.
        7) residualHistory: the iteration index ("iterIdx") and the residual norm of the mass,
           momentum and energy equation ("Mass", "Momentum", "Energy") of every iteration,
           read from residuals.csv. The norm is the RMS over the interior nodes of the rate
           of change dU/dt, the quantity the console prints the logarithm of.

        The resulting file is named Results.pik

        Arguments
        ---------
        ResultsSubdirPath : Path
            The path to the results folder in which the regrouped file will be stored.
        iterIdxRange : tuple of int, optional
            (first, last) iteration index, both included. Only the step files in this range
            are read, which bounds the memory use for long runs. Default: all step files.

        Returns
        -------
        None, but creates a single regrouped file in the results folder.
        """

        # regrouping is only necessary when the results folder contains
        # files with filename RegEx: step*. 
        # Check for this
        ResultsSubdirPath = Path(ResultsSubdirPath)
        iterResultFilesSorted = sorted(
            f for f in os.listdir(ResultsSubdirPath)
            if (match := re.fullmatch(r'step_(\d+)\.pik', f))
            and (iterIdxRange is None or iterIdxRange[0] <= int(match[1]) <= iterIdxRange[1])
        )
        if not iterResultFilesSorted:
            print("No files with the expected naming convention found. No regrouping necessary.")
            return

        nTimes = len(iterResultFilesSorted)
        fluidStateHistory = {}
        singleIterResults = []

        # The config, geometry and meshes are stored once, apart from the step files.
        with open(ResultsSubdirPath / "model.pik", 'rb') as file:
            model = pickle.load(file)
        meshes = {}
        for meshPath in ResultsSubdirPath.glob("mesh_*.pik"):
            with open(meshPath, 'rb') as file:
                meshes[int(meshPath.stem.split("_")[1])] = pickle.load(file)

        if verbose:
            print("Regrouping all the results in a single file...")
        for iFile in range(len(iterResultFilesSorted)):
            if verbose:
                print(f"Reading File {iFile+1} of {len(iterResultFilesSorted)}")
            with open(ResultsSubdirPath / iterResultFilesSorted[iFile], 'rb') as file:
                singleIterResult = pickle.load(file)
            singleIterResult['meshData'] = meshes[singleIterResult['meshId']]
            singleIterResults.append(singleIterResult)

        residuals = pd.read_csv(ResultsSubdirPath / "residuals.csv")

        finalIterResult = singleIterResults[-1]
        finalMeshNodes = finalIterResult['meshData']['xMeshNodes']
        numMeshNodes = len(finalMeshNodes)
        config = model['config']
        timeHistory = np.zeros(nTimes)
        iterIdxHistory = np.zeros(nTimes, dtype=int)
        for variable in ('Density', 'Velocity', 'Pressure', 'staticInternalEnergy'):
            fluidStateHistory[variable] = np.zeros((numMeshNodes, nTimes))

        for iFile, singleIterResult in enumerate(singleIterResults):
            timeHistory[iFile] = singleIterResult['time']
            iterIdxHistory[iFile] = singleIterResult['iterIdx']
            sourceMeshNodes = singleIterResult['meshData']['xMeshNodes']
            for variable in fluidStateHistory:
                sourceValues = singleIterResult['fluidState'][variable]
                if np.array_equal(sourceMeshNodes, finalMeshNodes):
                    fluidStateHistory[variable][:, iFile] = sourceValues
                else:
                    # Store all states on the final mesh so histories remain rectangular after mesh sequencing.
                    fluidStateHistory[variable][:, iFile] = np.interp(
                        finalMeshNodes, sourceMeshNodes, sourceValues
                    )
        
        simulationResultsHistory = {
            "config": config,
            "deviceGeometryData": model['deviceGeometryData'],
            "meshData": finalIterResult['meshData'],
            "iterIdxHistory": iterIdxHistory,
            "timeHistory": timeHistory,
            "fluidStateHistory": fluidStateHistory,
            # Last stored state of each mesh on its own nodes, coarsest mesh first,
            # so that the convergence with the number of nodes can be shown without interpolation.
            "sequencingSnapshots": [
                {key: singleIterResult[key] for key in ("iterIdx", "time", "meshData", "fluidState")}
                for _, singleIterResult in sorted({r['meshId']: r for r in singleIterResults}.items())
            ],
            "residualHistory": {column: residuals[column].to_numpy() for column in residuals.columns},
            }

        return simulationResultsHistory
         


# -----------------------------------------------------------------------------
#  Boundary condition helpers
# -----------------------------------------------------------------------------

def _applyReflectiveBC(location, fluidState):
    """
    Set fluidState in halo node to yield a reflective (solid-wall) boundary condition.
    All scalar quantities are mirrored from the adjacent interior node; the
    normal velocity component is negated to enforce zero mass flux through the wall.

    Reference: Toro, "Riemann Solvers and Numerical Methods for Fluid Dynamics",
    3rd ed., §6.3.3.

    Arguments
    ---------
    location : str
        'left' or 'right'.
    fluidState : dict
        Current fluid state arrays (modified in-place and returned).

    Returns
    -------
    fluidState : dict
    """
    iHalo, iInternal = (0, 1) if location == "left" else (-1, -2)
    fluidState["Density"][iHalo]  = fluidState["Density"][iInternal]
    fluidState["Velocity"][iHalo] = -fluidState["Velocity"][iInternal]   # sign flip
    fluidState["Pressure"][iHalo] = fluidState["Pressure"][iInternal]
    fluidState['staticInternalEnergy'][iHalo]   = fluidState['staticInternalEnergy'][iInternal]
    return fluidState


def _applyTransparentBC(location, fluidState):
    """
    Set fluidState in halo node to yield a transparent (zero-gradient) boundary condition.
    All quantities are simply copied from the adjacent interior node, allowing
    waves to exit the domain without reflection.

    Reference: Toro, "Riemann Solvers and Numerical Methods for Fluid Dynamics",
    3rd ed., §6.3.3.

    Arguments
    ---------
    location : str
        'left' or 'right'.
    fluidState : dict
        Current fluid state arrays (modified in-place and returned).

    Returns
    -------
    fluidState : dict
    """
    iHalo, iInternal = (0, 1) if location == "left" else (-1, -2)
    for key in ("Density", "Velocity", "Pressure", 'staticInternalEnergy'):
        fluidState[key][iHalo] = fluidState[key][iInternal]
    return fluidState


def _applyPeriodicBC(location, fluidState):
    """
    Set fluidState in halo node to yield periodic boundary conditions.  The left halo
    receives the value from the last physical node; the right halo receives the
    value from the first physical node.

    Reference: "Formulation and Implementation of Inflow/Outflow Boundary
    Conditions to Simulate Propulsive Effects" / "Inflow/Outflow Boundary
    Conditions with Application to FUN3D".

    Arguments
    ---------
    location : str
        'left' or 'right'.
    fluidState : dict
        Current fluid state arrays (modified in-place and returned).

    Returns
    -------
    fluidState : dict
    """
    if location == "left":
        iHalo, iOpposite = 0, -2   # halo ← last physical node
    else:
        iHalo, iOpposite = -1, 1   # halo ← first physical node
    for key in ("Density", "Velocity", "Pressure", 'staticInternalEnergy'):
        fluidState[key][iHalo] = fluidState[key][iOpposite]
    return fluidState


def _applyInletBC(iHalo, iInternal, fluidModel, fluidState,
                  inletConditionsVars, inletConditionsValues):
    """
    Set fluidState in halo node to yield a total-condition inlet boundary condition.

    The velocity is taken from the adjacent interior node; together with the specified
    total conditions, it determines the static state in the halo node. Static inlet
    conditions are not supported (see Config.inletConditionsType).

    Reference: "Formulation and Implementation of Inflow/Outflow Boundary
    Conditions to Simulate Propulsive Effects" / "Inflow/Outflow Boundary
    Conditions with Application to FUN3D".

    Arguments
    ---------
    iHalo : int
        Index of the halo node (0 for left, -1 for right).
    iInternal : int
        Index of the adjacent interior node (1 for left, -2 for right).
    fluidModel : FluidIdeal or FluidReal
    fluidState : dict
        Current fluid state arrays (modified in-place and returned).
    inletConditionsVars : str
        'ptTt' (total pressure and total temperature) or 'ptQ' (total pressure
        and static vapour quality).
    inletConditionsValues : sequence
        The inlet condition values read from config.

    Returns
    -------
    fluidState : dict
    """
    # The only information borrowed from the interior domain is the local velocity.
    velocity = fluidState["Velocity"][iInternal]
    totalPressure = inletConditionsValues[0]

    if inletConditionsVars == "ptTt":
        totalTemperature = inletConditionsValues[1]
        density, pressure, energy = fluidModel.computeInletQuantitiesTotal_pt_Tt_velocity(
            velocity, totalPressure, totalTemperature
        )
    elif inletConditionsVars == "ptQ":
        staticQuality = inletConditionsValues[1]
        density, pressure, energy = fluidModel.computeInletQuantitiesTotal_pt_Q(
            velocity, totalPressure, staticQuality
        )
    else:
        raise ValueError(
            f"Unknown inlet condition variable set '{inletConditionsVars}'. "
            "Must be 'ptTt' or 'ptQ'."
        )

    fluidState["Density"][iHalo]  = density
    fluidState["Velocity"][iHalo] = velocity
    fluidState["Pressure"][iHalo] = pressure
    fluidState['staticInternalEnergy'][iHalo]   = energy

    # print("pressure: ", pressure)
    # print("internal pressure: ", fluidState["Pressure"][iInternal])

    return fluidState


def _inferInletConditionVars(config, inletConditionsValues):
    """
    Helper function to infer the type of inlet conditions the user 
    specified in the configuration file. Depending on the magnitude of the
    second inlet condition value, the inlet conditions are either specified
    in terms of total temperature or static quality.

    Arguments
    ---------
    config : Config
        The configuration object.
    inletConditionsValues : sequence
        The inlet condition values read from config.

    Returns
    -------
    inletConditionsVars : str
        'ptQ' if the second value is a vapour quality, 'ptTt' if it is a total temperature.
    """
    # Only total inlet conditions are supported; this call raises an error otherwise.
    config.inletConditionsType()
    if 0.0 <= inletConditionsValues[1] <= 1.0:
        return "ptQ"
    return "ptTt"



def _inferInitialMassFlowDirection(config):
    # Extract BC's from config file, by nature the first element
    # is the left BC, while the right element is the right BC
    bcs = [bc for bc in config.boundaryConditions()]

    # initialization sets the static pressure in case of total pressure
    # boundary condition equal to the total pressure, hence for 
    # inference of the initial flow direction, the total pressure
    # can be used. 
    if set(bcs) == {"inlet", "outlet"}:
        inletConditionsValues = config.inletConditionsValues()
        outletConditionsValues = config.outletConditionsValues()

        # extract pressure values
        inletPressure = inletConditionsValues[0]
        outletPressure = outletConditionsValues

        # infer mass flow direction
        if bcs[0] == "inlet":
            massFlowDirection = 1 if inletPressure > outletPressure else -1
        else:
            massFlowDirection = -1 if inletPressure > outletPressure else 1

    elif bcs[0] == "inlet" and bcs[1] == "transparent":
        massFlowDirection = 1

    elif bcs[0] == "transparent" and bcs[1] == "inlet":
        massFlowDirection = -1
    else:
        massFlowDirection = config.massFlowDirection()

    return massFlowDirection




def _applyOutletBC(location, iHalo, iInternal, config, fluidModel, fluidState):
    """
    Set fluidState in halo node to yield a subsonic outlet boundary condition.

    For subsonic outflow (Mach < 1 at the adjacent interior node), the back
    pressure is fixed at the value specified in the configuration file while
    density and velocity are extrapolated from the interior.  For supersonic
    outflow (Mach ≥ 1), all information travels in the flow direction and the
    boundary is treated as transparent (zero-gradient).

    Reference: "Formulation and Implementation of Inflow/Outflow Boundary
    Conditions to Simulate Propulsive Effects" / "Inflow/Outflow Boundary
    Conditions with Application to FUN3D".

    Arguments
    ---------
    location : str
        'left' or 'right'.
    iHalo : int
        Index of the halo node.
    iInternal : int
        Index of the adjacent interior node.
    config : Config
    fluidModel : FluidIdeal or FluidReal
    fluidState : dict
        Current fluid state arrays (modified in-place and returned).

    Returns
    -------
    fluidState : dict
    """
    machOutlet = fluidModel.computeMach_u_p_rho(
        fluidState["Velocity"][iInternal],
        fluidState["Pressure"][iInternal],
        fluidState["Density"][iInternal],
    )

    if machOutlet < 1:
        # Subsonic: fix the back pressure, extrapolate everything else.
        pressure = config.outletConditionsValues()
        density  = fluidState["Density"][iInternal]
        velocity = fluidState["Velocity"][iInternal]
        energy   = fluidModel.computeInternalEnergy_p_rho(pressure, density)

        fluidState["Density"][iHalo]  = density
        fluidState["Velocity"][iHalo] = velocity
        fluidState["Pressure"][iHalo] = pressure
        fluidState['staticInternalEnergy'][iHalo]   = energy
    else:
        # Supersonic: transparent (all characteristics point into the domain).
        fluidState = _applyTransparentBC(location, fluidState)

    return fluidState


# -----------------------------------------------------------------------------
#  Time stepping
# -----------------------------------------------------------------------------

def computeTimeStep(fluidState, meshData, cflMax, timeSteppingMethod="global"):
    """
    Compute the maximum CFL-limited timestep over all interior nodes.

    The local stable timestep for a node i is dx_i / (|u_i| + a_i), where a_i
    is the local speed of sound.  The global timestep is the minimum over all
    interior nodes scaled by the user-specified CFL number.

    Arguments
    ---------
    fluidState : dict
        Current fluid state variable arrays (including halo nodes).
    meshData : dict
        Mesh data dictionary.
    fluidModel : FluidIdeal or FluidReal
    cflMax : float
        Maximum allowable CFL number.

    Returns
    -------
    dtMax : float or np.ndarray
        The largest timestep that keeps every node below cflMax.  A scalar is
        returned for global time stepping and one value per interior node for
        local time stepping.
    """
    # Slice to interior nodes only (exclude the two halo nodes).
    velocity  = fluidState["Velocity"][1:-1]
    dx        = meshData["meshNodeSpacing"][1:-1]

    # Soundspeed already precomputed at start of iteration. 
    soundSpeed = fluidState["soundSpeed"][1:-1]

    dtLocal = dx * cflMax / (np.abs(velocity) + soundSpeed)
    if timeSteppingMethod == "local":
        return dtLocal
    return np.min(dtLocal)


# -----------------------------------------------------------------------------
#  Residual computation
# -----------------------------------------------------------------------------

def computeResiduals(config, meshData, fluidState, 
                     fluidModel, dt, advectionScheme, musclActiveBool, 
                     limiter, entropyFixActiveBool, entropyFixCoefficient,
                     expansionDeviceType):
    """
    Compute vector of residuals for the discretized finite-volume formulation of
    the euler equations. See equation 13 of "Pyshockflow: An open-source tool for
     one-dimensional simulation of unsteady nonideal compressible flows"

    The residual for node i is:

        R_i = (dt / dx_i) * [(F_{i-1/2} - F_{i+1/2}) + Q_i * dx_i]

    where F_{i±1/2} are the advection fluxes at the left and right cell
    interfaces and Q_i is the area-variation-induced source term 
    (zero for constant-area geometries).

    Arguments
    ---------
    fluidState : dict
        Current fluid state variable arrays (including halo nodes).
    meshData : dict
        Mesh data dictionary.
    fluidModel : FluidIdeal or FluidReal
    dt : float or np.ndarray
        Current timestep, either shared by all cells or one value per interior
        node.
    advectionScheme : str
        One of 'godunov', 'roe', 'roe_arabi', 'roe_vinokur'.
    musclActiveBool : bool
        Whether MUSCL second-order reconstruction is enabled.
    limiter : str
        Name of the flux limiter (e.g. 'van leer', 'min-mod', 'superbee').
    entropyFixActiveBool : bool
    entropyFixCoefficient : float
    expansionDeviceType : str
        'nozzle' or 'shocktube'.

    Returns
    -------
    residuals : np.ndarray, shape (nPhysicalNodes, 3)
        The residual increment for each interior node and each conservation
        equation (mass, momentum, energy).
    """
    numMeshNodes   = meshData["numMeshNodes"]
    nPhysicalNodes = numMeshNodes - 2  # exclude the two halo nodes
    dx             = meshData["meshNodeSpacing"]

    # Compute advection fluxes on every internal interface (between node i and i+1
    # for i in [0, nPhysicalNodes], using halo nodes for the boundary interfaces).
    nFaces = nPhysicalNodes + 1

    flux = computeFluxVector(
        nFaces, fluidState, meshData, fluidModel, dt,
        advectionScheme, musclActiveBool, limiter,
        entropyFixActiveBool, entropyFixCoefficient, config.lowMachFixBool(),
    )
    # print("flux at first 10 interfaces", flux[:10, :])

    # Compute quasi-1D source terms for nozzle geometries; zero for constant area.
    if expansionDeviceType == "nozzle":
        source = computeSourceTerms(config, meshData, fluidModel, fluidState)
    else:
        source = np.zeros((numMeshNodes, 3))

    # Assemble the residual for each interior node.
    residuals = np.zeros((nPhysicalNodes, 3))
    for iDim in range(3):
        # flux[0:-1, iDim] is the flux at the left face of each interior node;
        # flux[1:,   iDim] is the flux at its right face.
        residuals[:, iDim] = (
            dt / dx[1:-1]
            * ((flux[:-1, iDim] - flux[1:, iDim]) + source[1:-1, iDim] * dx[1:-1])
        )

    return residuals



def computeFluxVector(nFaces, fluidState, meshData, fluidModel, dt,
                      advectionScheme, musclActiveBool, limiter,
                      entropyFixActiveBool, entropyFixCoefficient, lowMachFix=False):
    """
    Compute the numerical flux vector at each meshnode interface using the fluid
    states at the mesh nodes. the interface between mesh nodes iLeft
    and iRight.

    If MUSCL reconstruction is active and the stencil is fully interior (at
    least one layer of real nodes on each side beyond the immediate neighbours),
    a higher-order reconstructed state is used.  Otherwise, the flux is computed
    from the piecewise-constant (first-order) left and right states.

    Arguments
    ---------
    nFaces : int
        The number of faces in the mesh.
    fluidState : dict
        Current fluid state variable arrays.
    meshData : dict
        Mesh data dictionary.
    fluidModel : FluidIdeal or FluidReal
    dt : float or np.ndarray
        Current timestep, shared by all cells or specified per interior node.
        Only needed by the Godunov scheme.
    advectionScheme : str
    musclActiveBool : bool
    limiter : str
    entropyFixActiveBool : bool
    entropyFixCoefficient : float

    Returns
    -------
    flux : np.ndarray, shape (nFaces, 3)
        Numerical flux [F_mass, F_momentum, F_energy] at each face.
    """
    numMeshNodes   = meshData["numMeshNodes"]

    # Compute advection fluxes on every internal interface (between node i and i+1
    # for i in [0, nPhysicalNodes], using halo nodes for the boundary interfaces).
    iLeft = np.arange(nFaces, dtype=int)
    iRight = iLeft + 1
    # A face uses the smaller adjacent-cell timestep for Godunov sampling.
    if np.isscalar(dt):
        dtFace = np.full(nFaces, dt)
    else:
        dt = np.asarray(dt)
        dtFace = np.empty(nFaces)
        dtFace[0] = dt[0]
        dtFace[-1] = dt[-1]
        dtFace[1:-1] = np.minimum(dt[:-1], dt[1:])

    # construct arrays containing fluid states left and right of the interface. 
    rhoL = fluidState["Density"][iLeft].astype(float, copy=True)
    rhoR = fluidState["Density"][iRight].astype(float, copy=True)
    uL   = fluidState["Velocity"][iLeft].astype(float, copy=True)
    uR   = fluidState["Velocity"][iRight].astype(float, copy=True)
    pL   = fluidState["Pressure"][iLeft].astype(float, copy=True)
    pR   = fluidState["Pressure"][iRight].astype(float, copy=True)

    if musclActiveBool:
        # MUSCL reconstruction requires a two-cell stencil on each side of the face
        # (nodes iLeft-1 and iRight+1 must be valid array indices). That is, faces 
        # touching boundary halos cannot use the full MUSCL stencil.
        maskInterface = (iLeft >= 2) & (iRight <= numMeshNodes - 3)

        # evaluate MUSCL reconstructed meshNode fluid states
        rhoL_MUSCL, uL_MUSCL, pL_MUSCL, rhoR_MUSCL, uR_MUSCL, pR_MUSCL = computeMusclReconstruction(
            fluidState, meshData, limiter)

        rhoL[maskInterface] = rhoL_MUSCL
        uL[maskInterface] = uL_MUSCL
        pL[maskInterface] = pL_MUSCL
        rhoR[maskInterface] = rhoR_MUSCL
        uR[maskInterface] = uR_MUSCL
        pR[maskInterface] = pR_MUSCL

    # Compute the inter-cell flux using the selected scheme
    if advectionScheme == "godunov":
        if not isinstance(fluidModel, FluidIdeal):
            raise ValueError("Godunov scheme is available only for the ideal gas model.")

        # Exact-Riemann sampling remains face-wise; this keeps solver behavior
        # unchanged while retaining batched data preparation and return shape.
        dx_left  = meshData["meshNodeSpacing"][iLeft]
        dx_right = meshData["meshNodeSpacing"][iRight]
        flux = np.zeros((nFaces, 3))
        for iFace in range(nFaces):
            flux[iFace, :] = _computeGodunovFluxCached(
                float(rhoL[iFace]), float(rhoR[iFace]),
                float(uL[iFace]), float(uR[iFace]),
                float(pL[iFace]), float(pR[iFace]),
                float(dx_left[iFace]), float(dx_right[iFace]),
                float(dtFace[iFace]), fluidModel,
            )

    elif advectionScheme == "roe":
        if isinstance(fluidModel, FluidReal):
            raise ValueError(
                "Basic Roe scheme is not available for the real gas model. "
                "Select 'roe_arabi' or 'roe_vinokur' instead."
            )
        if musclActiveBool:
            flux = computeFluxRoeBaseMUSCL(
                rhoL, rhoR, uL, uR, pL, pR, fluidModel,
                entropyFixActive=entropyFixActiveBool, fixCoefficient=entropyFixCoefficient,
            )
        else:
            flux = computeFluxRoeBaseNoMUSCL(
                rhoL, rhoR, uL, uR, pL, pR, fluidState, fluidModel,
                entropyFixActive=entropyFixActiveBool, fixCoefficient=entropyFixCoefficient,
            )

    elif advectionScheme == "roe_arabi":
        if isinstance(fluidModel, FluidIdeal):
            raise ValueError(
                "Roe_Arabi scheme is not available for the ideal gas model. "
                "Use the standard 'roe' scheme instead."
            )
        if musclActiveBool:
            flux = computeFluxRoeArabiMUSCL(
                rhoL, rhoR, uL, uR, pL, pR, fluidModel,
                entropyFixActive=entropyFixActiveBool, fixCoefficient=entropyFixCoefficient, lowMachFix=lowMachFix,
            )
        else:
            flux = computeFluxRoeArabiNoMUSCL(
               rhoL, rhoR, uL, uR, pL, pR, fluidState,
                entropyFixActive=entropyFixActiveBool, fixCoefficient=entropyFixCoefficient, lowMachFix=lowMachFix,
            )

    elif advectionScheme == "roe_vinokur":
        if musclActiveBool:
            flux = computeFluxRoeVinokurMUSCL(
                rhoL, rhoR, uL, uR, pL, pR, fluidModel,
                entropyFixActive=entropyFixActiveBool, fixCoefficient=entropyFixCoefficient,
            )
        else:
            flux = computeFluxRoeVinokurNoMUSCL(
                rhoL, rhoR, uL, uR, pL, pR, fluidState, fluidModel,
                entropyFixActive=entropyFixActiveBool, fixCoefficient=entropyFixCoefficient,
            )

    return flux


@lru_cache(maxsize=200000)
def _computeGodunovFluxCached(rhoL, rhoR, uL, uR, pL, pR, dxLeft, dxRight, dt, fluidModel):
    """Compute one Godunov interface flux and cache by interface state."""
    nx, nt = 51, 51
    x = np.linspace(-dxLeft / 2, dxRight / 2, nx)
    t = np.linspace(0, dt, nt)
    riem = RiemannProblem(x, t)
    riem.initializeState([rhoL, rhoR, uL, uR, pL, pR])
    riem.initializeSolutionArrays()
    riem.computeStarRegion()
    riem.solve(space_domain="interface", time_domain="global")
    rho, u, p = riem.getSolutionInTime()
    u1, u2, u3 = getConservativesFromFluidState(rho, u, p, fluidModel)
    flux = computeAdvectionFluxFromConservatives(
        np.mean(u1), np.mean(u2), np.mean(u3), fluidModel
    )
    # coputeAdvectionFluxFromConservatives is refactored for vectorized 
    # evaluations, must umpack the returned array to a tuple for the single interface case.
    flux = flux[0]  # unpack the single interface flux from the returned array
    return tuple(np.asarray(flux, dtype=float))


def computeMusclReconstruction(fluidState, meshData, limiter):
    """
    Perform MUSCL (Monotone Upstream-centred Schemes for Conservation Laws)
    reconstruction at the face between nodes iLeft and iRight.

    The reconstructed left and right interface states are:

        W_L* = W_L + 0.5 * psi_L * (W_R - W_L)
        W_R* = W_R - 0.5 * psi_R * (W_RP - W_R)

    where psi is the flux limiter evaluated from the smoothness indicator r,
    which measures the ratio of upstream to downstream gradients.

    The code displayed below is very non-intuitive. For a more intuitive version, 
    please consult the ...
    Unfortunately this old version, although intuitive, carried a lot of
    double work, or even quadruple work. For example, the arrays for W_lm, W_l,
    Wr, W_rp have different values at the very edges of the array, but contain 
    duplicates for the large majority. Also the function calls could be replaced 
    by a single function call, if the resulting array was sliced properly. 
    This resulted in a 2.7x speed-up. however, I refer you to the old code
    since this method of computation, followed by array slicing is very non-intuitive.

    Arguments
    ---------
    fluidState : dict
        Current fluid state variable arrays.
    meshData : dict
        Mesh data dictionary.
    limiter : str
        Name of the flux limiter.

    Returns
    -------
    rhoL, uL, pL, rhoR, uR, pR : float
        Reconstructed fluid states at the left and right sides of the face.
    """
    W = np.column_stack([
        fluidState["Density"],
        fluidState["Velocity"],
        fluidState["Pressure"],
    ])

    dx = meshData["xMeshNodes"][1:] - meshData["xMeshNodes"][:-1]
    r = computeSmoothnessIndicators(W, dx)
    psi = computeFluxLimiter(r, limiter)
    W_l_rec = W[2:-3] + 0.5 * psi[1:-2] * (W[3:-2] - W[2:-3])
    W_r_rec = W[3:-2] - 0.5 * psi[2:-1] * (W[4:-1] - W[3:-2])

    return (
        W_l_rec[:, 0], W_l_rec[:, 1], W_l_rec[:, 2],
        W_r_rec[:, 0], W_r_rec[:, 1], W_r_rec[:, 2]
    )



def computeSmoothnessIndicators(W, dx):
    """
    Compute the smoothness indicator vector r for use in a flux limiter.

    r_i = (dW_i / dx_left) / (dW_i / dx_right + epsilon)

    where epsilon is a small regularisation constant to avoid division by zero
    when the solution is locally flat.

    Arguments
    ---------
    W : np.ndarray, shape (nNodes, 3)
        Fluid state variable vectors at all nodes.
    dx : np.ndarray, shape (nNodes - 1,)
        Grid spacings between consecutive nodes.

    Returns
    -------
    r : np.ndarray, shape (nNodes - 2, 3)
        Smoothness indicator for each fluid state variable.
    """
    r = ((W[1:-1] - W[:-2]) / dx[:-1, None]) / ((W[2:] - W[1:-1]) / dx[1:, None] + 1e-6)
    return r



def computeFluxLimiter(r_vec, limiter):
    """
    Evaluate the flux limiter function psi(r) for each component of r_vec.

    The limiter is applied component-wise to the smoothness indicator vector
    and returns the corresponding limiter value in [0, 2].

    Arguments
    ---------
    r_vec : np.ndarray, shape (3,)
        Smoothness indicator vector (one entry per fluid state variable).
    limiter : str
        Name of the limiter.  One of:
        - 'van_albada' : smooth, differentiable
        - 'van_leer'   : TVD, continuous
        - 'min_mod'    : most diffusive TVD limiter
        - 'superbee'   : least diffusive TVD limiter
        - 'none'       : no limiting (equivalent to psi = 1 everywhere)

    Returns
    -------
    psi : np.ndarray, shape (r_vec.shape)
        Limiter values.
    """
    r_arr = np.asarray(r_vec, dtype=float)
    limiter_l = limiter

    if limiter_l == "van_albada":
        return (r_arr**2 + r_arr) / (1 + r_arr**2)
    if limiter_l == "van_leer":
        return (r_arr + np.abs(r_arr)) / (1 + np.abs(r_arr))
    if limiter_l == "min_mod":
        return np.maximum(0, np.minimum(1, r_arr))
    if limiter_l == "superbee":
        return np.maximum.reduce([
            np.zeros_like(r_arr),
            np.minimum(2 * r_arr, 1),
            np.minimum(r_arr, 2),
        ])
    if limiter_l == "none":
        return np.ones_like(r_arr)



# -----------------------------------------------------------------------------
#  Solution update
# -----------------------------------------------------------------------------

def updateSolution(conservativeState, fluidState, residuals, fluidModel):
    """
    Apply the residual increment to the conservative variables for all interior
    nodes, then recover the fluid state variables from the updated conservatives.

    Only the interior nodes (indices 1:-1) are updated; halo nodes are left
    unchanged here and will be overwritten by setBoundaryConditions().

    Arguments
    ---------
    conservativeState : dict
        Conservative variable arrays {'u1', 'u2', 'u3'} (modified in-place).
    fluidState : dict
        Fluid state variable arrays (modified in-place and returned).
    residuals : np.ndarray, shape (nPhysicalNodes, 3)
        Residual increment from computeResiduals().
    fluidModel : FluidIdeal or FluidReal

    Returns
    -------
    conservativeState : dict
    fluidState : dict
    """
    conservativeState["u1"][1:-1] += residuals[:, 0]
    conservativeState["u2"][1:-1] += residuals[:, 1]
    conservativeState["u3"][1:-1] += residuals[:, 2]

    # Recover fluid state variables from the updated conservatives (interior only).
    # function does not make use of the _fluidStateFromConservatives method for
    # simplicity's sake, as that would require some extra dictionary unpacking
    # steps. It uses the same getFluidStateFromConservatives math_utils function.
    rho, u, p, e = getFluidStateFromConservatives(
        conservativeState["u1"][1:-1],
        conservativeState["u2"][1:-1],
        conservativeState["u3"][1:-1],
        fluidModel,
    )
    fluidState["Density"][1:-1]  = rho
    fluidState["Velocity"][1:-1] = u
    fluidState["Pressure"][1:-1] = p
    fluidState['staticInternalEnergy'][1:-1]   = e

    return conservativeState, fluidState




# -----------------------------------------------------------------------------
#  Source terms
# -----------------------------------------------------------------------------

def computeSourceTerms(config, meshData, fluidModel, fluidState):
    """
    Compute quasi-1D source terms due to cross-sectional area variation along
    the nozzle.  The formulation is taken from Vimercati & Guardone, "On the
    numerical simulation of non-classical quasi-1D steady nozzle flows:
    Capturing sonic shocks".

    The source vector S at each node is:

        S_1 = -rho * u * (1/A) * dA/dx
        S_2 = -rho * u^2 * (1/A) * dA/dx
        S_3 = -u * (rho * E_tot + p) * (1/A) * dA/dx

    where E_tot = e + u^2/2 is the specific total energy.

    If friction modelling is enabled, the momentum source term is augmented 
    with the Darcy-Weisbach friction term:
    
        S_2 = -rho * u^2 * (1/A) * dA/dx - 1/8 * f * rho * (u**2) * (P_w/A)
    
    where P_w is the wetted perimeter and f is the Darcy friction factor.
    The wetted perimeter assumes a circular cross-section, so P_w = pi * D, 
    even for square nozzles, since the design tool is of quasi 1D nature.
    D is the local diameter.

    Arguments
    ---------
    config : Config
        Configuration object containing simulation parameters.
    meshData : dict
        Mesh data dictionary, providing deviceAreaAtMeshNodes and dAreaDx.
    fluidModel : FluidIdeal or FluidReal
        Model describing the fluid properties.
    fluidState : dict
        Current fluid state variable arrays (including halo nodes).

    Returns
    -------
    source : np.ndarray, shape (numMeshNodes, 3)
        Source term vectors at all mesh nodes (including halo nodes; the
        halo contributions are never added to the residual).
    """
    rho   = fluidState["Density"]
    u     = fluidState["Velocity"]
    p     = fluidState["Pressure"]
    e     = fluidState['staticInternalEnergy']
    area  = meshData["deviceAreaAtMeshNodes"]
    dAdx  = meshData["dAreaDx"]

    totalEnergy = e + 0.5 * u**2 # specific total energy

    # Pre-compute the common geometric factor
    geomFactor = dAdx / area

    numMeshNodes = meshData["numMeshNodes"]
    source = np.zeros((numMeshNodes, 3))
    source[:, 0] = -rho * u * geomFactor
    source[:, 1] = -rho * u**2 * geomFactor
    source[:, 2] = -u   * (rho * totalEnergy + p) * geomFactor

    # add wall friction to the momentum equation if enabled
    if config.wallFrictionModellingBool():
        # extract fluid dynamic viscosity for ideal fluid
        if config.fluidModelType() == "ideal":
            mu = fluidModel.mu
        # compute dynamic viscosity for real fluid using the current state
        elif config.fluidModelType() == "real":
            mu_2phase = fluidModel.computeDynamicViscosity_p_rho(p, rho, fluidState.get("twoPhaseMask"))
            mu = mu_2phase 
        Re_2phase = rho * np.abs(u) * (2*meshData["yMeshNodes"]) / mu
        # extract surface roughness and compute contribution to friction factor
        eta = np.ones_like(meshData["yMeshNodes"]) * config.deviceSurfaceRoughness()
        roughness_term = ((eta / (meshData["yMeshNodes"] * 2))/3.7)**1.11
        f = (-1.81 * np.log10(6.9/Re_2phase + roughness_term))**-2  # Darcy-Weisbach friction factor
        if config.deviceTopology() == "planar":
            P_w = 2 * (2 * meshData["yMeshNodes"]) + 2
        elif config.deviceTopology() == "axissymmetric":
            P_w = 2 * np.pi * meshData["yMeshNodes"]
        source[:, 1] -= 0.125 * f * rho * u**2 * P_w / area
    # print("source at first 10 nodes after friction contribution", source[:10, :])
    return source


# -----------------------------------------------------------------------------
#  Diagnostics and output
# -----------------------------------------------------------------------------

def checkSimulationStatus(fluidState, meshData, fluidModel, dt):
    """
    Check for NaN or Inf values in the density and pressure fields and abort
    the simulation with a diagnostic message if any are found.

    The maximum local CFL number is printed to help identify the region where
    the solution has diverged, and a plot of the CFL distribution is displayed.

    Arguments
    ---------
    fluidState : dict
    meshData : dict
    fluidModel : FluidIdeal or FluidReal
    dt : float or np.ndarray
        The timestep that was just used (needed for the CFL diagnostic).

    Returns
    -------
    None.  Calls sys.exit() if the simulation has diverged.
    """
    densityBad  = np.any(np.isnan(fluidState["Density"]))  or np.any(np.isinf(fluidState["Density"]))
    pressureBad = np.any(np.isnan(fluidState["Pressure"])) or np.any(np.isinf(fluidState["Pressure"]))

    if not (densityBad or pressureBad):
        return False

    print()
    print("######################  SIMULATION DIVERGED ############################")
    print("NaNs or Infs detected in density or pressure. Simulation stopped.")

    # Compute the local CFL distribution using the state from the last valid step.
    cfl = _computeCFLField(fluidState, meshData, fluidModel, dt)
    print("Maximum CFL number found: %.3f"  % np.max(cfl))
    print("At location x: %.3f [m]"         % meshData["xMeshNodes"][1:-1][np.argmax(cfl)])
    print(
        "Visualize the plot to understand critical locations, "
        "and decrease CFL_MAX in the configuration file."
    )
    print("###############################  EXIT ##################################")
    print()

    # save the diverged step for analysis
    

    plt.figure()
    plt.plot(meshData["xMeshNodes"][1:-1], cfl)
    plt.xlabel("x [m]")
    plt.ylabel("CFL [-]")
    plt.grid(alpha=0.3)
    plt.show()

    return True


def _computeCFLField(fluidState, meshData, fluidModel, dt):
    """
    Compute the local CFL number at every interior node.

    Arguments
    ---------
    fluidState : dict
    meshData : dict
    fluidModel : FluidIdeal or FluidReal
    dt : float

    Returns
    -------
    cfl : np.ndarray
        CFL number at each interior node.
    """
    pressure = fluidState["Pressure"][1:-1]
    density  = fluidState["Density"][1:-1]
    velocity = fluidState["Velocity"][1:-1]
    dx       = meshData["meshNodeSpacing"][1:-1]

    soundSpeed =  fluidModel.computeSoundSpeed_p_rho(pressure, density)

    cfl = (np.abs(velocity) + soundSpeed) * dt / dx
    return cfl


def _printInfoResiduals(iterationIndex, time, timeMax, residualNorms):
    """
    Print the base-10 logarithm of the residual norm of each equation together with
    the current simulation progress.

    Arguments
    ---------
    iterationIndex : int
    time : float
        Physical time at the end of this iteration.
    timeMax : float
    residualNorms : np.ndarray, shape (3,)
        RMS over the interior nodes of the rate of change dU/dt of the mass, momentum
        and energy equation.
    """
    res = np.full(3, -np.inf)
    np.log10(residualNorms, out=res, where=residualNorms > 0)

    timeProgress = time / timeMax * 100
    print(
        "Iteration %i    Progress in Time %.3f%%    "
        "Residuals: %.6f, %.6f, %.6f"
        % (iterationIndex, timeProgress, res[0], res[1], res[2])
    )



def saveSingleIterResult(config, deviceGeometryData, meshData, fluidState, resultsSubdirPath, iterationIndex, time):
    """
    Serialize the simulation state of single iteration to a pickle file in resultsDirPath.

    The file contains enough information both for post-processing and for
    restarting the simulation from this point.  The filename encodes the
    iteration index so that multiple snapshots can coexist in the same directory.

    Arguments
    ---------
    config : Config
        Configuration object containing user-specified simulation parameters.
    deviceGeometryData : dict
        Device geometry data dictionary.
    meshData : dict
        Mesh data dictionary.
    fluidState : dict
        Fluid state data dictionary.
    resultsSubdirPath : pathlib.Path
        Path to the subdirectory where results should be saved.
    iterationIndex : int
        The iteration index for the current simulation step.
    time : float
        The physical time at the end of the current simulation step.

    Returns
    -------
    None.
    """
    # Data that does not change every step is written once: the config and geometry
    # to model.pik, and each mesh to mesh_<id>.pik, with the mesh sequencing level as id.
    meshId = int(meshData.get("sequencingLevel", 0))
    modelPath = resultsSubdirPath / "model.pik"
    if not modelPath.is_file():
        with open(modelPath, "wb") as fh:
            pickle.dump({"config": config, "deviceGeometryData": deviceGeometryData}, fh)
    meshPath = resultsSubdirPath / f"mesh_{meshId}.pik"
    if not meshPath.is_file():
        with open(meshPath, "wb") as fh:
            pickle.dump(meshData, fh)

    singleIterResults = {
        "iterIdx":                 iterationIndex,
        "time":                    time,
        "meshId":                  meshId,
        "fluidState":              fluidState
    }

    with open(resultsSubdirPath / ("step_%06i.pik" % iterationIndex), "wb") as fh:
        pickle.dump(singleIterResults, fh)


def loadSingleIterResult(stepPath):
    """
    Read a step file written by saveSingleIterResult() and add the config, device
    geometry and mesh from the model.pik and mesh_<id>.pik files in the same folder.

    Returns
    -------
    dict with keys config, deviceGeometryData, meshData, iterIdx, time, fluidState.
    """
    stepPath = Path(stepPath)
    with open(stepPath, "rb") as fh:
        singleIterResult = pickle.load(fh)
    with open(stepPath.parent / "model.pik", "rb") as fh:
        singleIterResult.update(pickle.load(fh))
    with open(stepPath.parent / f"mesh_{singleIterResult.pop('meshId')}.pik", "rb") as fh:
        singleIterResult["meshData"] = pickle.load(fh)
    return singleIterResult


