Post-processing
===============

Running the solver and post-processing its results are separated. The results file contains everything needed to regenerate a figure, so that a simulation never has to be repeated for a different plot. The functions below are imported from ``pyshockflow.post_processing``, and ``numerical_experiments/nozzle_steady_two_phase/postprocess.py`` shows their use for the cases of the thesis.

Results file
------------

``Results.pik`` is a pickled dictionary with the keys ``config``, ``deviceGeometryData``, ``meshData``, ``iterIdxHistory``, ``timeHistory`` and ``fluidStateHistory`` (:numref:`fig-output-files`). The latter maps every fluid state variable, such as ``Density``, ``Velocity``, ``Pressure`` and ``staticInternalEnergy``, to an array with one row per mesh node and one column per saved step. The data can therefore also be read directly:

.. code-block:: python

   import pickle

   with open("Results/lettieri/output_L1_smooth/Results.pik", "rb") as file:
       results = pickle.load(file)

   x = results["meshData"]["xMeshNodes"]
   p = results["fluidStateHistory"]["Pressure"][:, -1]   # last saved step

The first and last entries of every array belong to the halo nodes.

Functions
---------

All functions take a list of results folders, so that several simulations can be compared in one figure, provided that they share the nozzle geometry or, for the T-s diagram, the working fluid. An iteration index of ``-1`` selects the last saved step.

.. list-table::
   :header-rows: 1
   :widths: 38 62

   * - Function
     - Output
   * - ``expansion_device_geometry_plot``
     - nozzle contour and mesh nodes, optionally with the halo nodes; from a configuration file, before the simulation, or from a results folder
   * - ``generate_fluid_state_var_profile_figs``
     - profiles of ``Density``, ``Pressure``, ``Velocity``, ``internalEnergy``, ``Mach``, ``Entropy`` or ``Temperature`` at selected iterations, optionally with reference data, the nozzle contour and the mesh nodes
   * - ``compute_v_and_v_metrics``
     - absolute and relative errors at the points of the reference data, returned as a dictionary; their maxima are printed as a table
   * - ``generate_residual_history_figs``
     - residuals of the mass, momentum and energy equation against the iteration, optionally scaled by their initial value; with ``compare=True``, the residuals of several runs on one axis, e.g. of the mass equation only (``equations=("Mass",)``)
   * - ``generate_convergence_history_figs``
     - mass flow rate at the inlet, throat and outlet against the iteration, and the largest change of the mass flow rate and pressure profiles to the last stored step
   * - ``generate_convergence_summary_figs``
     - one figure per results folder with the residuals, the mass flow rate at the inlet, throat and outlet, and the largest change to the last stored step in three panels on a shared iteration axis
   * - ``generate_expansion_thermoplot``
     - expansion paths in a T-s diagram, drawn with Thermoplot
   * - ``render_profile_video``
     - video of the evolution of a profile during the time marching
   * - ``render_expansion_thermoplot_video``
     - video of the expansion path in the T-s diagram during the time marching, zoomed in on the path or with the ranges of the Thermoplot configuration file
   * - ``show_figures``
     - shows all open figures like ``plt.show()``, with the windows tiled on the screen: up to four on the right two thirds, more centred on the whole screen

By default, ``generate_fluid_state_var_profile_figs`` saves every figure as a PDF file in ``Figures/``, in a folder named after the configuration file of the case, e.g. ``Figures/lettieri/L1_friction/Pressure__iter_2500.pdf``; a figure that compares several cases goes to a ``compare__`` folder. The default figure width equals the text width of the thesis, so that the fonts appear at their true size when a figure is included at its own width; ``figureSize`` and ``fontSize`` adapt this. ``use_plot_style`` gives other figures the same style.

With the default ``legendLocation="best"``, the legends of the profile, residual and convergence figures are placed with ``place_legend``, where it covers no curve, marker, shading or nozzle silhouette (which matplotlib's own ``"best"`` ignores, since the silhouette lies on a second axis); if no such place exists, the top of the axis is raised until the legend fits above the data. Pressure, density, Mach number, vapour quality and liquid mass fraction are drawn from zero, so that the nozzle silhouette lies below the profiles, and the Mach number has a dotted sonic line at :math:`M = 1`. With ``showSonicCrossings=True``, a dotted grey vertical line, without a legend entry, marks every position at which the Mach number of a run crosses 1, from subsonic to supersonic or back, with the speed of sound of the run (``TWO_PHASE_SOUND_SPEED_MODEL``). With ``showThroat=True``, a thin solid grey vertical line, also without a legend entry, marks the geometric throat: the smallest cross-section of the nozzle contour in the geometry file, which need not coincide with a mesh node. Iteration axes start at zero, with a common power of ten for long runs. ``place_legend`` can be used for other figures as well.

Reference data
--------------

Verification and validation data are passed as ``VandVSpec`` objects. A ``VandVSpec`` maps the name of a fluid state variable to one or more CSV files, each with the header ``deviceX,<variable>``, and optionally to legend labels. In the figures, verification data are drawn as dashed lines and validation data as markers. The file with the verification data of case L1, for example, starts as follows:

.. code-block:: text

   deviceX,Pressure
   0.000509419,5824421.96
   0.001583403,5824421.96
   ...

The example below plots the pressure and Mach number of case L1 with wall friction against the results of Cioffi et al. and the measurements of Lettieri et al., computes the errors, and draws the expansion path:

.. code-block:: python

   from pyshockflow.post_processing import (
       VandVSpec,
       generate_fluid_state_var_profile_figs,
       compute_v_and_v_metrics,
       generate_expansion_thermoplot,
       show_figures,
   )

   verificationData = VandVSpec(
       paths={"Pressure": "verification_data/lettieri/L1_friction__pressure.csv"},
       legend_labels={"Pressure": "Cioffi et al."},
   )
   validationData = VandVSpec(
       paths={"Pressure": "validation_data/lettieri/L1_friction__pressure.csv"},
       legend_labels={"Pressure": "Lettieri et al."},
   )

   generate_fluid_state_var_profile_figs(
       resultsFolders=["Results/lettieri/output_L1_friction"],
       fluidStateVarNames=["Pressure", "Mach"],
       iterationIndexes=[-1],
       simulationLegendLabels=["L1 friction"],
       verificationData=verificationData,
       validationData=validationData,
       showNozzleGeometry=True,
   )

   compute_v_and_v_metrics(
       resultsFolders=["Results/lettieri/output_L1_friction"],
       fluidStateVarNames=["Pressure"],
       verificationData=verificationData,
   )

   generate_expansion_thermoplot(
       resultsFolders=["Results/lettieri/output_L1_friction"],
       iterationIndexes=[-1],
       simulationLegendLabels=["L1 friction"],
       thermoplotConfigFilePath="inputs/thermoplot/CO2.ini",
   )
   show_figures()

.. _fig-profiles:

.. figure:: _static/figures/profiles.png
   :width: 90%
   :alt: Pressure profile with verification and validation data

   Pressure profile of case L1 of Lettieri et al., as plotted by the example above, with the results of Cioffi et al. (verification), the measurements of Lettieri et al. (validation) and the nozzle contour.

The background of the T-s diagram, i.e. the fluid, the region of interest and the isolines, is set in a Thermoplot configuration file, of which examples are found in ``numerical_experiments/nozzle_steady_two_phase/inputs/thermoplot/``.

.. _fig-expansion-path:

.. figure:: _static/figures/expansion_path.png
   :width: 70%
   :alt: Expansion path in the T-s diagram

   Expansion path of case L1 of Lettieri et al. in the T-s diagram, as plotted by the example above.

Videos
------

``render_profile_video`` writes a video of the profiles of one or more variables, as an MP4 file, with the FFmpeg binary of ``imageio-ffmpeg``. The figure is drawn in full once, after which every frame only redraws the profiles and the iteration on it. ``speed`` below 1 slows the video down by holding every saved step for ``1/speed`` frames; above 1 it shows only every ``speed``-th saved step. Every variable gets its own panel, and all panels show the same iteration in every frame: up to three are stacked with a shared x-axis, more fill two columns. The video goes to the folder of the profile figures of the case, named after the results folder, the variables and the iteration range, e.g. ``Figures/lettieri/L1_smooth/output_L1_smooth__Pressure_Mach__video_0_1617.mp4``. Since every saved step becomes a frame, ``WRITE_INTERVAL`` determines the resolution in time. Besides the stored variables, the video can show ``Temperature``, ``Entropy``, ``Mach``, ``Quality`` and ``LiquidMassFraction`` (one minus the vapour quality), which are derived with the fluid model, only for the saved steps that appear in the video. With ``show_phases=True``, the nodes are coloured by their phase, from the vapour quality: liquid blue, two-phase mixture orchid and vapour red, which shows where the saturation line is crossed. The same option is ``showPhases`` in ``generate_expansion_thermoplot``, and ``show_phases`` in ``render_expansion_thermoplot_video``. In ``generate_fluid_state_var_profile_figs``, ``showPhases`` shades the two-phase region over the full height of the axis instead, with a legend entry. ``start_iteration`` and ``stop_iteration`` limit the video to the stored iterations between them, both included. Each must be a stored iteration or ``-1``, the last stored iteration; otherwise the error lists all stored iterations. For an unfinished run, only the step files in this range are read.

``render_expansion_thermoplot_video`` makes such a video of the expansion path in the T-s diagram, saved as ``<results folder>__expansion_path__video_<first>_<last>``. With ``zoom=True``, the diagram spans the expansion paths of all frames with a margin of 10 %, so that the expansion is centred; with ``zoom=False``, the ranges of the Thermoplot configuration file are used. The ranges are the same in every frame, so that the isolines are computed only once. If the configuration file sets ``latex_formatting``, LaTeX compiles the fixed labels of the diagram only once, while the iteration shown in every frame is written without LaTeX.

.. code-block:: python

   from pyshockflow.post_processing import render_profile_video

   render_profile_video(
       results_folder="Results/lettieri/output_L1_smooth",
       fluid_state_var_names=["Pressure", "Mach"],
   )
