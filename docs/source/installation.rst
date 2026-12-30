Installation
============

Requirements
------------

- Python 3.12 or newer.
- The packages listed in ``pyproject.toml``, among which CoolProp, NumPy, SciPy, Matplotlib and Pandas. They are installed in their latest versions; the exact versions with which PyShockFlow was last tested are recorded in ``uv.lock``.
- `thermoplot <https://github.com/mths-mhln/thermoplot>`_, for the T-s and p-h diagrams. The latest thermoplot commit is installed, so git must be installed. While developing both, ``uv pip install -e path/to/thermoplot`` (pip: ``pip install -e path/to/thermoplot``) replaces it by a local clone.
- NIST REFPROP, for real-fluid and two-phase simulations. REFPROP is licensed software and must be installed separately, in a location where CoolProp can find it. On Windows, the default installation folder is found automatically; otherwise the path is set with ``CoolProp.CoolProp.set_config_string(CoolProp.CoolProp.ALTERNATIVE_REFPROP_PATH, path)``. Ideal-gas simulations, and real-fluid simulations with the HEOS backend of CoolProp, do not need REFPROP, but the T-s diagrams of the post-processing do.
- FFmpeg, for the videos of the post-processing, which are written as MP4 files. It comes with the ``imageio-ffmpeg`` package among the dependencies, so no system installation is needed.

Installing the tool
-------------------

PyShockFlow is installed with `uv <https://docs.astral.sh/uv/>`_ as standard, which is installed once per system with ``pip install uv``, or with the standalone installer from the `uv installation guide <https://docs.astral.sh/uv/getting-started/installation/>`_. Installing with pip works as well, with the pip commands in the comments below. Clone the repository and create the virtual environment ``.venv``:

.. code-block:: bash

   git clone https://github.com/mths-mhln/pyshockflow.git
   cd pyshockflow
   uv venv                         # pip: python -m venv .venv

Activate the virtual environment, once per terminal session:

.. code-block:: bash

   .venv\Scripts\activate          # Windows (PowerShell or cmd)
   source .venv/Scripts/activate   # Windows (Git Bash)
   source .venv/bin/activate       # macOS and Linux

If PowerShell refuses to run the activation script, allow local scripts once with ``Set-ExecutionPolicy -Scope CurrentUser RemoteSigned``. Install PyShockFlow in editable mode, together with the latest versions of its dependencies:

.. code-block:: bash

   uv pip install -e .             # pip: pip install -e .

Scripts are then run with ``python`` as usual. If a newer version of a dependency causes problems: the exact versions with which PyShockFlow was last tested are recorded in ``uv.lock``, and ``uv sync`` installs those.

The editable installation makes three packages importable from anywhere:

.. list-table::
   :header-rows: 1
   :widths: 22 78

   * - Package
     - Contents
   * - ``pyshockflow``
     - the solver: configuration file and input checks (``config.py``), pre-processing, boundary conditions, source terms, solver loop, output and restart (``driver.py``), ideal-gas and real-fluid models with the HEM speed of sound and viscosity (``fluid.py``), Roe-type fluxes (``advection_roe.py``), the exact Riemann solver of the Godunov scheme (``riemann_problem.py``), analytical reference solutions (``analytical_solutions.py``) and the post-processing (``post_processing.py``)
   * - ``fluid_properties``
     - a common interface to CoolProp (including REFPROP), FluidProp, look-up tables and FeOs
   * - ``benchmarking_tools``
     - timing of simulations

The T-s and p-h diagrams of the expansion paths come from thermoplot, which is installed as a dependency. Besides ``src/``, the repository contains ``numerical_experiments/``, with the example and thesis cases (:ref:`example-cases`), and ``test/``, with the automated tests.

Checking the installation
-------------------------

The installation is checked by running the regression tests from the root folder of the repository, and the integration tests from their own folder, since they read their reference data with paths relative to it:

.. code-block:: bash

   pytest test/regression_tests/test_cases.py
   pytest test/unit_tests
   cd test/integration_tests
   pytest test_fluid.py

The regression tests rerun a number of shock-tube and nozzle cases and compare the results with stored ones. The unit test checks that the step files of a run are assembled in the order of their iteration index. The integration tests compare the fluid model, among which the HEM speed of sound, with independent reference data. They use the HEOS backend of CoolProp, so that they run without REFPROP. The regression and integration tests also run on GitHub for every push to the main branch.

Building this documentation
---------------------------

The documentation is written with `Sphinx <https://www.sphinx-doc.org>`_ and is built from the ``docs`` folder:

.. code-block:: bash

   uv pip install -r docs/requirements.txt   # pip: pip install -r docs/requirements.txt
   cd docs
   make html

The pages are written to ``docs/build/html``. On Windows, ``make.bat html`` is used instead of ``make html``.
