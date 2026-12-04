# PyShockFlow

PyShockFlow solves the quasi-1D Euler equations for the flow of an ideal gas or a real fluid through a duct of varying cross-section. It was originally developed for shock tubes, and has been extended to the steady flow through converging-diverging nozzles, including flashing and condensing two-phase flows. In the two-phase region, the equations are closed by the homogeneous equilibrium model (HEM), with thermophysical properties from NIST REFPROP through CoolProp. The equations are discretized with a finite-volume method, Roe-type numerical fluxes and explicit time marching to the steady state.

The documentation is published at [mths-mhln.github.io/pyshockflow](https://mths-mhln.github.io/pyshockflow/), and covers the installation, running a simulation, all inputs of the configuration file, the model and the post-processing. Its sources are in `docs/`, from which it is built locally with Sphinx:

```bash
uv pip install -r docs/requirements.txt   # pip: pip install -r docs/requirements.txt
cd docs
make html
```

after which the pages are found in `docs/build/html/index.html`.

## Installation

PyShockFlow requires Python 3.12 or newer, and is installed with [uv](https://docs.astral.sh/uv/) as standard, which is installed once per system with `pip install uv`, or with the standalone installer from the [uv installation guide](https://docs.astral.sh/uv/getting-started/installation/). Installing with pip works as well, with the pip commands in the comments below. Clone the repository and create the virtual environment `.venv`:

```bash
git clone https://github.com/mths-mhln/pyshockflow.git
cd pyshockflow
uv venv                         # pip: python -m venv .venv
```

Activate the virtual environment, once per terminal session:

```bash
.venv\Scripts\activate          # Windows (PowerShell or cmd)
source .venv/Scripts/activate   # Windows (Git Bash)
source .venv/bin/activate       # macOS and Linux
```

If PowerShell refuses to run the activation script, allow local scripts once with `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`. Install PyShockFlow in editable mode, together with the latest versions of its dependencies, and check the installation by running the automated tests:

```bash
uv pip install -e .             # pip: pip install -e .
pytest test/regression_tests/test_cases.py
cd test/integration_tests
pytest test_fluid.py
```

The integration tests are run from their own folder, since they read their reference data with paths relative to it. If a newer version of a dependency causes problems: the exact versions with which PyShockFlow was last tested are recorded in `uv.lock`, and `uv sync` installs those.

The dependencies are listed in `pyproject.toml`. Among them is [thermoplot](https://github.com/mths-mhln/thermoplot), for the T-s and p-h diagrams, of which the latest commit is installed, so git must be installed. While developing both, `uv pip install -e path/to/thermoplot` (pip: `pip install -e path/to/thermoplot`) replaces it by a local clone. Real-fluid and two-phase simulations with REFPROP require a REFPROP licence and installation, in a location where CoolProp can find it.

## How to run

A simulation is defined by a configuration file (`.ini`) and a geometry file (`.csv`), and is run from a short script in the folder that contains them:

```python
from pyshockflow import Config, Driver

config = Config(configFilePath="inputs/config_files/lettieri/L1_smooth.ini")
driver = Driver(config=config)
driver.solve()
```

The results are written to `Results/<RESULTS_SUBDIRECTORY_NAME>/Results.pik`, and are plotted with the functions in `pyshockflow.post_processing`. The folders in `test/regression_tests/` are the smallest complete examples, and `numerical_experiments/nozzle_steady_two_phase/` contains the two-phase nozzle cases, together with `main.py` and `postprocess.py`.

## Contribution guidelines

- Verify modifications with detailed test cases.
- Make sure that the regression tests still pass, and extend them if needed.

## Authors

- Francesco Neri, TU Delft, original PyShockFlow
- Matteo Pini, TU Delft, original PyShockFlow
- Matthias Van Mechelen, nozzle and two-phase extensions (MSc thesis *Towards Turbine-Induced Expansion in High-Temperature Heat Pumps*, TU Delft, 2026)

## References

[1] E. F. Toro, *Riemann Solvers and Numerical Methods for Fluid Dynamics*, Springer, 2009.

[2] S. Arabi, J.-Y. Trépanier and R. Camarero, "A simple extension of Roe's scheme for real gases", *Journal of Computational Physics* 329, 16-28, 2017.

[3] A. Cioffi, A. Bergamin, R. Agromayor and F. Haglind, "A hyperbolic one-dimensional model for two-phase flows in converging-diverging nozzles", *Journal of Turbomachinery* 148(3), 031017, 2025.

[4] S. D'Alessandro, M. Pizzarelli and F. Nasuti, "A hybrid real/ideal gas mixture computational framework to capture wave propagation in liquid rocket combustion chamber conditions", *Aerospace* 8(9), 250, 2021.
