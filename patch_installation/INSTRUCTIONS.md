# Task: uv as standard installation, thermoplot as a dependency (pyshockflow)

This folder holds a task, not a patch: carry out the steps in "The task" below in this repository. The section
"Findings for pyshockflow" was checked in advance (2026-12-03, at commit 5c58f0a): verify it as you go, but it tells
you what to expect at every step. CHPC, a sister project, already went through the same task.

## Before starting
1. `patch_coolprop_interface/` must be applied and committed first (see its INSTRUCTIONS.md). If the last commit
   that changed `src/thermoplot/coolprop_interface.py` is not that patch, stop and ask me.
2. Run `git status`. This task changes line 14 of `src/pyshockflow/post_processing.py` (see step 2 below). If that
   file has uncommitted changes, stop and ask me to commit them first. Other uncommitted changes are unrelated:
   leave them alone and do not stage them.
3. Run the tests once in the current `.venv`, before changing anything, as reference: from the root folder
   `python -m pytest test/regression_tests/test_cases.py -q`, and from `test/integration_tests/`
   `python -m pytest test_fluid.py -q`. Failures in this run were already there and are not caused by the newer
   versions of step 6. After step 4, `.venv` no longer has thermoplot (the copy in `src/` is gone), so this
   reference run is only possible now.

## The task
Task: make uv the standard installation method of this project, with pip as an alternative, both installing
the latest versions of all dependencies; install thermoplot as a dependency instead of a copy; document
this in the README and other installation docs.

Policy
- An installation (uv or pip) installs the latest version of every dependency, so pyproject.toml lists
  dependencies without version limits.
- uv.lock stays in the repository as the record of the exact versions with which the project was last
  tested. It is not used for the installation; `uv sync` installs those versions as a fallback when a newer
  version causes problems.

Background on thermoplot
- thermoplot is a separate package: https://github.com/mths-mhln/thermoplot (local clone:
  d:\nexus\02_learning\00_university_education\04_MSc_TUDelft\05_thesis_nexus\08_thermoplot; its README
  follows the same installation structure as below). It exports thermoplot, thermoplot_cached,
  configure_matplotlib and Config; submodules such as thermoplot.thermoplot and thermoplot.config stay
  importable.
- Another project lists it in pyproject.toml as "thermoplot @ git+https://github.com/mths-mhln/thermoplot".
  uv and pip both understand this and install the latest commit (git must be installed).
  `uv add --raw "<that string>"` writes it; without --raw, uv stores the repository under
  [tool.uv.sources], which pip ignores.

Steps
1. Read pyproject.toml, uv.lock, README.md and other installation docs (e.g. docs/source/installation.rst,
   docs/requirements.txt) before changing anything.
2. Version limits: remove every version limit (==, >=, <, ~=, ...) from [project] dependencies,
   [dependency-groups] and requirements files, e.g. "coolprop==6.8.0" -> "coolprop". Keep requires-python
   and [build-system] requires. Before removing an exact pin (==), check git log/blame for a reason and
   report it.
3. Build system: if pyproject.toml has no [build-system], add
       [build-system]
       requires = ["setuptools>=61"]
       build-backend = "setuptools.build_meta"
   Without it, `uv sync` does not install the project itself (and removes an earlier editable install).
   Check that `uv pip install -e .` succeeds; with several top-level modules or packages in a flat layout,
   setuptools auto-discovery fails, then configure [tool.setuptools] (packages / py-modules) explicitly.
4. Thermoplot:
   - If the project contains a copy of thermoplot (e.g. src/thermoplot/) or adds it to sys.path: diff the
     copy against the thermoplot repository. If the copy has changes that thermoplot lacks, STOP and report
     them; delete nothing. Otherwise remove the copy and the sys.path lines, and run
         uv add --raw --no-sync "thermoplot @ git+https://github.com/mths-mhln/thermoplot"
     Imports such as `from thermoplot.thermoplot import thermoplot_cached` keep working.
   - If the project does not use thermoplot, skip this step.
5. Run `uv lock` (without --upgrade, so uv.lock keeps the tested versions where possible).
6. Test with the latest versions in a temporary virtual environment outside the repository, leaving .venv
   untouched: install the project into it with `uv pip install -e .` and run the tests (or, if those take
   very long, a representative example). If everything passes, run `uv lock --upgrade` so uv.lock records
   the latest versions as tested; otherwise keep uv.lock and report which test fails with which package
   version. Delete the temporary environment afterwards.
7. README and installation docs: replace the installation section with this structure (adapt project name,
   URL, folder and entry script; keep the rest of the document as it is):

   <Project> is installed with [uv](https://docs.astral.sh/uv/) as standard, which is installed once per
   system with `pip install uv`, or with the standalone installer from the
   [uv installation guide](https://docs.astral.sh/uv/getting-started/installation/). Installing with pip
   works as well, with the pip commands in the comments below. Clone the repository and create the
   virtual environment `.venv`:

   ```bash
   git clone <url>
   cd <folder>
   uv venv                         # pip: python -m venv .venv
   ```

   Activate the virtual environment, once per terminal session:

   ```bash
   .venv\Scripts\activate          # Windows (PowerShell or cmd)
   source .venv/Scripts/activate   # Windows (Git Bash)
   source .venv/bin/activate       # macOS and Linux
   ```

   If PowerShell refuses to run the activation script, allow local scripts once with
   `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`. Install <project> in editable mode, together
   with the latest versions of its dependencies, after which scripts are run with `python` as usual:

   ```bash
   uv pip install -e .             # pip: pip install -e .
   python <entry script>
   ```

   If a newer version of a dependency causes problems: the exact versions with which <project> was last
   tested are recorded in `uv.lock`, and `uv sync` installs those.

   Also:
   - give every other uv command in the docs its pip equivalent in a comment
     (e.g. `uv pip install -r docs/requirements.txt   # pip: pip install -r docs/requirements.txt`), and
     replace `uv run <cmd>` by `<cmd>` run in the activated environment;
   - in the dependency list, state that the dependencies are installed in their latest versions and that
     the exact versions with which the project was last tested are recorded in uv.lock;
   - if thermoplot is a dependency: state that the latest thermoplot commit is installed, that git must be
     installed, and that `uv pip install -e path/to/thermoplot` (pip: `pip install -e path/to/thermoplot`)
     replaces it by a local clone while developing both.
8. Do not commit. Report what changed, what you stopped on and the test results, and propose a commit
   message.

## Findings for pyshockflow

### Step 2: version limits
- `coolprop==6.8.0` was added in 1df08c5 (2026-05-22, "Set up UV environment"). Neither that commit message nor
  the docs give a reason: `docs/source/installation.rst` only names the version. The latest CoolProp is 8.1.0.
  `CoolPropAbstractState_v2` gave identical results under CoolProp 6.8 and 7.x when it was merged, and the same
  class runs in CHPC under CoolProp 8.0 and 8.1. The rest of the CoolProp code in pyshockflow (`CoolPropFluid`,
  `CoolPropAbstractState` in `src/fluid_properties/coolprop_interface.py`, the PropsSI calls in
  `src/pyshockflow/fluid.py`) has not been checked with a newer CoolProp, so the tests of step 6 decide.
- `numpy==2.2.1` was added in 4e97984 (2026-06-04, "previous commit did not include everything").
  `docs/source/installation.rst` gives the reason: "NumPy is pinned to 2.2.1, since the post-processing still
  relies on `numpy.compat`". The latest numpy (2.5.5) no longer has `numpy.compat`. Its only use is
  `from numpy.compat import Path` in `src/pyshockflow/post_processing.py:14`, and `numpy.compat.Path` is
  `pathlib.Path`. Replace that line by `from pathlib import Path`, or delete it if `pathlib.Path` is already
  imported there. The pin is then no longer needed. Remove the sentence about it from installation.rst.
- Other limits to remove: the remaining `>=` dependencies, `ruff>=0.15.16` in `[dependency-groups] dev`, and
  `sphinx>=7.0` and `sphinx-rtd-theme>=2.0` in `docs/requirements.txt`. Leave `[tool.uv.workspace]` as it is.

### Step 3: build system
- pyproject.toml has no `[build-system]`, so add it. `src/` holds the packages `pyshockflow` and
  `fluid_properties`, the namespace package `benchmarking_tools` (no `__init__.py`; imported as
  `from benchmarking_tools.timing import Timer` in `numerical_experiments/nozzle_steady_two_phase/main.py`), the
  thermoplot copy (removed in step 4) and the gitignored build output `00_pyshockflow_fork.egg-info`.
- installation.rst says the editable installation makes these packages importable. After step 4, check that the
  three remaining ones still are, in the temporary environment and from a folder outside the repository:
  `python -c "import pyshockflow, fluid_properties, benchmarking_tools.timing"`.
- `src/fluid_properties/setup.py` is a leftover of the original FluidProperties package. Leave it.

### Step 4: thermoplot
- Copy versus thermoplot: `config.py`, `isolines.py`, `labelling.py`, `thermoplot.py` and `utils.py` are identical
  to thermoplot commit 908ede7 (2026-11-12). After patch_coolprop_interface, `coolprop_interface.py` is identical
  to the current thermoplot. A diff against the current thermoplot therefore shows thermoplot's later changes
  (spinodals, isoline and label changes, imports as `thermoplot.xxx`), not changes that the copy has and thermoplot
  lacks. Check this against 908ede7, e.g. `git -C <thermoplot clone> show 908ede7:src/isolines.py`. Before
  5e57918, thermoplot's modules were directly in `src/`.
- Only `src/thermoplot/__init__.py` differs: it has a `sys.path.append` line and extra exports
  (`draw_isolines_labeled`, the isoline functions, `extract_critical_point`, `CoolPropAbstractState`). These all
  stay importable from the submodules of the installed thermoplot. pyshockflow imports only from submodules, in
  `src/pyshockflow/post_processing.py:26-27` and in
  `test/integration_tests/scripts/generate_data_test_fluid/generate_data_test_fluid.py:16-18`. No stop is
  expected here.
- `sys.path` lines: the one in `src/thermoplot/__init__.py` goes with the copy. Keep the one in
  `src/fluid_properties/__init__.py`, which is not related to thermoplot: `src/fluid_properties/fluid_properties.py`
  relies on it (`from coolprop_interface import ...`). Also keep `sys.path.insert` in `docs/source/conf.py`, which
  Sphinx uses for the API pages. Both `sys.path` lines added a folder with a `coolprop_interface.py`, so that bare
  import could pick up thermoplot's copy depending on the import order. Removing the copy removes this ambiguity.
- The current thermoplot requires `show_spinodal` in every config file. All 11 `[THERMOPLOT SETTINGS]` files in
  this repository have it.
- The T-s diagram backgrounds change slightly (isoline ends, label positions), because the current thermoplot is
  newer than the copy. In CHPC, 0.3-1.3 % of the pixels of the diagrams changed, and the plotted processes were
  unaffected.

### Step 6: tests
- Use Python 3.12 (`.python-version`) for the temporary environment: `uv venv <folder> --python 3.12`.
- Run `pytest test/regression_tests/test_cases.py` from the root folder, and `pytest test_fluid.py` from
  `test/integration_tests/`. test_fluid.py opens its reference data with paths relative to that folder
  (`data/test_fluid/...`), so from the root folder it fails with FileNotFoundError. Write it that way in the docs
  too: README and installation.rst currently say to run both from the root folder.
- The integration tests and the T-s diagrams need REFPROP. Compare failures with the reference run of
  "Before starting".

### Step 7: docs
- `README.md`: the docs build block (line 8, `uv pip install -r docs/requirements.txt`), the section
  "Installation" (lines 15-34, including the `uv run pytest` lines), and the dependencies or requirements it
  mentions. Project name PyShockFlow, URL https://github.com/mths-mhln/pyshockflow.git, folder `pyshockflow`.
  As entry script, the tests of "Checking the installation" fit better than a single script, since a simulation
  is run from a script in its own case folder.
- `docs/source/installation.rst`, in reStructuredText (`.. code-block:: bash`):
  - Requirements: replace "CoolProp 6.8.0" and the numpy pin sentence by the latest-versions statement, and add
    the thermoplot item.
  - Installing the tool: use the same structure as README.
  - The table: the editable installation now makes three packages importable. thermoplot is installed as a
    dependency, so move it from the table to a sentence.
  - Checking the installation: `uv run pytest` becomes `pytest`, with the `cd` of test_fluid.py.
  - Building this documentation: add the pip comment.
- Examples of the finished structure: the README of thermoplot (local clone above) and of CHPC.

### Step 8: report
Also mention that the existing `.venv` no longer has thermoplot after this change.
`uv pip install -e .` in `.venv` installs it again, but that also upgrades CoolProp and numpy to their latest
versions in `.venv`.

Do not commit this folder (`patch_installation/`), and delete it once the task is committed.
