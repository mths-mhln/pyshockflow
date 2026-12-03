# Apply patch: updated CoolPropAbstractState_v2 (`coolprop_interface.py`)

## What this is
`CoolPropAbstractState_v2` (in `src/fluid_properties/coolprop_interface.py`) and `CoolPropAbstractState` in the
vendored thermoplot copy (`src/thermoplot/coolprop_interface.py`) were the same class, and a third copy lives in
CHPC (a heat pump cycle tool). The three copies were merged and three shared bugs were fixed.
`coolprop_interface.patch` changes two files:
- `src/fluid_properties/coolprop_interface.py`: the class `CoolPropAbstractState_v2` keeps its name and stays in
  this file, but its code is replaced by the merged version. Its code is now identical to `CoolPropAbstractState`
  in thermoplot (`src/thermoplot/coolprop_interface.py`) and in CHPC, apart from the class name, and a two-line
  comment above the class says so. The comment names the module `thermoplot.coolprop_interface` rather than the
  path, since the installation task (see the end of this file) replaces the copy `src/thermoplot/` by the
  installed thermoplot package. Every package keeps its own copy of the class. Everything above the class
  (`CoolPropFluid`, `CoolPropAbstractState`, the imports) is untouched.
- `src/thermoplot/coolprop_interface.py` is replaced by the merged version, identical to the current thermoplot.

Changes in behaviour compared to the current `CoolPropAbstractState_v2` (also in `COMMIT_MSG.txt`):
- Tuple calls, e.g. `FP.PropsSI(("A", "D", "Cpmass"), ...)` in `src/pyshockflow/fluid.py`, update the AbstractState
  once per point instead of once per property (new method `_extract_multiple`). Identical results, approx. 2-5x
  faster for 2-4 properties.
- Phase imposition with the PropsSI syntax `"T|liquid"` / `"T|gas"` (new, from thermoplot). Calls without `|` are
  unaffected.
- Fluid constants (`Tcrit`, `Pcrit`, `Dcrit`, `Tmax`, `M`, `Ttriple`) inside a tuple now return the full tuple.
  Previously the call returned only the first constant. New helper `_constant_value`, set `_CONSTANT_PROPS`.
  pyshockflow does not call it that way.
- `_critical_value`: a quality input (Q) is explicitly never considered critical. Previously this happened through
  a silently caught error. Results unchanged.
- `_update_one` docstring no longer mentions a cache that does not exist.

Already verified on a clean clone of this repo (commit 794dbd2) with this repo's `.venv` (CoolProp 6.8.0):
`test/integration_tests/test_fluid.py` passes before and after the patch (5 passed, same single warning), and the
new `CoolPropAbstractState_v2` gives bit-identical results to the current one for all call types pyshockflow uses
(CO2, R1234ze(E), Water). The patch also applies cleanly to the later commit 5c58f0a (checked on 2026-12-03).

## Steps
1. Run `git status`. The two files above must have no uncommitted changes; if they have, stop and ask me.
   Other uncommitted changes (e.g. in `src/pyshockflow/post_processing.py` or under `numerical_experiments/`) are
   unrelated: leave them alone and do not stage them.
2. Dry run: `git apply --check patch_coolprop_interface/coolprop_interface.patch`
   If it fails, stop and report the error. Do not edit the files by hand.
3. Apply: `git apply patch_coolprop_interface/coolprop_interface.patch` (only changes the working tree, no commit).
4. Verify, and report the output of each:
   - From `test/integration_tests/` (the reference data paths are relative to that folder):
     `python -m pytest test_fluid.py -q` → expected `5 passed`.
   - `python -c "from fluid_properties.coolprop_interface import CoolPropAbstractState_v2 as C; print(C.__module__, hasattr(C, '_extract_multiple'))"`
     → expected `fluid_properties.coolprop_interface True`.
   - `python -c "import fluid_properties.fluid_properties as FP; a = FP.AbstractState_v2('REFPROP', 'CO2'); print(a.PropsSI(('T', 'Tcrit'), 'P', 5e6, 'Q', 0))"`
     → expected `(array(287.43392381), 304.1282)`. The old code printed only `304.1282`.
   - Optional: if there is a short numerical experiment that uses the `abstractstate_v2` fluid mode, run it and
     compare with an earlier result. It should be identical, only faster.
5. Do not commit and do not push. Report back and leave the changes for me to review.
6. Only after I approve: `git add src/fluid_properties/coolprop_interface.py src/thermoplot/coolprop_interface.py`,
   then `git commit -F patch_coolprop_interface/COMMIT_MSG.txt`, then delete the folder `patch_coolprop_interface/`
   (it must not be committed).

## Afterwards
`patch_installation/INSTRUCTIONS.md` makes uv the standard installation and replaces the copy `src/thermoplot/` by
the installed thermoplot package. Do it only after this patch is committed: this patch changes a file in that copy,
and with the patch applied the copy matches thermoplot, which the installation task checks before deleting it.
