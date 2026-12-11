# Chapter 5 tools: context for an AI working in this folder

The scripts live in `thesis_chapter5/`, inside the case folder
`numerical_experiments/nozzle_steady_two_phase/`, because the configs, the reference data and
`Results/` they read are there; the prefix marks them as thesis-only, not part of the tool.
You work in `numerical_experiments/nozzle_steady_two_phase/` of PyShockFlow (MSc thesis of
Matthias Van Mechelen, TU Delft, "Towards Turbine-Induced Expansions in High-Temperature Heat
Pumps"). Chapter 5 verifies and validates the quasi-1D HEM nozzle tool of Chapter 4 on 18
configuration files. Your job is to turn finished runs into figures and one summary table, and
to report what the numbers say. The author rewrites all text by hand, so give facts and numbers,
not polished prose.

## Rules

- Never invent a number. Every value in the thesis comes from a run in `Results/`, a file in
  `verification_data/` or `validation_data/`, or a cited table of a paper. A missing value stays
  a visible TODO.
- Do not start or rerun simulations without the author's explicit OK (they take hours).
- Do not change the solver (`src/pyshockflow/`). Change only the scripts in `thesis_chapter5/`.
- Do not commit or push.
- The repo docs (`docs/source/*.rst`) describe the code; where docs and code disagree, report it.

## Files

| File | What it does |
|---|---|
| `cases.py` | case table: config, results folder, verification and validation files with legend labels; `REFERENCE_MASS_FLOW` to fill in |
| `postprocess_chapter5.py` | per case: pressure, Mach and phase-fraction profiles with reference data, residual and convergence histories (tool functions); for all cases: `Figures/thesis_chapter5/summary.csv` and `summary_table.tex` |
| `ts_isentropes.py` | T-s diagrams: computed expansion paths over their inlet isentropes, saturation dome, spinodals, metastable region (CO2; water and R134a) |
| `water_hammer.py` | Chapter 4 figure: NA_9b start-up with `linear` against `isentropic_choked`; runs both (~1 min with HEOS) and prints the quoted numbers |
| `chapter5_figures.py` | the compact figures and tables of the chapter draft: pressure of all cases in two multi-panel figures, convergence figure (`drift.csv`), results, mass flow and case tables, appendix with all configuration files; reads `summary.csv`, so run `postprocess_chapter5.py` first |
| `wall_times.csv` | `case,wall_time_min`, from the "Elapsed time" line of `terminal_outputs/<set>/<case>.txt`; merged into the table |

The chapter draft itself is in `12_thesis_report/05_numerical_experiments/` of the thesis folder, with
its own README (open points, numbers behind the text).

Run everything from `nozzle_steady_two_phase/` or anywhere: the scripts resolve paths themselves.

```
python thesis_chapter5/postprocess_chapter5.py            # all cases that have Results/<...>/Results.pik
python thesis_chapter5/postprocess_chapter5.py B1 B2 B3   # a subset
python thesis_chapter5/ts_isentropes.py                   # after the runs, so the isentropes end at the computed pressure
python thesis_chapter5/water_hammer.py --plot-only        # if Results/water_hammer/ exists
```

A run stopped with Ctrl+C assembles `Results.pik` as at `MAX_TIME`; a second Ctrl+C leaves only
step files, which `postprocess_chapter5.py` does not read (restart and stop it once to assemble).

## Case settings, from the configs (runs of 10 December 2026)

All: Roe-Arabi flux, first order, global time stepping, HEOS (CoolProp).

| Cases | Fluid | Area | Nodes | CFL | Init. | Entropy fix | Low-Mach fix | Two-phase c | k_s (um) | Right BC | Conv. check |
|---|---|---|---|---|---|---|---|---|---|---|---|
| L1, L5 friction | CO2 | planar | 250 | 0.8, 0.7 | linear | 0.2 | no | hem | 0 | transparent | 1e-5, 20 |
| L1, L5 smooth | CO2 | planar | 250 | 0.8, 0.5 | linear | 0.2 | no | hem | no friction | transparent | 1e-5, 20 |
| P1-P4 | CO2 | axisym. | 600 | 0.8 | linear | 0.2 | no | hem | 2 | outlet | 1e-5, 20 |
| B1-B3 | CO2 | planar | 400 | 0.8 | linear | 0.2 | no | hem | 2 | outlet | 1e-5, 20 |
| NA_6b, NA_7d, NA_9b | CO2 | planar | 400 | 0.4 | isentropic_choked | no | yes | wood | 6.2 | outlet | 1e-5, 20 |
| ZE_2a, ZE_10a | R134a | axisym. | 200 | 0.4 | isentropic_choked | no | yes | wood | 9.4 | outlet | 1e-5, 20 |
| MD_20d | water | axisym. | 200 | 0.4 | linear | no | yes | wood | 9.4 | transparent | 1e-5, 20 |
| MD_120a | water | axisym. | 200 | 0.4 | linear | no | yes | wood | 9.4 | transparent | 1e-5, 20 |

NA_7d also sets `TRIPLE_POINT_CLAMP_BOOL = True`. The author accepts B1-B3 on 400 nodes (Cioffi et
al. used 1600). The Nakagawa nozzles are rectangular: planar, with Tammone's mass flow rates
reproduced for a depth of 3.00 mm (Tammone's Table 3.4 calls all nozzles axisymmetric, which does not
hold for NA).

Known issues (December 2026):
- `inputs/nozzle_geometries/nozzle_zhu_elbel.csv` ends at x = 20.0 mm, but the nozzle ends at
  9.9 + 20.0 = 29.9 mm (Tammone Table 3.4); the ZE results are on a too short diverging section.
- `FluidReal.computeQuality_p_rho` returns 0 for every single-phase state, so that the tool's phase
  colours call vapour "liquid" and its liquid mass fraction is 1 in the vapour; `chapter5_figures.py`
  sets single-phase states from the side of the critical point instead.
- The mass flow rate at the nodes differs by 4 to 15 % between inlet, throat and outlet in the
  flashing cases (discretization error); compare ranges, not the throat value alone.

## Chapter 5 figure set (what the author wants)

Produce these for every case that has results; the author picks what goes in the thesis.

1. **T-s diagram of the expansions** (`ts_isentropes.py`), for the introduction of Chapter 5,
   as Cioffi et al. Fig. 7: the computed path of every case (solid) over its inlet isentrope
   (thin dashed), with the saturation dome, the spinodals and the metastable region shaded. The gap
   between path and isentrope is the entropy produced by friction and shocks. One figure for CO2
   (Lettieri, Petruccelli, Berana, Nakagawa), one for water and R134a (Moby Dick, Zhu and Elbel).
   Comment on where each expansion enters the dome (near or far from the critical point, vapour or
   liquid side) and how far into the metastable region a real expansion could go.
2. **Profiles per case** (`postprocess_chapter5.py`, last saved step), each with the nozzle contour:
   - pressure, with verification data (dashed) and validation data (markers);
   - Mach number, with the nodes coloured by phase;
   - phase fraction: liquid mass fraction for condensing expansions (s0 > s_crit: all cases of
     Cioffi et al.), with Cioffi's data for L1 and L5; vapour quality for flashing expansions
     (s0 < s_crit: all cases of Tammone). The script chooses by itself (`phase_change` column).
3. **Convergence per case**: `residuals.pdf` (RMS of dU/dt of mass, momentum and energy) and
   `convergence.pdf` (mass flow rate at inlet, throat and outlet, and the largest change of the mass
   flow rate and pressure profiles to the last saved step). Show one representative pair in the
   chapter, e.g. B1, and summarize the others in the table; show more where something is off
   (a residual plateau, an oscillation, a mass flow spread of more than ~1 %).
4. **Summary table** (`summary_table.tex`): nodes, iterations, wall time, residual drop, mass flow
   spread, computed against frictionless critical mass flow, deviation from the reference mass flow,
   and mean/max |dp|/p0 against verification and validation data.
5. **Other results worth a figure or a paragraph once everything has run** (propose, do not decide):
   - L1 and L5 with and without friction in one pressure plot: the effect of friction;
   - computed mass flow against the frictionless critical value and the measured one, for all cases
     in one bar or scatter plot: where the HEM under-predicts (ZE, Tammone up to 57 %);
   - exit Mach number with the HEM and with the Wood sound speed for NA and ZE (Eq. 4.9 check);
   - Berana: shock position against the measured slow pressure rise;
   - liquid side of the Moby Dick cases: the residual plateau and oscillations reported before
     (MD_20d ran 330 000 iterations); show it if it persists;
   - run time against number of nodes and CFL number, against the 10-minute target of Chapter 4.

## What to produce, in order

1. **Inventory.** For every case: does `Results.pik` exist, last iteration, simulated time.
   Report missing or unfinished runs first.
2. **Summary table.** Run `postprocess_chapter5.py`. Check per case:
   - residual drop (orders, mass equation) and whether the residual still falls at the end
     (look at `residuals.pdf`): a plateau far above round-off means an oscillating or unconverged run;
   - mass flow spread inlet-throat-outlet (`mdot_spread_pct`): at steady state it is ~0; more than
     ~1 % means not converged, whatever the convergence check said;
   - `mdot_tool_over_isentropic`: with friction the tool must stay below the frictionless HEM value;
   - `outlet_misclassified_eq49` and the two exit Mach numbers for NA and ZE (outlet boundary with
     the Wood sound speed): Chapter 4, Eq. (4.9), asks for this check;
   - pressure deviation against verification (1D HEM of Cioffi et al. or Tammone) and validation
     (experiments; there is no validation data for Petruccelli).
3. **Reference mass flow rates.** Fill `REFERENCE_MASS_FLOW` in `cases.py` with value and source.
   Known so far (verify against the papers before use):
   - L1 / L5: Romei and Persico mixture-model CFD 29.43 / 48.94, Cioffi HLL 29.41 / 48.50
     (Cioffi et al., Table 3; per unit depth of the planar nozzle).
   - NA: Tammone Table 3.8 (Romei and Persico 2D CFD with HEM, rough and smooth walls; 1D HEM
     isentropic, Richardson, Friedel).
   - ZE: Tammone Table 3.9 (experiment, HEM, DEM0); e.g. ZE-1 HEM isentropic 0.00804 kg/s. Map the
     config names (ZE_2a, ZE_10a, NA_6b, ...) to Tammone's case numbers (Tables 3.5-3.7) first.
   - Tammone finds the HEM underpredicts the ZE mass flow by up to 57 % (ZE-7); RMS relative error
     0.48 for the isentropic HEM against 0.067 for DEM0 with Richardson (Table 3.10).
4. **Wall-clock times** into `wall_times.csv` (from the author; the tool does not store them).
5. **T-s figure** with `ts_isentropes.py` once the runs exist (item 1 above). Commentary facts (cite the papers):
   the metastable region narrows towards the critical point; Tammone (p. 64): slight
   non-equilibrium in NA-6b, none in NA-9b because of its proximity to the critical point; Cioffi
   Sec. 3.3 is inconsistent on whether L1 or L5 is metastable: cite Lettieri et al. (2018) itself.
   The water spinodal at low temperature has a kink from the root search: trim or smooth it if it
   shows.
6. **Figures for the thesis.** Copy the PDFs the author picks to the thesis figure folder of
   Chapter 5, one figure per case (pressure with reference data; Mach and liquid mass fraction if
   time allows), and the residual/convergence pair of one representative case.

## Background the numbers will be read against

- Verification = same HEM equations, different scheme (Cioffi et al.: Rusanov/HLL, cell-centred,
  two-norm stop 1e-6). Deviations should be small and due to the scheme and the differences of
  Chapter 4, Table 4.4.
- Validation = experiments: deviations are dominated by the HEM itself (no metastability, no
  delayed flashing, no finite-rate phase change across shocks) and by friction modelling.
- Berana: slow measured pressure rise across the shock region. Candidates: dispersed shock from
  finite-rate phase change (Guha 1992, verify), shock train in a narrow duct (Matsuo et al. 1999,
  verify), tap spacing. Cioffi tuned k_s = 2 um for his schemes; Roe-Arabi is less dissipative, so
  a retune is a recommendation, not a task. Cioffi's grid study (Table 4, B3): 800 against 1600
  nodes differ 2.45 % in throat pressure.
- NA is friction dominated: 6.2 um on a 0.24 mm throat diameter is ~2.6 % relative roughness;
  Tammone uses two-phase multipliers (Friedel, Richardson, Gronnerud), the tool Haaland with the
  Beattie-Whalley viscosity.
- Liquid-inlet cases needed: low-Mach fix (Rieper 2011), Wood sound speed, no entropy fix,
  isentropic_choked initialization, CFL 0.4. That is a robustness finding for Chapter 5.

## Water hammer (Chapter 4)

`water_hammer.py` reproduces the figure and prints: largest initial mass flow rate of `linear`
(527 x choked), first surge (43.1 MPa = 4.73 p0 at iteration 50), Joukowsky rho*c*u at that node
(7.7 MPa), later surge (234 MPa near iteration 1450), and the largest pressure of
`isentropic_choked` (1.015 p0). These were obtained on main ea0c0a3 with HEOS; rerun if the
config of NA_9b changes.
