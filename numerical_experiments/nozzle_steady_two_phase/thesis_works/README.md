# Thesis works

Code that regenerates the figures and tables of the thesis "Towards Turbine-Induced Expansion in
High-Temperature Heat Pumps" (M. Van Mechelen, TU Delft) from the runs of this folder
(`numerical_experiments/nozzle_steady_two_phase/`). Every script writes to an `output/` folder next to
it, which git ignores. The scripts never start a simulation, except `water_hammer.py` without `--plot-only`.

| Chapter | Script | Output |
|---|---|---|
| 4 | `chapter_4/water_hammer.py` | start-up of NA_9b with the `linear` and `isentropic_choked` initialization (`water_hammer_NA_9b.pdf`), and the numbers quoted in the text; runs both cases first (about 1 min each), or only plots with `--plot-only` |
| 5 | `chapter_5/make_chapter5.py` | every figure and table of Chapter 5 in one call, see below |

## Chapter 5

```
python thesis_works/chapter_5/make_chapter5.py                         # all, into chapter_5/output/
python thesis_works/chapter_5/make_chapter5.py --thesis-dir <path>/05_numerical_experiments   # copies figures/, tables/, latex/
python thesis_works/chapter_5/make_chapter5.py --steps ts tables       # only some steps
```

| File | Content |
|---|---|
| `cases.py` | the 18 cases: configuration file, reference data and their legend labels, sets of cases |
| `results.py` | loads the last step of every run and computes the numbers of `summary.csv` (definitions in its docstring) |
| `figures_ts.py` | T-s diagrams of the expansions on a Thermoplot background, without isolines, with quality isolines, or with all isolines |
| `figures_profiles.py` | pressure, phase fraction and Mach panels per case, and the sonic point and onset figure |
| `figures_convergence.py` | mass residual per set of cases, and the change over the last 10 % of the iterations |
| `tables.py` | the case table (`tab_cases.tex`), the two results tables (`tab_results_cioffi.tex`, `tab_results_tammone.tex`), the mass flow rates against the sources (`tab_mass_flow.tex`) and the configuration files as listings for the appendix (`appendix_config_files.tex`); reports cases whose configuration file changed since their run |
| `figures_latex.py` | the grouped figures as LaTeX figure environments (subfloats, labels, caption), one file per figure in `output/latex/` (`fig_ts_isentropes.tex`, `fig_pressure_cioffi.tex`, ...), to `\input` in the chapter; `figures_preview.tex` compiles them on their own. `--figure-prefix` sets the path of the figures as LaTeX sees them, `--ts-variant` the T-s diagram shown |
| `per_case.py` | standard figures of every case with the functions of `post_processing.py`, and `appendix_profiles.tex` |
| `style.py` | sizes, fonts and colours; legends are placed with `post_processing.place_legend` |

`summary.csv` holds every number per case, `numbers.md` the numbers quoted in the text. Cases without a
`Results.pik` are skipped and listed (stop a run once with Ctrl+C to assemble it). Wall-clock times are
read from `terminal_outputs/<set>/<case>.txt`, as written by
`python main.py inputs/config_files/<set>/<case>.ini > terminal_outputs/<set>/<case>.txt`.
