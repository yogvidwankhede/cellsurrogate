# Research guide

What is open, what to try next, and where to plug it in.

## Start here

`make setup`, `make test`, then `make smoke` (a few minutes, writes to `build/`).
`make reproduce` rebuilds every committed result, figure and table; about three quarters of an hour
on an Apple M4 Max, mostly active learning and the robustness study. Stages can be run one at a time:

| Command | Writes |
|---|---|
| `python -m cellsurrogate.experiment` | `results/surrogate.json`, `results/raw/cells.npz` |
| `python -m cellsurrogate.active` | `results/active_learning.json`, `raw/active_learning.npz` |
| `python -m cellsurrogate.fidelity` | `results/dfn.json`, `raw/dfn.npz` |
| `python -m cellsurrogate.robustness` | `results/robustness.json`, `raw/robustness.npz` (the slowest stage after active learning) |
| `python -m cellsurrogate.speed` | `results/speed.json` |
| `python -m cellsurrogate.intervals` | `results/intervals.json` (needs the stages above) |
| `python -m cellsurrogate.figures` | `figures/*.png` |
| `python -m cellsurrogate.report` | tables in `README.md` and `REPORT.md` |

Every stage takes `--config`. Copy `configs/default.json`, change the sizes, seeds or models, and
give it its own `output` folder so committed results are not overwritten.

## Extension points

- **A new surrogate:** add an entry to `MODELS` in `cellsurrogate/experiment.py`, then name it in
  the config. It needs `fit(x, y)` and `predict(x) -> (mean, spread)`.
- **A new warning signal:** add it to `detector_scores` in the same file. Larger means more
  suspect.
- **A new acquisition rule:** add it to `STRATEGIES` in `cellsurrogate/active.py`.
- **A new simulator or parameter set:** `Simulator` in `cellsurrogate/simulate.py`.

## Open questions, most useful first

1. **Train on DFN instead.** Do the in-range error, the failure at faster rates and the value of a
   physics check survive when the teacher is DFN? Start: pass `Simulator("DFN")` to `dataset` in
   `experiment.py` and use a separate output folder. DFN solves are a few times slower than SPMe
   (see the speed table), and some cells will not solve.
2. **Multi-fidelity.** Learn the DFN minus SPMe difference from a few hundred DFN runs.
   `results/raw/dfn.npz` already holds 500 in-range and 497 faster-rate pairs: a first experiment
   needs no new simulation. Compare against training on those DFN curves alone.
3. **A depletion check that matches DFN.** The current estimate spreads the reaction uniformly,
   which is what DFN relaxes. Try a reaction-zone estimate, and score it on DFN collapse with
   `detect.auroc`. There are few DFN collapses in the current range, so sample faster or more
   starved cells first.
4. **Conformal scores that survive extrapolation.** The spread-normalised score breaks on
   collapsed cells. Try a score scaled by distance from training data or by the depletion margin,
   in `cellsurrogate/conformal.py`, and compare widths as well as coverage.
5. **Why does boundary sampling hurt so much?** Inspect `labelled_pool_rows` in
   `raw/active_learning.npz`. Test robust target scaling, or a mixture of boundary and random.
6. **Predict capacity and curve separately.** A classifier for early cut-off followed by
   regressors on each side may handle the sharp boundary better. SPMe gives the labels for free.
7. **Real data.** Public cycling data sets exist. Whether any matches this cell closely enough has
   not been checked here.

A setting to try in the robustness study is added under `robustness` in the config: any keyword
of `Simulator`, plus `floor` (PyBaMM concentration floors) and `models`.

## Before claiming anything

- This project has not done a literature search for surrogate failure detection on battery
  models. Do one before claiming novelty.
- The development set used to choose the depletion estimate (seed 100) must stay out of test
  results. Choose anything new on a fresh development seed.
