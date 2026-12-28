# cellsurrogate

A neural surrogate for battery discharge curves, a way to tell when it is wrong, and a check of
whether the failure it misses is real.

A 5-member ensemble learns voltage and capacity from PyBaMM's single particle model with
electrolyte (SPMe, Chen2020, 5 Ah) at 0.2C to 1.5C. It is then asked about 1.5C to 2.5C, rates it
never saw, where SPMe says many cells run out of electrolyte and deliver under half their capacity.

**The main finding is that most of that collapse does not survive the higher-fidelity
Doyle-Fuller-Newman (DFN) model.** SPMe drives the electrolyte concentration below zero, which is
not physical; DFN does not, and most of the same cells keep delivering charge.

![Three faster-rate cells: SPMe, DFN and the surrogate](figures/curves.png)

## Headline results

<!-- table:headline -->
| Quantity (surrogate: 5-member ensemble) | Value | 95% interval | Cells |
|---|---|---|---|
| Surrogate vs SPMe, in range (median curve error) | 0.07 mV | 0.07 mV to 0.08 mV | 500 |
| SPMe vs DFN, in range (median) | 3.9 mV | 3.5 mV to 4.3 mV | 500 |
| Faster rates: surrogate vs SPMe, cells SPMe does not collapse | 3.7 mV | 3.5 mV to 4.1 mV | 1614 |
| Faster rates: surrogate vs SPMe, cells SPMe collapses | 364 mV | 357 mV to 370 mV | 386 |
| Faster rates: share of cells that collapse in SPMe | 19.5% | 16.3% to 23.2% | 497 |
| Faster rates: share of the same cells that collapse in DFN | 1.4% | 0.7% to 2.9% | 497 |
| Physics check: AUROC for SPMe collapse | 0.9996 | 0.9993 to 0.9999 | 2000 |
| Physics check: SPMe collapses caught | 100.0% | 99.0% to 100.0% | 386 |
| Physics check: false alarms | 3.6% | 2.8% to 4.6% | 1614 |
| 90% bands: coverage of SPMe, in range | 89.2% | 86.2% to 91.6% | 500 |
| 90% bands: coverage of SPMe, faster rates | 55.5% | 53.4% to 57.7% | 2000 |
<!-- /table -->

Error is the root-mean-square voltage difference along one curve. Surrogate errors are medians over
3 model seeds. Intervals: bootstrap for medians and AUROC, Wilson for proportions. They cover
which cells were drawn, not a different training set or parameter set.

- **The average hides the failure.** Against SPMe, the surrogate is very accurate in range and
  mostly still close at faster rates, but wrong by hundreds of millivolts on cells SPMe collapses.
- **The training data cannot warn of it.** None of the 2,000 training cells collapses, so there is
  nothing to train a failure classifier on.
- **A textbook physics estimate predicts SPMe's collapse.** Steady-state electrolyte diffusion,
  with no fitted parameters and no simulation, beats ensemble disagreement and distance to the
  training data. It shares SPMe's assumptions, so it does **not** predict DFN collapse well.
- **The simulator is the larger error.** In range, SPMe differs from DFN by far more than the
  surrogate differs from SPMe. A better surrogate of SPMe would not help.

![Capacity against the physics depletion margin](figures/collapse_map.png)

## How it works

```mermaid
flowchart LR
  X["rate, diffusivities,<br/>electrolyte concentration"] --> P{"depletion margin<br/>above 0?"}
  P -- no --> A["abstain: run a DFN simulation"]
  P -- yes --> E["ensemble of 5"]
  E --> C["voltage curve, capacity,<br/>conformal band"]
  S["PyBaMM SPMe"] -. training data .-> E
  D["PyBaMM DFN"] -. higher-fidelity check .-> C
```

## What else was tried

Everything in this section is measured against SPMe, the training source.

**Surrogates** (curve error in mV). Physics inputs and a DeepONet change little about the failure.

<!-- table:accuracy -->
| Model | In range: median | In range: p95 | Faster: median | Faster: p95 | Faster, collapsed cells: median |
|---|---|---|---|---|---|
| Nearest neighbour | 8.9 | 30.6 | 88.5 | 515 | 269 |
| Quadratic ridge | 5.6 | 19.7 | 37.1 | 441 | 333 |
| Kernel ridge (Matern 5/2) | 0.33 | 8.6 | 34.2 | 439 | 330 |
| MLP ensemble | 0.07 | 0.34 | 5.9 | 433 | 364 |
| MLP ensemble + physics inputs | 0.05 | 0.32 | 5.2 | 438 | 360 |
| DeepONet ensemble | 0.19 | 0.75 | 5.2 | 436 | 365 |
<!-- /table -->

**Warning signals**, scored on faster-rate cells.

<!-- table:auroc -->
| Warning signal | AUROC, collapse | AUROC, error > 10 mV |
|---|---|---|
| Discharge rate alone | 0.850 | 0.881 |
| Rate / electrolyte concentration | 0.967 | 0.881 |
| Ensemble disagreement | 0.828 | 0.889 |
| Distance to training data (kNN) | 0.846 | 0.878 |
| Mahalanobis distance | 0.874 | 0.897 |
| Depletion margin (physics) | 1.000 | 0.964 |
| Classifier trained on 25 labelled faster cells | 0.926 |  |
| Classifier trained on 100 labelled faster cells | 0.993 |  |
| Classifier trained on 400 labelled faster cells | 0.999 |  |
| Classifier trained on 1000 labelled faster cells | 1.000 |  |
<!-- /table -->

**Uncertainty bands.** Split conformal bands calibrated in range lose their coverage at faster
rates, and likelihood-ratio weighting cannot help where the calibration data has no support. A few
labelled faster cells restore coverage, but see the cost in the right panel: bands for cells the
physics check calls depleted are far wider than any real voltage, which means "do not predict".

![Coverage and width after recalibration](figures/recalibration.png)

**Active learning.** Choosing cells by ensemble disagreement helps only at the largest budget
tried. Choosing cells near the predicted depletion boundary makes the surrogate much worse.

![Active learning](figures/active_learning.png)

## Quickstart

Python 3.12 is what CI uses. The smoke run takes a few minutes and writes to `build/`.

```bash
git clone https://github.com/yogvidwankhede/cellsurrogate
```

```bash
cd cellsurrogate
```

```bash
python -m venv .venv && . .venv/bin/activate
```

```bash
make setup
```

```bash
make test
```

```bash
make smoke
```

`make reproduce` reruns every number, figure and table from
[configs/default.json](configs/default.json).

## Speed

One CPU thread on an Apple M4 Max. The machine was shared and busy during timing, so read these
as rough.

<!-- table:speed -->
|  | One cell at a time (ms) | Batched, per cell (ms) |
|---|---|---|
| SPMe | 4.125 | 2.184 |
| DFN | 12.397 | 11.258 |
| Surrogate (5 members) | 0.054 | 0.003 |
| Depletion check | 0.210 | 0.062 |
| Speed-up over SPMe, surrogate alone | 77x | 645x |
| Speed-up over SPMe, check included | 16x | 33x |
<!-- /table -->

## Limits

- It learns a simulator, not real cells. No measured data is used anywhere.
- Isothermal, constant current, no ageing, one parameter set, four varied inputs.
- The depletion estimate is standard limiting-current reasoning, not a new method. Its
  concentration-dependent form was chosen after looking at a separate development set of
  faster-rate cells; the cells scored above were not used for that choice.
- The training source (SPMe) is a reduced model, and at faster rates it is often unphysical. The
  abstention, conformal and active-learning results describe how well a surrogate tracks SPMe,
  not how well it describes a cell. DFN is not ground truth either.
- SPMe is already cheap, so the speed-up is modest once the physics check is included.

## Read next

- [REPORT.md](REPORT.md): methods, all results, negative results.
- [RESEARCH.md](RESEARCH.md): open questions, next experiments and how to run them.

## Licence, citation and data

Code, figures and result files are Apache-2.0 ([LICENSE](LICENSE)). To cite, see
[CITATION.cff](CITATION.cff).

No measured or third-party data is committed: every file in `results/` comes from simulations
run here. The cell is PyBaMM's `Chen2020` parameter set (C.-H. Chen et al., J. Electrochem. Soc.
167, 080534, 2020), including the electrolyte properties PyBaMM takes from Nyman et al. (2008).
PyBaMM (BSD 3-Clause) is installed as a dependency; neither it nor its parameter files are copied
into this repository.
