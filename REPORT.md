# Telling when a battery surrogate is wrong, and whether the failure is real

## Summary

A neural ensemble trained on PyBaMM SPMe discharges at 0.2C to 1.5C is accurate in range and fails
badly on part of the 1.5C to 2.5C range, where SPMe predicts that cells deliver a small fraction of
their capacity. A parameter-free electrolyte depletion estimate identifies those cells in advance.
Re-simulating the same cells with the Doyle-Fuller-Newman (DFN) model shows that SPMe greatly
overstates it: the same cells mostly lose capacity in DFN too, but far less. The practical lesson: warning signals, uncertainty bands
and active learning were all measured against a simulator that is unreliable exactly where they
were being tested.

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

## 1. Setup

- **Cell.** Chen2020 parameters [1], 5 Ah, isothermal, constant-current discharge to the lower
  voltage limit.
- **Models.** SPMe [2] as the training source and DFN [3] as the check, both in PyBaMM [4].
- **Inputs.** Discharge rate, negative and positive particle diffusivity (0.3x to 3x), electrolyte
  concentration (500 to 1500 mol/m³), sampled uniformly.
- **Outputs.** Voltage at 50 equal fractions of the discharge, and delivered capacity.
- **Sets.** 2,000 training, 300 calibration, 500 test (0.2C to 1.5C); 2,000 far and a pool for
  active learning (1.5C to 2.5C). Each has its own seed in `configs/default.json`.
- **Collapse.** Capacity below 2.5 Ah. No training cell collapses.
- **Ensemble.** Five small MLPs on standardised outputs [5]. Spread between members is the
  uncertainty signal.

## 2. Surrogates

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

The MLP ensemble is far ahead of the classical baselines in range. Adding the depletion margin as
an input, or using a DeepONet [6], does not remove the failure at faster rates: every model is
wrong by hundreds of millivolts on collapsed cells, because none has seen one.

## 3. Warning signals

The **depletion margin** solves quasi-steady electrolyte diffusion with the reaction spread
uniformly through each electrode, using the concentration-dependent diffusivity of the parameter
set. It is the lowest electrolyte concentration divided by the initial one. It has no fitted
parameters. This is standard limiting-current reasoning and is not claimed as new.

How it was chosen matters. A first version with constant diffusivity was tried on a separate
development set of 1,000 faster-rate cells (seed 100) and separated collapsing cells poorly. The
concentration-dependent version was adopted on the strength of that development set. The cells
scored here (seed 4) played no part.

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

<!-- table:abstention -->
| Abstain when | Abstains, in range | Abstains, faster | Collapses caught | False alarms | p95 error on accepted (mV) |
|---|---|---|---|---|---|
| Discharge rate alone | 1% | 100% | 100% | 100% | none accepted |
| Ensemble disagreement | 1% | 68% | 100% | 61% | 5.0 |
| Distance to training data (kNN) | 1% | 93% | 100% | 92% | 1.6 |
| Mahalanobis distance | 2% | 82% | 100% | 77% | 2.3 |
| Depletion margin (physics) | 0% | 22% | 100% | 4% | 25.9 |
<!-- /table -->

Thresholds for the learned signals are the 99th percentile on in-range calibration cells. The
depletion margin uses zero.

![Risk against coverage](figures/risk_coverage.png)

- The margin is much the best detector of SPMe collapse, and a supervised classifier needs
  hundreds of labelled faster-rate cells to match it.
- It is a poor general error bar. About a fifth of the cells it accepts are still wrong by more
  than 10 mV. Distance-based rules accept far fewer cells, and those they accept are good.

## 4. Uncertainty bands

Bands are split conformal on the ensemble spread, with one score per curve, so coverage means the
whole curve lies inside the band.

<!-- table:conformal -->
| Setting | Method | Coverage (nominal 90%) | Median half-width (mV) |
|---|---|---|---|
| In range | split | 89% | 0.50 |
| Tilted within range | split | 86% | 0.58 |
| Tilted within range | weighted | 89% | 0.62 |
| Faster rates | split | 56% | 19.4 |
| Faster rates, after physics abstention | split | 71% | 12.7 |
| Faster rates | weighted | trivial: 100% of bands are infinite | infinite |
<!-- /table -->

Weighted conformal prediction [7] corrects a shift that stays within the training range. At faster
rates the calibration and test distributions do not overlap, the likelihood ratio is infinite, and
every weighted band is infinite. That is the correct answer and a useless one.

<!-- table:recalibration -->
| Labelled faster cells | Quantile | Coverage | Coverage, collapsed | Half-width, physics-safe (mV) | Half-width, physics-depleted (mV) | Draws with infinite bands |
|---|---|---|---|---|---|---|
| 20 | one | 90% | 52% | 1050 | 4037 | 0% |
| 20 | per physics group | 96% | 100% | 37.6 | infinite | 22% |
| 50 | one | 90% | 53% | 1252 | 4814 | 0% |
| 50 | per physics group | 92% | 93% | 29.2 | 1800886 | 3% |
| 100 | one | 91% | 54% | 967 | 3717 | 0% |
| 100 | per physics group | 92% | 91% | 28.0 | 1211653 | 0% |
| 200 | one | 91% | 54% | 967 | 3717 | 0% |
| 200 | per physics group | 92% | 91% | 27.9 | 880543 | 0% |
| 400 | one | 91% | 54% | 959 | 3689 | 0% |
| 400 | per physics group | 92% | 91% | 27.6 | 852675 | 0% |
<!-- /table -->

![Coverage and width after recalibration](figures/recalibration.png)

Recalibrating on labelled faster-rate cells restores average coverage. A single quantile does it
by covering safe cells with very wide bands and still misses almost half of the collapsed ones.
One quantile per physics group gives much tighter bands on safe cells. Its bands on depleted cells
are hundreds to thousands of volts wide, because the ensemble spread is tiny exactly where its error is huge. A
normalised conformity score cannot express that; treat those cells as abstentions.

## 5. Active learning

Starting from the in-range training set, labelled faster-rate cells are added from a pool of 4,000.
Three seeds, medians shown.

<!-- table:active -->
| Acquisition | Labels | Faster: median (mV) | Faster: p95 (mV) | Collapsed: median (mV) | Collapse recall of the surrogate |
|---|---|---|---|---|---|
| Random | 0 | 6.3 | 437 | 365 | 0% |
| Random | 100 | 4.0 | 384 | 164 | 86% |
| Random | 400 | 2.3 | 178 | 67.6 | 97% |
| Ensemble disagreement | 0 | 6.3 | 437 | 365 | 0% |
| Ensemble disagreement | 100 | 13.3 | 430 | 118 | 84% |
| Ensemble disagreement | 400 | 7.9 | 133 | 53.0 | 99% |
| Physics boundary | 0 | 6.3 | 437 | 365 | 0% |
| Physics boundary | 100 | 53.9 | 1199 | 826 | 7% |
| Physics boundary | 400 | 20.3 | 1305 | 637 | 99% |
| Random, physics inputs | 0 | 5.0 | 438 | 361 | 0% |
| Random, physics inputs | 100 | 3.0 | 360 | 165 | 84% |
| Random, physics inputs | 400 | 1.7 | 155 | 59.2 | 98% |
<!-- /table -->

![Active learning](figures/active_learning.png)

Negative results. Disagreement sampling has a worse median error than random at every budget. It
is worse on the 95th percentile at small budgets and ahead only at the largest. Sampling nearest the predicted depletion boundary is much
worse than not adding data at all: the cells with margin near zero mostly do not collapse, so the
first hundred labels contain no collapsed cell, and error on the rest of the range grows. Why the
error grows that much was not investigated.

## 6. How real is the collapse? The DFN check

<!-- table:dfn -->
|  | In range | Faster rates |
|---|---|---|
| SPMe vs DFN, mV (median / p95) | 3.9 / 10.4 | 21.0 / 436 |
| Surrogate vs SPMe, mV | 0.07 / 0.31 | 6.5 / 434 |
| Surrogate vs DFN, mV | 3.9 / 10.4 | 23.1 / 58.7 |
| Collapsed cells: SPMe / DFN / both | 0 / 0 / 0 | 97 / 7 / 7 |
| Cells compared | 500 | 497 |
<!-- /table -->

![SPMe, DFN and the surrogate on three cells](figures/curves.png)

Most cells that SPMe collapses deliver more than half their capacity in DFN, though less than
other cells (table below). In SPMe the
electrolyte concentration falls below zero, which is impossible; in DFN it approaches zero and the
reaction moves elsewhere in the electrode. A mesh three times finer with tighter tolerances:

<!-- table:mesh -->
| 10 cells only SPMe collapses | Capacity (Ah) | Lowest electrolyte / initial |
|---|---|---|
| SPMe, default mesh | 0.11 to 2.45 | -0.086 to -0.020 |
| SPMe, 3x mesh | 0.11 to 3.20 | -0.093 to -0.018 |
| DFN, default mesh | 2.52 to 4.34 | 0.000 to 0.000 |
| DFN, 3x mesh | 2.54 to 4.35 | 0.000 to 0.000 |
<!-- /table -->

Deeply collapsed SPMe cells do not move with refinement. Borderline ones do.

That check covered ten cells. `cellsurrogate/robustness.py` repeats the whole comparison on all
500 faster-rate cells under each setting below.

<!-- table:robustness -->
| Setting | SPMe collapses | DFN collapses | Both collapse | SPMe cells that change side | DFN cells that change side |
|---|---|---|---|---|---|
| Default settings | 97 of 500 | 7 of 497 | 7 | +0 / -0 | +0 / -0 |
| Solver tolerances 1e-9 | 97 of 500 | 7 of 500 | 7 | +0 / -0 | +0 / -0 |
| SciPy BDF instead of SUNDIALS | 97 of 500 | not run |  | +0 / -0 |  |
| Mesh 2x (cell and particles) | 96 of 500 | 6 of 500 | 6 | +0 / -1 | +0 / -1 |
| Mesh 4x through the cell, 2x particles | 96 of 500 | 6 of 500 | 6 | +0 / -1 | +0 / -1 |
| Lower cut-off 2.0 V | 67 of 500 | 7 of 497 | 7 | +0 / -30 | +0 / -0 |
| Lower cut-off 3.0 V | 109 of 500 | 23 of 500 | 23 | +12 / -0 | +16 / -0 |
| PyBaMM concentration floors lower | 98 of 500 | 7 of 496 | 7 | +1 / -0 | +0 / -0 |
| PyBaMM concentration floors higher | 84 of 500 | 7 of 497 | 7 | +0 / -13 | +0 / -0 |
<!-- /table -->

<!-- table:dfn_on_collapses -->
| DFN capacity (Ah, default settings) | Cells | Minimum | 5% | Median | 95% | Maximum |
|---|---|---|---|---|---|---|
| Cells SPMe collapses | 97 | 1.76 | 2.46 | 3.39 | 4.29 | 4.44 |
| Cells SPMe does not collapse | 400 | 2.56 | 3.67 | 4.82 | 4.93 | 4.97 |
<!-- /table -->

<!-- table:thresholds -->
| Collapse defined as capacity below | SPMe | DFN | Cells |
|---|---|---|---|
| 0.5 Ah | 73 | 0 | 497 |
| 1.5 Ah | 91 | 0 | 497 |
| 2.5 Ah | 97 | 7 | 497 |
| 3.5 Ah | 113 | 67 | 497 |
| 4.0 Ah | 132 | 112 | 497 |
<!-- /table -->

- **Severity, not existence.** DFN agrees that these are the weak cells: they deliver less than
  the others. The ratio between the two models' collapse counts is large at 2.5 Ah and shrinks as
  the threshold rises towards a typical capacity, so no single "collapse rate" should be quoted
  without its threshold.

- **Numerics.** Tighter tolerances, an integrator that does not use SUNDIALS (SciPy BDF, SPMe
  only) and finer meshes change the counts by at most one cell per model, although a few
  individual SPMe capacities move by up to 0.8 Ah. The handful of DFN solves that fail at default
  settings succeed with tighter tolerances, and none of them collapses.
- **Cut-off.** Every solved discharge ends at the lower voltage limit, so the limit matters. A
  lower one lets SPMe's starved cells run on; a higher one catches more cells in both models.
- **Concentration floors.** PyBaMM clips the electrolyte concentration used in its diffusivity,
  conductivity and logarithm terms. DFN barely reaches the floors and its count does not move.
  SPMe goes below zero, so its count depends on where the floors are put. This is the clearest
  sign that the deep SPMe collapses come from a model outside its validity, where the numbers it
  returns are set partly by numerical safeguards.

So the gap between SPMe and DFN is real under every setting tried, and the exact number of SPMe
collapses is not a robust quantity. Neither model is ground truth. DFN with these settings has not
been compared with measurements here.

Consequences:

- In range, the SPMe to DFN difference is many times the surrogate's error against SPMe.
- On every cell that SPMe collapses, the surrogate is closer to DFN than SPMe is. That is an
  accident of never having seen a collapse, not skill.
- The depletion margin catches the DFN collapses, but there are very few of them and most of its
  flags are then false alarms.

## 7. Speed

One CPU thread on an Apple M4 Max, median of 5 passes over 200 in-range cells. The machine is
shared (load average is in `results/speed.json`), so read these as rough: an earlier run under much
heavier load gave 77x and 16x for the one-cell speed-ups below.

<!-- table:speed -->
|  | One cell at a time (ms) | Batched, per cell (ms) |
|---|---|---|
| SPMe | 3.193 | 1.839 |
| DFN | 9.857 | 9.459 |
| Surrogate (5 members) | 0.053 | 0.003 |
| Depletion check | 0.179 | 0.052 |
| Speed-up over SPMe, surrogate alone | 60x | 699x |
| Speed-up over SPMe, check included | 14x | 34x |
<!-- /table -->

The depletion check costs more than the ensemble. Including it, and comparing batched against
batched, is the honest number. Training takes additional time that only pays off over many queries.

## 8. Limitations

- No measured data. Nothing here says how a real cell behaves.
- One parameter set, four varied inputs, isothermal, no ageing, constant current.
- The surrogate learns SPMe. Sections 2 to 5 measure agreement with SPMe only.
- DFN is used to check, not to train. At default settings it failed to solve a few far cells,
  which are excluded from the paired comparison (section 6 shows they do not change it).
- The bootstrap and Wilson intervals cover test-cell sampling only.
- Active-learning runs use fewer training epochs than the main ensemble, and three seeds.
- No claim of novelty is made for any method here.

## References

1. C.-H. Chen et al. Development of experimental techniques for parameterization of multi-scale
   lithium-ion battery models. J. Electrochem. Soc. 167, 080534, 2020.
2. S. G. Marquis, V. Sulzer, R. Timms, C. P. Please, S. J. Chapman. An asymptotic derivation of a
   single particle model with electrolyte. J. Electrochem. Soc. 166, A3693, 2019.
3. M. Doyle, T. F. Fuller, J. Newman. Modeling of galvanostatic charge and discharge of the
   lithium/polymer/insertion cell. J. Electrochem. Soc. 140, 1526, 1993.
4. V. Sulzer, S. G. Marquis, R. Timms, M. Robinson, S. J. Chapman. Python Battery Mathematical
   Modelling (PyBaMM). J. Open Research Software 9, 14, 2021.
5. B. Lakshminarayanan, A. Pritzel, C. Blundell. Simple and scalable predictive uncertainty
   estimation using deep ensembles. NeurIPS, 2017.
6. L. Lu, P. Jin, G. Pang, Z. Zhang, G. E. Karniadakis. Learning nonlinear operators via
   DeepONet. Nature Machine Intelligence 3, 218, 2021.
7. R. J. Tibshirani, R. Foygel Barber, E. J. Candès, A. Ramdas. Conformal prediction under
   covariate shift. NeurIPS, 2019.
