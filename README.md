# cellsurrogate

A neural surrogate for lithium-ion discharge curves, and a test of where it stops being trustworthy.

Data: PyBaMM single particle model with electrolyte, Chen2020 parameters (5 Ah cell). Inputs are
discharge rate (0.2C to 1.5C), both particle diffusivities (0.3x to 3x) and electrolyte
concentration (500 to 1500 mol/m3). Outputs are voltage at 50 points and delivered capacity.
2,000 training, 300 calibration and 500 test simulations, plus 500 at unseen rates of 1.5C to 2.5C.

## Results
| Model | Voltage error, in range (median) | Capacity error, in range | Voltage error, faster rates (median) |
|---|---|---|---|
| Nearest neighbour | 8.9 mV | 0.61% | 88 mV |
| Quadratic ridge | 5.6 mV | 1.04% | 38 mV |
| Neural ensemble (5) | 0.07 mV | 0.008% | 6.0 mV |

**The average hides the failure.** At faster rates the median still looks fine, but the 95th
percentile is 432 mV. 97 of the 500 cells collapse before delivering half their capacity (they
have low electrolyte concentration, median 654 mol/m3); there the ensemble is off by 365 mV and
about 4 Ah. On the other 403 it is off by 3.6 mV and 0.04 Ah.

**Uncertainty does not save it.** Bands calibrated to contain 90% of curves covered 91% in range
and 61% at faster rates.

One prediction took 0.09 ms against 3.3 ms per simulation, about 35x faster on an Apple M4 Max CPU.
That gain is modest because this physics model is already cheap.

## Run
    pip install -r requirements.txt
    python -m cellsurrogate.experiment

## Limits
Learns a simulator, not real cells. Isothermal, constant current, no ageing, one parameter set.
