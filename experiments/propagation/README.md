# What sets a wave’s speed?

A cell in [the original excitable medium](../../old_manual_gates/physics.py) lights its neighbours as soon as its flame starts to rise. Increase coupling and they ignite earlier. Can we control the delay without adding a timer to every cell?

**Let a flame grow before it shines.** Keep fuel and flame unchanged. Change only the light seen by neighbours. A hard switch separates travel time from gain over a wide range, but makes square or diamond-shaped waves on a square lattice. Let the light rise over a short interval and let it reach a few more neighbours. The front becomes much rounder.

![A point strike spreading across a 65 by 65 sheet with stochastic updates](wave.gif)

## Try it

Run from this directory with Python 3, NumPy, SciPy 1.11+ and Matplotlib. Pillow is needed to save a GIF.

```sh
python3 propagation.py --watch
python3 propagation.py --watch --q0 .26
python3 propagation.py --watch --rule flash --sigma .85 --gain 6 --fixed
python3 propagation.py --watch --rule original --sigma .85 --gain 6
python3 propagation.py --save wave.gif
python3 -m unittest -v
python3 propagation.py --sweep > rerun.csv
python3 summarise.py
```

Omit `--watch` for one headless measurement. The fixed sweep writes new measurements to stdout. The summary reads the checked-in [stochastic.csv](stochastic.csv). The [original study](reference/README.md) includes the wire, planar, angular and recovery measurements and their raw data.

## What changes inside a cell?

| Role | Quantities |
|---|---|
| Physics held fixed in each run | Gaussian reach, coupling gain G, ignition threshold, fuel and flame rates |
| Fast state | Energy and flame |
| Tuning parameter | Emission threshold q, held uniform and fixed in these tests |
| Shared output | One number, light |

For the graded rule, a flame at q − 0.02 or below is dark. At q + 0.02 it emits full light. In between, emission rises linearly.

```python
q = q0 + 0.03 * log(G / 16)
light = 0.5 * clip((flame - q + 0.02) / 0.04, 0, 1)
```

The first line is an empirical calibration for **nominal** gain. Use `--fixed` to remove it. Start at q₀ = 0.30, G = 16 and Gaussian σ = 1.5 cells. The calibration is specific to this geometry and signal scale. The second line adds no state. A changing q retained by each cell would be a third state variable. It could tune the speed locally, but we have yet to demonstrate learned steering. Higher q can also prevent a partly recovered cell from relaying a second pulse.

## Replication with random updates

One centre strike, open boundaries, no teacher and no wiring. Each cell has an independent 80% chance of updating on each numerical step. A missed update leaves both state variables unchanged. Active cells advance by Δt/0.8 to keep their mean internal rate fixed. Each emitter’s light has fresh uniform multiplicative noise of ±1% shared across receivers. The Gaussian excludes self-light without rescaling the edge. Only the observer knows the geometry.

Measure first arrivals on 360 rays by bilinear interpolation between 25% and 80% of the centre-to-edge distance. Speed is the mean of radial speeds in cells/s. Spread is 100 × (fastest/slowest − 1). A clean trial reaches every cell once and falls silent. The observer stops after silence or a size-dependent timeout. Each mean below includes three matched seeds at both 5 ms and 2.5 ms. Worst spread is the largest within-run spread across the row. A short measurement path is more sensitive to individual cell delays.

| Sheet | q₀ | Mean G=12 | Mean G=16 | Mean G=24 | Worst spread | Clean runs |
|---|---:|---:|---:|---:|---:|---:|
| 49² | 0.26 | 15.80 | 15.93 | 16.30 | 9.7% | 18/18 |
| 49² | 0.30 | 11.53 | 11.71 | 12.20 | 9.6% | 18/18 |
| 49² | 0.34 | 8.75 | 8.91 | 9.32 | 9.9% | 15/18 |
| 129² | 0.26 | 16.29 | 16.32 | 16.07 | 3.5% | 18/18 |
| 129² | 0.30 | 11.84 | 11.98 | 11.94 | 4.2% | 18/18 |
| 129² | 0.34 | 8.98 | 9.12 | 9.14 | 3.8% | 17/18 |

All 108 trials covered the sheet and fell silent. In four trials at G = 12 and q₀ = 0.34, the central cell reignited once 1.885–1.943 s after the strike. It was sufficiently recovered to ignite but never reached the emission threshold again. No second wave escaped. Run `python3 diagnose.py` to replay just those trials and check for light from the centre.

These numbers concern isolated waves in rested material. The [earlier measurements](reference/README.md) used synchronous steps, a different radial interval and exact grid symmetries. Their headline 1.49% spread is specific to that test.

## Next question

Hold the illumination law fixed. Give one region a different q and measure how a later front turns, comparing it with a uniform sheet. Only then try letting local experience write q. A useful control would restore q while preserving energy and flame, separating persistent tuning from transient recovery.
