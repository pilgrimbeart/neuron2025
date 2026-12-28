# Separating wave speed from coupling

Historical synchronous measurements. See the [stochastic replication](../README.md) for executable code and fresh trials.

A numerical experiment based on [neuron2025 at 6387bc9](https://github.com/pilgrimbeart/neuron2025/blob/6387bc9298c3069e947e380ef70dd981c1bfb53b/old_manual_gates/physics.py). The core physics retains Pilgrim Beart's MIT licence. The original medium was unchanged.

## Practical starting point

For a uniform 2D sheet, keep the old fuel and flame dynamics, unit weights and ignition threshold 0.2. Set Gaussian sigma to 1.5 cell spacings, truncate each axis at 6 and normalise each 1D kernel to sum to one. Subtract the centre contribution without renormalisation. Use gain G = 16. Replace the flame sent into the blur by

    light = 0.5 * clip((flame - q + 0.02) / 0.04, 0, 1)
    q = q0 + 0.03 * ln(G / 16)

q0 = 0.30 gives about 12 cells/s. Smaller q0 gives faster travel. For fixed G = 16, q0 = 0.20, 0.30 and 0.40 gave 31.01, 12.00 and 6.02 cells/s. The only evolving quantities are flame and energy. The output scale 0.5 can be absorbed into gain. Compensation is a design calibration for known nominal G. Do not feed the cell a measurement of global activity. If gain is meant to encode plasticity, compensating it locally could undo the intended steering.

## What was measured

The original cell starts at flame 0.12. For a sustained planar wave, the total Gaussian weight of the half-plane behind the next cell is 0.265325 at sigma 0.85. Once G exceeds 0.2/(0.12 × 0.265325) ≈ 6.28, even that initial brightness can sustain an immediate next step on a developed front. At G=8 a flat front travelled one row per numerical step from 1 ms down to 62.5 µs. The same issue does not arise at G=6 on a wire. The original code's coupled rate scaling works locally. On a wire at 2 ms, (G, inertia, consumption) = (4.5, 0.5, 6), (6, 1, 3), (8, 2, 1.5) gave 5.62, 5.68, 5.68 cells/s. Supply stayed at 0.144. That compensation does not transfer to a filled sheet.

For a sharper alternative send 0.5 when flame reaches q, otherwise 0. A single orthogonal neighbour can trigger a rested cell if G ≥ 0.2/(0.5 × 0.11027) ≈ 3.63. Even a fully lit half-plane two rows back cannot skip a row until G reaches 0.2/(0.5 × 0.03039) ≈ 13.16. Thus an axis-aligned wave advances one row per local rise time across a broad gain interval. At G=13 and 13.25, measured planar speeds were 4.07 and 8.13. The gain plateau has a cost. On a square lattice sequential steps favour certain directions.

![Speed curves](speed.png)

For first arrivals on a 129 × 129 sheet, measure radial speed over radii 16 to 52, with bilinear interpolation of first-ignition times at 1° intervals from 0 to 45°. The other octants follow by exact symmetry. Spread = 100 × (maximum/minimum − 1). The polar plot shows normalised radial speed, not an instantaneous photograph. Left and middle use hard emission at gain 6 and sigma 0.60 and 0.85 (5 ms step). Right uses the ramp at sigma 1.5 and gain 16 (1 ms). All use q = 0.30. At the same 5 ms step the right spread is 1.54%. At sigma 1.5 and gain 16 the hard version gives 8.33%. The ramp alone at sigma 0.85 and gain 6 gives 22.04%.

![Angular comparison](directions.png)

The log correction is an empirical local fit suggested by the slope of the gain and q sweeps. With sigma 1.5 at all integer gains 10 through 24 and a 1 ms step, angular mean speeds and worst angular spreads were

| q0 | Slowest mean | Fastest mean | Worst spread |
|---|---:|---:|---:|
| 0.26 | 16.04 | 16.40 | 2.10% |
| 0.30 | 11.72 | 12.01 | 2.49% |
| 0.34 | 8.87 | 9.15 | 3.10% |

At fixed q = 0.30, doubling G from 12 to 24 gave 11.13 to 12.98 cells/s. Around the design point the compensation helps. These are exploratory simulations, not universal bounds. The single point must ignite its first neighbour. Widening the kernel without raising gain can prevent that. q = 0.10 is a deliberately invalid fast limit where the initial flame already exceeds the ramp and speeds scale with the integrator.

On 65 × 65 sheets with full recovery dynamics, q0 = 0.30, step 2 ms and gains 10, 12, 16, 20, 24, all 30 cases reached all cells once and went quiet. For each gain there was one uniform case and five matched random seeds with independent static uniform ±10% variation in receiving gain and flame inertia. Axis speeds measured closer in (radii 6–26) ranged from 11.23 to 12.63. Shorter paths retain launch and lattice effects. Matching the radii and step in the first-arrival solver reproduced uniform axis speeds. No dynamic noise, learning, obstacle, collision or repeated broad-sheet traffic test is implied.

## Recovery and minimal order

With the hard output and sigma 0.85, the earliest tested second stimulus to reach the wire end moved from 3.25 to 7.75 s as q rose from 0.16 to 0.40 (0.25 s increments). Fuel recovery itself has not changed. A partially recovered cell may never reach the light threshold. A separate one-state counterexample uses a local phase that starts at ignition, emits from age q to q+0.25 s and resets at 6 s. Across gains 4, 6, 8, 10, 12 and delays 0.05, 0.10, 0.25, 0.50 s the wire and sheet axes ran at 20, 10, 4, 2 cells/s. On the wire a second pulse failed at 5.9 s and passed at 6.1 s in all cases. This rule assumes a timer and hard switching and loses graded recovery. It shows state count alone does not impose gain sensitivity. Numerical steps are synchronous approximations. None of these trials establishes robustness to asynchronous scheduling.

## Reading the archived CSVs

These are the original numerical measurements. They use synchronous integration of the old hand-designed dynamics and have different sampling conventions from the stochastic study.

- `results.csv` and `extra.csv` use geometry 0 for a 65-site wire, 1 for a planar reduction uniform transverse to travel, 2 for a 65 × 65 sheet. Axis speeds span cells 8–56 or 6–26 on the sheet, averaging opposite directions. Diagonal distance includes √2. Times are seconds. A strike sets flame before the initial blur. Reach and repeat count distinct cells firing at least once and twice, active counts remaining flames. Zero speed indicates missing or unusable arrivals. Rules 0–4 are original, hard flash, ramp, thresholded analogue and phase. The range screen holds kernel radius at three even when sigma changes.
- `angles.csv`, `detail.csv` and `compensate.csv` use a first-arrival solver with radius rounded from four sigma. Each newly ignited site replays the rested emission waveform once. Rules 1 and 2 as above. Here rule 3 is an age ramp from 0.8q to 1.2q, extinguished at the end of the rested burn. Every 46 rows are one simulation. The radius column gives the outer sample. The q in compensate.csv is the adjusted value.
- `full.csv` uses the full dynamics with a six-cell kernel radius, including fuel recovery and any repeats.
