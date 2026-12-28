"""Generate the study table from measurements, checking for incomplete sweeps."""
import csv
from itertools import product
from pathlib import Path

with Path(__file__).with_name("stochastic.csv").open() as f:
    rows = list(csv.DictReader(f))

expected = set(product((49, 129), (12, 16, 24), (.26, .30, .34), (.005, .0025), (11, 23, 47)))
observed = {(int(r['size']), int(r['gain']), float(r['q0']), float(r['dt']), int(r['seed']))
            for r in rows}
assert observed == expected and len(rows) == len(expected), "Incomplete or duplicate trials"
print("| Sheet | q₀ | Mean G=12 | Mean G=16 | Mean G=24 | Worst spread | Clean runs |")
print("|---|---:|---:|---:|---:|---:|---:|")
for n, q in product((49, 129), (.26, .30, .34)):
    sample = [r for r in rows if int(r["size"]) == n and float(r["q0"]) == q]
    clean = [r for r in sample if int(r["reach"]) == n*n and int(r["repeats"]) == 0
             and int(r["still_active"]) == 0]
    means = [sum(float(r["speed"]) for r in sample if int(r["gain"]) == g)/6
             for g in (12, 16, 24)]
    high = max(float(r["spread_pct"]) for r in sample)
    print(f"| {n}² | {q:.2f} | " + " | ".join(f"{m:.2f}" for m in means)
          + f" | {high:.1f}% | {len(clean)}/18 |")
