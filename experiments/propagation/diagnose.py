"""Locate any second ignitions in the fixed sweep."""
import csv
from pathlib import Path
import numpy as np
from propagation import Sheet

with Path(__file__).with_name('stochastic.csv').open() as f:
    for r in csv.DictReader(f):
        if not int(r["repeats"]):
            continue
        n = int(r['size'])
        sheet = Sheet(n, float(r['gain']), float(r['q0']), int(r['seed']), float(r['dt']))
        first = np.full((n,n), np.nan)
        first[n//2, n//2] = 0
        echo = False
        peak = 0.0
        for i in range(1, int((n/2 + 5)/sheet.dt)+1):
            fired = sheet.step()
            for y, x in np.argwhere(fired & np.isfinite(first)):
                print(n, r['gain'], r['seed'], y, x, first[y,x], i*sheet.dt)
                echo = True
            if echo:
                peak = max(peak, sheet.light()[n//2, n//2])
            first[fired & np.isnan(first)] = i*sheet.dt
            if not sheet.flame.any():
                break
        print("Peak centre light following repeat", peak)
