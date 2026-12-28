"""One shared number (light), two changing numbers (fuel and flame)."""
import argparse
import csv
import math
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates


class Sheet:
    def __init__(self, size=65, gain=16, q0=.30, seed=1, dt=.005, rule="ramp",
                 sigma=1.5, noise=.01, probability=.8, compensate=True):
        if not 0 < probability < 1 or min(sigma, dt, gain) <= 0 or size < 17:
            raise ValueError("Check probability, sigma, dt, gain and size")
        self.rng = np.random.default_rng(seed)
        self.dt, self.p, self.noise = dt, probability, noise
        self.rule, self.sigma, self.gain = rule, sigma, gain
        self.q = q0 + (.03 * math.log(gain / 16) if compensate else 0)
        self.flame = np.zeros((size, size))
        self.energy = np.ones_like(self.flame)
        self.flame[size // 2, size // 2] = .12  # the only external strike
        self.radius = int(4 * sigma + .5)
        x = np.arange(-self.radius, self.radius + 1)
        self.own = np.exp(-.5 * (x / sigma)**2).sum()**-2

    def light(self):
        if self.rule == "original":
            return self.flame
        if self.rule == "flash":
            return .5 * (self.flame >= self.q)
        return .5 * np.clip((self.flame - self.q + .02) / .04, 0, 1)

    def step(self):
        f, e = self.flame, self.energy
        # Perturb each emitter once. Its neighbours all see that same noisy light.
        out = self.light() * self.rng.uniform(1-self.noise, 1+self.noise, f.shape)
        incoming = gaussian_filter(out, self.sigma, radius=self.radius,
                                   mode="constant") - self.own * out
        update = self.rng.random(f.shape) < self.p
        ignite = update & (f == 0) & (e >= .12) & (self.gain * incoming >= .2)
        f[ignite] = .12
        f[update & (f < .06)] = 0
        # Correct for skipped steps in the mean rate of the local dynamics.
        h = self.dt / self.p
        burning = update & (f > 0)
        f[burning] += (e[burning] - f[burning]) * (-math.expm1(-h))
        e[burning] -= 3 * h * f[burning]
        f[burning & (e <= 0)] = 0
        e[update] = np.clip(e[update], 0, 1-.144*h) + .144*h
        return ignite


def measure(sheet):
    """Observer only. A silent sheet cannot restart without a new stimulus."""
    size = len(sheet.flame)
    centre = size // 2
    arrival = np.full(sheet.flame.shape, np.nan)
    arrival[centre, centre] = 0
    repeats = 0
    for step in range(1, math.ceil((size / 2 + 5) / sheet.dt) + 1):
        fired = sheet.step()
        repeats += np.isfinite(arrival[fired]).sum()
        arrival[fired & np.isnan(arrival)] = step * sheet.dt
        if not sheet.flame.any():
            break
    theta = np.deg2rad(np.arange(360))
    rays = np.array([np.sin(theta), np.cos(theta)])
    inner, outer = .25 * centre, .8 * centre
    a, b = [map_coordinates(arrival, centre + r * rays, order=1)
            for r in (inner, outer)]
    speed = np.full(360, np.nan)
    if np.all(b > a):
        speed = (outer-inner) / (b-a)
    return (np.isfinite(arrival).sum(), repeats, int(sheet.flame.any()),
            round(speed.mean(), 4), round(100*(speed.max()/speed.min()-1), 3))


def sweep():
    import itertools
    import sys
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow("size,gain,q0,dt,seed,reach,repeats,still_active,speed,spread_pct".split(","))
    for n, g, q, dt, seed in itertools.product(
            (49, 129), (12, 16, 24), (.26, .30, .34), (.005, .0025), (11, 23, 47)):
        writer.writerow((n, g, q, dt, seed, *measure(Sheet(n, g, q, seed, dt))))
        sys.stdout.flush()


def watch(sheet, save):
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.set_axis_off()
    frame = ax.imshow(sheet.flame, cmap="inferno", vmin=0, vmax=.45,
                      interpolation="nearest")
    title = ax.set_title("Flame")
    steps = max(1, round(.05/sheet.dt))

    def advance(i):
        for _ in range(steps):
            sheet.step()
        frame.set_data(sheet.flame)
        title.set_text(f"{sheet.rule}   |   G {sheet.gain:g}   |   {(i+1)*steps*sheet.dt:.2f} s")
        return frame, title

    movie = FuncAnimation(fig, advance, init_func=lambda: (frame, title),
                          frames=180, interval=50, repeat=False)
    if save:
        movie.save(save, writer="pillow", fps=20)
    else:
        plt.show()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--watch", action="store_true")
    p.add_argument("--save", type=Path, help="Record the watch view as a GIF")
    p.add_argument("--sweep", action="store_true", help="Run the fixed study and emit CSV")
    p.add_argument("--size", type=int, default=65)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--gain", type=float, default=16)
    p.add_argument("--q0", type=float, default=.30)
    p.add_argument("--sigma", type=float, default=1.5)
    p.add_argument("--dt", type=float, default=.005)
    p.add_argument("--rule", choices=["original", "flash", "ramp"], default="ramp")
    p.add_argument("--fixed", action="store_true", help="Disable gain compensation")
    args = p.parse_args()
    if args.sweep:
        sweep()
    else:
        sheet = Sheet(args.size, args.gain, args.q0, args.seed, args.dt,
                      args.rule, args.sigma, compensate=not args.fixed)
        if args.watch or args.save:
            watch(sheet, args.save)
        else:
            print("reach, repeats, still active, cells/s, spread %")
            print(measure(sheet))
