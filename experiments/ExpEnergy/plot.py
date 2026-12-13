import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "common"))
import pinn
import runner
from plotting import BLUE, GRAY, plt, save

runs, out = runner.load(HERE)
fig, (a, b, c) = plt.subplots(1, 3, figsize=(17, 4))
t = runs[0]["t"]
a.plot(t, pinn.exact(t, d=0), color=GRAY, lw=5, alpha=0.4, label="Exact")
for i, r in enumerate(runs):
    style = dict(color=BLUE, alpha=1 if i == 0 else 0.3, label="PINN" if i == 0 else None)
    if i == 0:
        a.plot(t, r["x"], **style)
    b.plot(t, r["energy"], **style)
    c.plot(t[t <= 1], r["energy"][t <= 1], **style)
for ax in (b, c):
    ax.axhline(1, color="k", ls="--", lw=1.5, label="Exact")
    ax.set(xlabel="t", ylabel="E(t) / exact E(0)")
for ax in (a, b):
    ax.axvspan(1, 1.5, color=GRAY, alpha=0.15, lw=0, label="Not trained")
a.set(title="Solution (seed 0)", xlabel="t", ylabel="x(t)")
b.set(title="Energy, all seeds")
c.set(title="Zoom: training range only")
a.legend(fontsize=10, loc="lower left")
save(fig, out, "ExpEnergy")
for key, name in [("dev_inside", "inside the training range"), ("dev_outside", "outside")]:
    print(f"max. energy deviation {name}: median {100 * np.median([r[key] for r in runs]):.2g} %")
