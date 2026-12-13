import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "common"))
import pinn
import runner
from plotting import BLUE, GRAY, GREEN, ORANGE, plt, save

runs, out = runner.load(HERE)
fig, (a, b) = plt.subplots(1, 2, figsize=(14, 4))
a.plot(pinn.T_EVAL, pinn.exact(pinn.T_EVAL), color=GRAY, lw=5, alpha=0.4, label="Exact")
for v, c, name in [("relu_adam", ORANGE, "ReLU, Adam"), ("tanh_adam", BLUE, "tanh, Adam"),
                   ("tanh_lbfgs", GREEN, "tanh, L-BFGS"),
                   ("tanh_adam_lbfgs", "#CC79A7", "tanh, Adam then L-BFGS")]:
    sel = runner.select(runs, variant=v)
    for i, r in enumerate(sel):
        b.plot(r["hist"][:, 0] / 1000, r["hist"][:, 1], color=c, alpha=1 if i == 0 else 0.3,
               label=name if i == 0 else None)
        if i == 0 and v in ("relu_adam", "tanh_adam"):
            a.plot(pinn.T_EVAL, r["x"], color=c, label=name)
    if sel:
        print(f"{name:24s} error (median) {np.median([r['err'] for r in sel]):.2g}, "
              f"{np.median([r['sec'] for r in sel]):.0f} s, "
              f"{np.median([r['evals'] for r in sel]):.0f} evaluations")
a.set(title="ReLU and tanh (seed 0)", xlabel="t", ylabel="x(t)")
b.set(title="Error during training, all seeds", xlabel="Loss evaluations (thousands)", ylabel="Relative L2 error", yscale="log")
a.legend(fontsize=10)
b.legend(fontsize=10, loc="upper left", bbox_to_anchor=(1.01, 1))
save(fig, out, "ExpDesign")
