import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "common"))
import pinn
import runner
from plotting import BLUE, GRAY, GREEN, ORANGE, median_line, plt, save

runs, out = runner.load(HERE)
zeta = 1 / (2 * pinn.w0)      # conversion mu -> zeta

# Figure 1: example with 20% noise and learning curve of zeta
fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4))
a.plot(pinn.T_EVAL, pinn.exact(pinn.T_EVAL), color=GRAY, lw=5, alpha=0.4, label="Exact")
for r in runner.select(runs, n=40, noise=0.2, seed=0):
    a.plot(r["t_data"], r["x_data"], "k.", ms=8, label="Measurements")
    a.plot(pinn.T_EVAL, r["x"], color=BLUE, label="PINN")
a.set(title="40 measurements, 20% noise", xlabel="t", ylabel="x(t)")
a.legend(fontsize=11)
for z, c in [(0.0, BLUE), (0.2, GREEN), (0.5, ORANGE)]:
    for r in runner.select(runs, n=40, noise=z, seed=0):
        b.plot(r["hist"][:, 0] / 1000, r["hist"][:, 1] * zeta, color=c, label=f"{z:.0%} noise")
b.axhline(pinn.d / pinn.w0, color="k", ls="--", lw=1.5, label="True value")
b.set(title="Learned damping ratio", xlabel="Training steps (thousands)", ylabel="ζ")
b.legend(fontsize=11)
save(fig, out, "ExpInverse_example")

# Figure 2: error versus noise, PINN and classical fit
fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
for ax, n in zip(axes, (10, 40)):
    sel = runner.select(runs, n=n)
    for key, c, name in [("err", BLUE, "PINN"), ("err_ls", ORANGE, "Least squares")]:
        median_line(ax, {100 * z: [100 * r[key] for r in runner.select(sel, noise=z)]
                         for z in runner.values(sel, "noise")}, c, name)
    ax.axvspan(0, 10, color=GRAY, alpha=0.15, lw=0, label="Tested in the paper")
    ax.set(title=f"{n} measurements", xlabel="Noise (%)")
    ax.set_yscale("symlog", linthresh=0.1)
    ax.set_ylim(bottom=0)
axes[0].set_ylabel("Error in ζ (%)")
axes[1].legend(fontsize=11)
save(fig, out, "ExpInverse_noise")
