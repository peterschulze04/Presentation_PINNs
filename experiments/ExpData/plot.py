import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "common"))
import pinn
import runner
from plotting import BLUE, GRAY, ORANGE, median_line, plt, save

runs, out = runner.load(HERE)
MODELS = [("nn", ORANGE, "Standard NN"), ("pinn", BLUE, "PINN")]
TITLES = {"start": "Data only in [0, 0.4]", "full": "Data in [0, 1]"}

# Figure 1: example curves with 5 data points (seed 0), in steps to click through
def plot_curves(models, name, show_data=True):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
    for ax, b in zip(axes, TITLES):
        ax.plot(pinn.T_EVAL, pinn.exact(pinn.T_EVAL), color=GRAY, lw=5, alpha=0.4, label="Exact")
        for m, c, label in models:
            for r in runner.select(runs, region=b, model=m, n=5, seed=0):
                ax.plot(pinn.T_EVAL, r["x"], color=c, label=label)
        if show_data:
            r = runner.select(runs, region=b, model="nn", n=5, seed=0)[0]
            ax.plot(r["t_data"], pinn.exact(r["t_data"]), "ko", ms=7, label="Data")
        ax.set(title=TITLES[b], xlabel="t", ylim=(-1.3, 1.5))
    axes[0].set_ylabel("x(t)")
    axes[1].legend(fontsize=11)
    save(fig, out, name)


plot_curves([], "ExpData_curves_1_exact", show_data=False)
plot_curves([], "ExpData_curves_2_data")
plot_curves(MODELS[:1], "ExpData_curves_3_nn")
plot_curves(MODELS, "ExpData_curves_4_nn_pinn")
plot_curves(MODELS[1:], "ExpData_curves_5_pinn")
plot_curves(MODELS, "ExpData_curves")

# Figure 2: error versus number of data points
fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
for ax, b in zip(axes, TITLES):
    for m, c, name in MODELS:
        sel = runner.select(runs, region=b, model=m)
        median_line(ax, {n: [r["err"] for r in runner.select(sel, n=n)]
                         for n in runner.values(sel, "n")}, c, name)
    ax.set(title=TITLES[b], xlabel="Number of data points", yscale="log",
           xticks=[2, 3, 5, 10, 20])
axes[0].set_ylabel("Relative L2 error on [0, 1]")
axes[1].legend()
save(fig, out, "ExpData_error")
