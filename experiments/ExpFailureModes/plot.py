import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "common"))
import pinn
import runner
from plotting import BLUE, GRAY, GREEN, ORANGE, median_line, plt, save

runs, out = runner.load(HERE)
T = pinn.T_EVAL

# Figure 1: weight lambda
sel = runner.select(runs, part="lambda")
fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4))
lams = runner.values(sel, "lam")
median_line(a, {l: [r["err"] for r in runner.select(sel, lam=l)] for l in lams}, BLUE, None)
# In dimensionless time tau = w0*t, weight 1 corresponds to 1/w0^4
for x, col, name in [(pinn.w0**-4, GREEN, "Weight 1,\ndimensionless"),
                     (1, ORANGE, "Weight 1,\noriginal units")]:
    a.axvline(x, color=col, ls="--", lw=1.5)
    a.annotate(name, (x, 0.03), xycoords=("data", "axes fraction"), xytext=(-5, 0),
               textcoords="offset points", ha="right", color=col, fontsize=10)
a.set(xscale="log", yscale="log", xlabel="λ", ylabel="Relative L2 error", title="Physics loss weight")
b.plot(T, pinn.exact(T), color=GRAY, lw=5, alpha=0.4, label="Exact")
for l, col in [(1e-8, GREEN), (1e-4, BLUE), (1.0, ORANGE)]:
    for r in runner.select(sel, lam=l, seed=0):
        b.plot(T, r["x"], color=col, label=f"λ = {l:.0e}")
b.set(title="Solutions (seed 0)", xlabel="t", ylabel="x(t)")
b.legend(fontsize=10)
save(fig, out, "ExpFailureModes_lambda")

# Figure 2: frequency
fig, ax = plt.subplots(figsize=(9, 4))
for part, col, name in [("freq", BLUE, "PINN, Adam"), ("lbfgs", GREEN, "PINN, Adam then L-BFGS"),
                        ("direct_fit", ORANGE, "Same network, trained\ndirectly on the solution")]:
    sel = runner.select(runs, part=part)
    if not sel:
        continue
    median_line(ax, {w: [r["err"] for r in runner.select(sel, w0=w)]
                     for w in runner.values(sel, "w0")}, col, name)
ax.set(xscale="log", yscale="log", xlabel="Frequency ω₀", ylabel="Relative L2 error")
ax.set_xticks([10, 20, 40, 80], ["10", "20", "40", "80"])
ax.minorticks_off()
ax.legend(fontsize=11, loc="upper left", bbox_to_anchor=(1.01, 1))
save(fig, out, "ExpFailureModes_frequency")

# Figure 3: PINN solutions per frequency (seed 0), without and with the direct fit
def plot_curves(name, show_direct_fit):
    sel = runner.select(runs, part="freq", seed=0)
    fig, axes = plt.subplots(1, len(sel), figsize=(4.5 * len(sel), 3.5), sharey=True, squeeze=False)
    for ax, r in zip(axes[0], sorted(sel, key=lambda r: r["w0"])):
        ax.plot(T, pinn.exact(T, w0=r["w0"]), color=GRAY, lw=4, alpha=0.4, label="Exact")
        if show_direct_fit:
            for q in runner.select(runs, part="direct_fit", seed=0, w0=r["w0"]):
                ax.plot(T, q["x"], color=ORANGE, ls=":", lw=2.5,
                        label="Same network, trained\ndirectly on the solution")
        ax.plot(T, r["x"], color=BLUE, label="PINN, Adam")
        for q in runner.select(runs, part="lbfgs", seed=0, w0=r["w0"]):
            ax.plot(T, q["x"], color=GREEN, ls="--", label="PINN, Adam then L-BFGS")
        ax.set(title=f"ω₀ = {r['w0']:.0f}", xlabel="t", ylim=(-1.2, 1.2))
    axes[0][0].set_ylabel("x(t)")
    axes[0][-1].legend(fontsize=11, loc="upper left", bbox_to_anchor=(1.01, 1))
    save(fig, out, name)


plot_curves("ExpFailureModes_curves", show_direct_fit=False)
plot_curves("ExpFailureModes_curves_direct_fit", show_direct_fit=True)
