import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "common"))
import runner
from plotting import BLUE, GREEN, ORANGE, median_line, plt, save

runs, out = runner.load(HERE)


def groups(sel, key):
    return {n: [r[key] for r in runner.select(sel, nf=n)] for n in runner.values(sel, "nf")}


fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4))
for p, c, name in [("uniform", BLUE, "Uniform"), ("lhs", GREEN, "LHS (as in the paper)")]:
    median_line(a, groups(runner.select(runs, points=p), "err"), c, name)
a.set(title="Solution error", ylabel="Relative L2 error")

sel = runner.select(runs, points="uniform")
median_line(b, groups(sel, "res_train"), BLUE, "At training points")
median_line(b, groups(sel, "res_test"), ORANGE, "On fine grid")
b.set(title="Residual (uniform points)", ylabel="Mean squared residual")
for ax in (a, b):
    ax.set(xlabel="Number of collocation points", xscale="log", yscale="log")
    ax.set_xticks([5, 10, 20, 30, 60, 120], ["5", "10", "20", "30", "60", "120"])
    ax.minorticks_off()
    ax.legend()
save(fig, out, "ExpCollocation")
