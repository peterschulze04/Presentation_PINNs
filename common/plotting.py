"""Common look of all figures."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BLUE, ORANGE, GREEN, GRAY = "#0072B2", "#D55E00", "#009E73", "#777777"
plt.rcParams.update({"font.size": 13, "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False,
                     "lines.linewidth": 2, "savefig.bbox": "tight",
                     "figure.constrained_layout.use": True})


def median_line(ax, groups, color, label, marker="o"):
    """groups: {x: [values of the seeds]}. Line = median, small dots = seeds."""
    xs = sorted(groups)
    ax.plot(xs, [np.median(groups[x]) for x in xs], marker=marker, color=color, label=label)
    for x in xs:
        ax.plot([x] * len(groups[x]), groups[x], ".", color=color, alpha=0.35, ms=7)


def save(fig, out, name):
    """Save as PNG (slides) and SVG."""
    for ext in ("png", "svg"):
        fig.savefig(out / f"{name}.{ext}", dpi=200)
    plt.close(fig)
    print("saved:", out / f"{name}.png")
