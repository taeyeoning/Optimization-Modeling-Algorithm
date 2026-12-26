"""Plot training-episode reward and held-out validation metrics from the run logs."""
import csv
from itertools import cycle

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator, PercentFormatter
import numpy as np

from .dataset import load


def rolling_mean(values, window):
    sums = np.concatenate(([0.0], np.cumsum(values, dtype=float)))
    end = np.arange(1, len(sums))
    start = np.maximum(end - window, 0)
    return (sums[end] - sums[start]) / (end - start)


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def plot_training(runs, output, window):
    if window < 1:
        raise ValueError("reward-window must be positive")
    experiments = [(run, load(run / "experiment.json")) for run in runs]
    with_validation = any(experiment.get("validation_interval") for _, experiment in experiments)
    count = 2 if with_validation else 1
    figure = Figure(figsize=(9, 6.4 if with_validation else 4.3), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots(count, 1, sharex=True, squeeze=False)[:, 0]
    reward_ax = axes[0]
    reward_ax.set_title("Training reward", loc="left", fontweight="bold")
    reward_ax.set_ylabel(f"Mean episode reward\n({window:,}-episode rolling window)")
    if with_validation:
        validation_ax = axes[1]
        validation_ax.set_title("Validation performance", loc="left", fontweight="bold")
        validation_ax.set_ylabel("Scenario success rate")
        validation_ax.set_ylim(-0.03, 1.03)
        validation_ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))

    styles = cycle(("-", "--", "-.", ":", (0, (5, 2, 1, 2, 1, 2))))
    for (run, experiment), style in zip(experiments, styles):
        episodes = read_rows(run / "training_episodes.csv")
        if not episodes:
            raise ValueError(f"No training episodes to plot in {run}")
        x = [int(row["episode"]) for row in episodes]
        rewards = [float(row["reward"]) for row in episodes]
        label = f"Seed {experiment['seed']}"
        (line,) = reward_ax.plot(x, rolling_mean(rewards, window), label=label, linewidth=1.5, linestyle=style,
                                 marker="o" if len(x) == 1 else None)
        if experiment.get("validation_interval"):
            validation = [row for row in read_rows(run / "validation_curve.csv") if row["success_rate"]]
            if validation:
                validation_ax.plot([int(row["episode"]) for row in validation],
                                   [float(row["success_rate"]) for row in validation],
                                   color=line.get_color(), linestyle=style, marker="o", markersize=3.5, linewidth=1.5)

    for ax in axes:
        ax.grid(alpha=0.22)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    reward_ax.legend(frameon=False, loc="best")
    axes[-1].set_xlabel("Training episodes")
    axes[-1].set_xlim(left=0)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=180)
