"""Matplotlib charts, saved as PNG and reused by the dashboard and the report."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

from .models import CongestionLevel

INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE = "#257de0", "#f47230"
BLUES = LinearSegmentedColormap.from_list("blues", ["#f4f9ff", "#84b9f3", "#257de0", "#0e3d7e"])

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": AXIS, "axes.labelcolor": MUTED,
    "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlesize": 12,
})


def _save(fig, folder, name):
    path = Path(folder) / name
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def daily_profile(features, folder):
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    for weekend, colour, label in ((0, BLUE, "Weekday"), (1, ORANGE, "Weekend")):
        rows = features[(features["timestamp"].dt.day_of_week >= 5) == bool(weekend)]
        line = rows.groupby(rows["timestamp"].dt.hour)["vc_now"].mean()
        ax.plot(line.index, line, color=colour, lw=2, label=label)
    ax.set(title="Average v/c ratio by hour (simulated data)", xlabel="Hour of day",
           ylabel="Volume / capacity", xticks=range(0, 24, 3), ylim=(0, None))
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.legend(frameon=False, loc="upper left")
    return _save(fig, folder, "daily_profile.png")


def heatmap(features, segments, folder):
    table = features.pivot_table(index="segment_id", columns=features["timestamp"].dt.hour,
                                 values="vc_now")
    fig, ax = plt.subplots(figsize=(8, 3.6))
    image = ax.imshow(table, aspect="auto", cmap=BLUES, vmin=0)
    ax.set_yticks(range(len(table)), [segments[s].name for s in table.index])
    ax.set(title="Average v/c ratio by road and hour (simulated data)", xlabel="Hour of day",
           xticks=range(0, 24, 3))
    bar = fig.colorbar(image, ax=ax, label="Volume / capacity")
    bar.outline.set_visible(False)
    return _save(fig, folder, "heatmap.png")


def model_comparison(run, folder):
    results = sorted(run["test_results"], key=lambda r: r["macro_f1"])
    names = [r["model"] for r in results]
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 2.8), sharey=True)
    for ax, key, title in ((axes[0], "macro_f1", "Macro F1"),
                           (axes[1], "change_accuracy", "Accuracy when level changes")):
        bars = ax.barh(names, [r[key] for r in results], color=BLUE, height=0.55)
        ax.bar_label(bars, fmt="%.2f", padding=4, color=INK)
        ax.set(title=title, xlim=(0, 1))
        ax.tick_params(left=False)
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
    fig.tight_layout()
    return _save(fig, folder, "model_comparison.png")


def confusion(run, folder):
    best = next(r for r in run["test_results"] if r["model"] == run["best_model"])
    matrix = best["confusion"]
    labels = [level.label for level in CongestionLevel]
    shares = [[v / max(1, sum(row)) for v in row] for row in matrix]
    fig, ax = plt.subplots(figsize=(4.8, 4))
    ax.imshow(shares, cmap=BLUES, vmin=0, vmax=1)
    for i, row in enumerate(matrix):
        for j, value in enumerate(row):
            ax.text(j, i, f"{value}\n{shares[i][j]:.0%}", ha="center", va="center",
                    color="white" if shares[i][j] > 0.45 else INK)
    ax.set(title=f"{best['model']}: test set", xlabel="Predicted", ylabel="Actual")
    ax.set_xticks(range(4), labels)
    ax.set_yticks(range(4), labels)
    return _save(fig, folder, "confusion_matrix.png")


def importance(run, folder):
    items = sorted(run["feature_importance"].items(), key=lambda kv: kv[1])[-10:]
    fig, ax = plt.subplots(figsize=(7, 3.6))
    bars = ax.barh([k for k, _ in items], [v for _, v in items], color=BLUE, height=0.6)
    ax.bar_label(bars, fmt="%.2f", padding=4, color=INK)
    ax.set(title="Random forest: ten most important features", xlabel="Importance")
    ax.tick_params(left=False)
    return _save(fig, folder, "feature_importance.png")


DEFAULT_FOLDER = Path(__file__).resolve().parent.parent / "outputs"


def save_all(system, folder=DEFAULT_FOLDER):
    Path(folder).mkdir(parents=True, exist_ok=True)
    features, run = system.features(), system.latest_run()
    paths = [daily_profile(features, folder), heatmap(features, system.sql.segments(), folder)]
    if run:
        paths += [chart(run, folder) for chart in (model_comparison, confusion, importance)]
    return paths
