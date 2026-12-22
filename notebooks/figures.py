"""Draw every figure from the CSVs in results/. Nothing is measured here."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from whr import config

OUT = config.RESULTS_DIR / "figures"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
SOURCE = "Recorded wrist data, PPG-DaLiA (Reiss et al. 2019, CC BY 4.0)"

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica Neue", "Arial", "DejaVu Sans"],
        "font.size": 10,
        "text.color": INK,
        "axes.labelcolor": MUTED,
        "axes.edgecolor": GRID,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.axisbelow": True,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "grid.color": GRID,
        "grid.linewidth": 1,
        "lines.linewidth": 2,
        "legend.frameon": False,
        "savefig.dpi": 160,
    }
)


def save(fig, name, title, subtitle):
    fig.text(0.02, 0.965, title, size=13, weight="bold", va="top")
    fig.text(0.02, 0.905, subtitle, size=10, color=MUTED, va="top")
    fig.text(0.02, 0.015, SOURCE, size=8, color=MUTED)
    fig.savefig(OUT / f"{name}.png")
    plt.close(fig)


def frontier(points):
    """Settings that no other setting beats on both error and sensor-on time."""
    kept = []
    for row in points.sort_values(["sensor_on", "error"], ascending=[False, True]).itertuples():
        ahead = points[points["sensor_on"] <= row.sensor_on]
        if row.error <= ahead["error"].min():
            kept.append((row.sensor_on, row.error))
    return pd.DataFrame(kept, columns=["sensor_on", "error"])


def sensor_on_time():
    df = pd.read_csv(config.RESULTS_DIR / "05_sensor_on_time.csv")
    always = df[df["policy"] == "always on"].iloc[0]
    fig, ax = plt.subplots(figsize=(8, 5))
    fig.subplots_adjust(left=0.09, right=0.97, top=0.8, bottom=0.15)
    for policy, color, label in (
        ("motion", BLUE, "Uses less light when the wearer is still"),
        ("timer only", ORANGE, "Uses less light on a fixed timer"),
    ):
        points = df[df["policy"].isin([policy, "always on"])]
        line = frontier(points)
        ax.scatter(100 * points["sensor_on"], points["error"], s=20, color=color, alpha=0.35, lw=0)
        ax.plot(100 * line["sensor_on"], line["error"], color=color, marker="o", ms=6,
                mec="white", mew=1.2, label=label)  # fmt: skip
    limit = always["error"] + 1
    ax.axhline(limit, color=MUTED, lw=1.5, dashes=(6, 4), zorder=1)
    ax.text(8, limit - 0.12, "1 bpm of extra error", color=MUTED, va="top", size=9)
    ax.set(xlabel="Time the light sensor is on (%)", ylabel="Average error (bpm)")
    ax.set(xlim=(5, 102), ylim=(4.5, 10))
    ax.grid(axis="y")
    ax.legend(loc="upper right")
    save(fig, "sensor_on_time", "Resting the light when still saves about 30%, much like a plain timer",
         "Average over 15 unseen people. Faint dots are settings beaten by another setting.")  # fmt: skip


def stages():
    df = pd.read_csv(config.RESULTS_DIR / "04_stages.csv", index_col=0)
    rows = {
        "baseline": "Strongest frequency",
        "filtered": "+ filter",
        "movement_removed": "+ movement removal",
        "classical": "+ tracking (all C++)",
        "model": "Fusion model + tracking",
    }
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.2), sharey=True)
    fig.subplots_adjust(left=0.21, right=0.96, top=0.74, bottom=0.12, wspace=0.12)
    for ax, column, name in zip(axes, ("all", "walking"), ("All activities", "Walking")):
        values = df.loc[list(rows), column]
        colors = [BLUE if m == "model" else "#b9b9b9" for m in rows]
        ax.barh(range(len(rows)), values, height=0.55, color=colors)
        for i, v in enumerate(values):
            ax.text(v + 0.5, i, f"{v:.1f}", va="center")
        ax.set_yticks(range(len(rows)), rows.values(), color=INK)
        ax.set(xlim=(0, 35), title=name)
        ax.title.set(size=10, color=MUTED, ha="left", position=(0, 1))
        ax.xaxis.set_visible(False)
        ax.spines["bottom"].set_visible(False)
    axes[0].invert_yaxis()
    save(fig, "stages", "Each stage lowers the error, and the model lowers it most",
         "Average error in bpm over 15 unseen people")  # fmt: skip


def activities():
    df = pd.read_csv(config.RESULTS_DIR / "04_stages.csv", index_col=0)
    order = df.loc["model"].drop(["all", "transition"]).sort_values(ascending=False).index
    fig, ax = plt.subplots(figsize=(8, 4.6))
    fig.subplots_adjust(left=0.15, right=0.96, top=0.76, bottom=0.14)
    for i, name in enumerate(order):
        ax.plot(df.loc[["classical", "model"], name], [i, i], color=GRID, zorder=1)
    for method, color, label in (("classical", ORANGE, "C++ pipeline"), ("model", BLUE, "Fusion model")):
        ax.scatter(df.loc[method, order], range(len(order)), s=70, color=color, label=label, zorder=2)
    for i, name in enumerate(order):
        ax.text(df.loc["model", name], i - 0.32, f"{df.loc['model', name]:.1f}", ha="center", size=9)
    ax.set_yticks(range(len(order)), [n.capitalize() for n in order], color=INK)
    ax.invert_yaxis()
    ax.set(xlim=(0, 36), ylim=(len(order) - 0.5, -0.7), xlabel="Average error (bpm)")
    ax.grid(axis="x")
    ax.legend(loc="lower right", bbox_to_anchor=(1, 1), ncol=2)
    save(fig, "activities", "Stairs and table soccer stay hardest",
         "Average over 15 unseen people")  # fmt: skip


def confidence():
    df = pd.read_csv(config.RESULTS_DIR / "04_hide_least_certain.csv")
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    fig.subplots_adjust(left=0.09, right=0.8, top=0.8, bottom=0.17)
    for method, color, label in (("classical", ORANGE, "C++ pipeline"), ("model", BLUE, "Fusion model")):
        one = df[df["method"] == method]
        ax.plot(100 * one["hidden"], one["error"], color=color, marker="o", ms=6, mec="white", mew=1.2)
        ax.text(-1, one["error"].iloc[0] + 0.45, label)
    ax.set(xlabel="Least certain readings hidden (%)", ylabel="Average error (bpm)")
    ax.set(xlim=(-3, 93), ylim=(0, 12))
    ax.grid(axis="y")
    save(fig, "confidence", "Low confidence does predict error",
         "Error of the readings still shown, average over 15 unseen people")  # fmt: skip


def walking_session():
    signal = pd.read_csv(config.RESULTS_DIR / "08_walking_signal.csv")
    beats = pd.read_csv(config.RESULTS_DIR / "08_walking_beats.csv")["second"]
    session = pd.read_csv(config.RESULTS_DIR / "08_walking_session.csv")
    fig = plt.figure(figsize=(9, 7.6))
    grid = fig.add_gridspec(3, 1, height_ratios=(1, 1, 2.1), left=0.08, right=0.97, top=0.83,
                            bottom=0.1, hspace=0.62)  # fmt: skip
    for row, column, color, title in (
        (0, "raw", MUTED, "Raw light signal, 10 seconds"),
        (1, "cleaned", BLUE, "After the filter and movement removal, same 10 seconds"),
    ):
        ax = fig.add_subplot(grid[row])
        for b in beats:
            ax.axvline(b, color=GRID, lw=1.5, zorder=0)
        ax.plot(signal["second"], signal[column], color=color, lw=1.6)
        ax.set(xlim=(0, 10), yticks=[], xticks=[0, 5, 10])
        ax.set_xticklabels(["0 s", "5 s", "10 s"])
        ax.spines["left"].set_visible(False)
        ax.set_title(title, size=10, loc="left", color=INK)
    ax = fig.add_subplot(grid[2])
    ax.scatter(session["minute"], session["baseline"], s=9, color="#b9b9b9", lw=0, label="Strongest frequency")
    ax.plot(session["minute"], session["truth"], color=INK, lw=2, label="Chest ECG")
    ax.plot(session["minute"], session["model"], color=BLUE, lw=2, label="Fusion model")
    ax.set(xlabel="Minutes into the walk", ylabel="Heart rate (bpm)", ylim=(25, 190))
    ax.set_xlim(0, session["minute"].max())
    ax.grid(axis="y")
    ax.set_title("Heart rate over the whole walk", size=10, loc="left", color=INK)
    ax.legend(loc="lower right", bbox_to_anchor=(1, 0.98), ncol=3, markerscale=2, borderaxespad=0.2)
    save(fig, "walking_session", "One walk: steps swamp the raw signal, yet the heart rate is recovered",
         "Person S3, one of the clearer cases. Pale vertical lines are true heartbeats from chest ECG.")  # fmt: skip


FIGURES = (stages, walking_session, activities, confidence, sensor_on_time)

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for draw in FIGURES:
        draw()
