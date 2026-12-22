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


FIGURES = (sensor_on_time,)

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for draw in FIGURES:
        draw()
