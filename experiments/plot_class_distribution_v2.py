"""Generate outputs/results_v2/class_distribution.png from the processed dataset."""

import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from src.utils.dataio import read_processed


def main() -> None:
    src = os.path.join(
        PROJECT_ROOT, "data", "processed_v2", "edge_iiotset_processed_66f.parquet"
    )
    out = os.path.join(PROJECT_ROOT, "outputs", "results_v2", "class_distribution.png")
    df = read_processed(src)
    counts = df["label"].value_counts().sort_values(ascending=True)

    fig, ax = plt.subplots(figsize=(10, 6))
    colors = ["#2ca02c" if lbl == "Normal" else "#1f77b4" for lbl in counts.index]
    bars = ax.barh(counts.index, counts.values, color=colors)
    ax.set_xscale("log")
    ax.set_xlabel("Number of Samples (log scale)")
    ax.set_title(f"Edge-IIoTset Class Distribution (N={len(df):,})")
    for bar, val in zip(bars, counts.values):
        ax.text(
            val * 1.15,
            bar.get_y() + bar.get_height() / 2,
            f"{val:,}",
            va="center",
            fontsize=8,
        )
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    ax.set_xlim(right=counts.max() * 4.5)
    plt.tight_layout()
    os.makedirs(os.path.dirname(out), exist_ok=True)
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
