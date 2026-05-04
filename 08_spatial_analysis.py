"""
Script 08 — Spatial Analysis
Top-view SVI map, heatmap nội suy, edge effect, elevation analysis.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.interpolate import griddata
from scipy.stats import mannwhitneyu

from labels_vi import label, t, vi

plt.style.use("seaborn-v0_8-whitegrid")

DATA_CSV = Path("data/engineered_traits.csv")
from labels_vi import fig_dir as _fig_dir
FIG_DIR = _fig_dir()


def load(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


def fig_15_spatial_svi(df: pd.DataFrame):
    plots = df["plot_id"].unique()
    n = len(plots)
    fig, axes = plt.subplots(1, n, figsize=(6 * n, 5))
    if n == 1:
        axes = [axes]
    for ax, pid in zip(axes, plots):
        g = df[df["plot_id"] == pid]
        sc = ax.scatter(g["X"], g["Y"], c=g["SVI"], cmap="RdYlGn",
                        s=g["length"] * 500, alpha=0.7, edgecolors="none")
        plt.colorbar(sc, ax=ax, label=vi("SVI"))
        ax.set_title(t(f"Bản đồ SVI không gian — {pid}", f"Spatial SVI Map — {pid}"))
        ax.set_xlabel(vi("X"))
        ax.set_ylabel(vi("Y"))
    fig.suptitle(t("Phân bố Không gian Spike Vigor Index (Top-View)",
                   "Spatial Distribution of Spike Vigor Index (Top-View)"), fontsize=14)
    fig.tight_layout()
    out = FIG_DIR / "fig_15_spatial_SVI_map.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def fig_16_spatial_heatmap(df: pd.DataFrame):
    plots = df["plot_id"].unique()
    n = len(plots)
    fig, axes = plt.subplots(1, n, figsize=(6 * n, 5))
    if n == 1:
        axes = [axes]
    for ax, pid in zip(axes, plots):
        g = df[df["plot_id"] == pid].dropna(subset=["X", "Y", "SVI"])
        x, y, z = g["X"].values, g["Y"].values, g["SVI"].values
        xi = np.linspace(x.min(), x.max(), 60)
        yi = np.linspace(y.min(), y.max(), 60)
        xi, yi = np.meshgrid(xi, yi)
        zi = griddata((x, y), z, (xi, yi), method="linear")
        im = ax.contourf(xi, yi, zi, levels=15, cmap="RdYlGn")
        ax.scatter(x, y, c="black", s=5, alpha=0.3)
        plt.colorbar(im, ax=ax, label=vi("SVI"))
        ax.set_title(t(f"Heatmap SVI (Nội suy) — {pid}", f"SVI Heatmap (Interpolated) — {pid}"))
        ax.set_xlabel(vi("X"))
        ax.set_ylabel(vi("Y"))
    fig.suptitle(t("Spatial Heatmap Spike Vigor Index", "Spatial Heatmap: Spike Vigor Index"), fontsize=14)
    fig.tight_layout()
    out = FIG_DIR / "fig_16_spatial_heatmap_SVI.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def fig_17_edge_vs_center(df: pd.DataFrame):
    df = df.dropna(subset=["dist_from_center"]).copy()
    edge_mask = df["dist_from_center"] > df["dist_from_center"].quantile(0.75)
    edge_zone = t("Biên (edge)", "Edge")
    center_zone = t("Trung tâm (center)", "Center")
    df["zone"] = edge_mask.map({True: edge_zone, False: center_zone})

    traits = ["length", "SVI", "inclination"]
    fig, axes = plt.subplots(1, len(traits), figsize=(5 * len(traits), 5))
    for ax, trait in zip(axes, traits):
        sns.boxplot(data=df, x="zone", y=trait, ax=ax, palette=["#FF7043", "#42A5F5"])
        ax.set_title(vi(trait))
        ax.set_xlabel(label("zone"))
        ax.set_ylabel(vi(trait))

    # Mann-Whitney U test
    print(t("\nKiểm định Mann-Whitney U (Vùng biên vs Trung tâm):",
            "\nMann-Whitney U test (Edge vs Center):"))
    for trait in traits:
        edge_vals = df[df["zone"] == edge_zone][trait].dropna()
        center_vals = df[df["zone"] == center_zone][trait].dropna()
        stat, p = mannwhitneyu(edge_vals, center_vals, alternative="two-sided")
        print(f"  {vi(trait)}: U={stat:.0f}, p={p:.4f} {'*' if p < 0.05 else ''}")

    fig.suptitle(t("So sánh Đặc trưng: Vùng Biên so với Vùng Trung tâm",
                   "Feature Comparison: Edge Zone vs Center Zone"), fontsize=14)
    fig.tight_layout()
    out = FIG_DIR / "fig_17_edge_vs_center.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def fig_18_elevation(df: pd.DataFrame):
    df = df.copy()
    df["plot_code"] = pd.Categorical(df["plot_id"]).codes

    fig, ax = plt.subplots(figsize=(8, 6))
    scatter = ax.scatter(df["Z"], df["length"], c=df["plot_code"],
                         cmap="tab10", alpha=0.5, s=20)
    handles, _ = scatter.legend_elements()
    plot_labels = df["plot_id"].unique().tolist()
    ax.legend(handles, plot_labels, title=label("plot_id"))
    ax.set_xlabel(vi("Z"))
    ax.set_ylabel(vi("length"))
    ax.set_title(t("Phân tích Độ cao (Z) so với Chiều dài Bông",
                   "Elevation (Z) vs Spike Length Analysis"))
    fig.tight_layout()
    out = FIG_DIR / "fig_18_elevation_vs_length.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def main():
    df = load(DATA_CSV)
    print(f"Loaded {len(df)} rows")

    fig_15_spatial_svi(df)
    fig_16_spatial_heatmap(df)
    fig_17_edge_vs_center(df)
    fig_18_elevation(df)


if __name__ == "__main__":
    main()
