"""
Script 01 — EDA
Phân tích thống kê mô tả và trực quan hóa phân phối traits giữa các ô.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from labels_vi import label, rename_cols, t, vi

plt.style.use("seaborn-v0_8-whitegrid")

DATA_CSV = Path("data/merged_traits.csv")
from labels_vi import fig_dir as _fig_dir
FIG_DIR = _fig_dir()
REPORT_DIR = Path("outputs/reports")

TRAITS = ["length", "width", "volume", "inclination", "curvature", "ptnr"]
TRAITS_5 = ["length", "width", "volume", "inclination", "curvature"]
TRAITS_4 = ["length", "width", "inclination", "curvature"]


def load_clean(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    return df[~df["is_duplicate"]]


def fig_01_distributions(df: pd.DataFrame):
    n = len(TRAITS_5)
    fig, axes = plt.subplots(n, 1, figsize=(10, 4 * n))
    hue_col = label("plot_id")
    plot_df = df.rename(columns={"plot_id": hue_col})
    for ax, trait in zip(axes, TRAITS_5):
        sns.histplot(data=plot_df, x=trait, hue=hue_col, kde=True, ax=ax, bins=40)
        ax.set_xlabel(vi(trait))
        ax.set_title(t(f"Phân phối {vi(trait)} theo ô thí nghiệm",
                       f"Distribution of {vi(trait)} by field plot"))
    fig.suptitle(t("Phân phối các Đặc trưng Hình thái Bông Lúa mì",
                   "Distribution of Wheat Spike Morphological Traits"), fontsize=14, y=1.01)
    fig.tight_layout()
    out = FIG_DIR / "fig_01_distributions.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def fig_02_boxplots(df: pd.DataFrame):
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    for ax, trait in zip(axes.flatten(), TRAITS):
        sns.boxplot(data=df, x="plot_id", y=trait, ax=ax, palette="Set2")
        ax.set_title(vi(trait))
        ax.set_xlabel(label("plot_id"))
        ax.set_ylabel(vi(trait))
    fig.suptitle(t("So sánh Đặc trưng giữa các ô thí nghiệm",
                   "Feature Comparison Across Field Plot"), fontsize=14)
    fig.tight_layout()
    out = FIG_DIR / "fig_02_boxplots_per_plot.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def fig_03_correlation(df: pd.DataFrame):
    plots = df["plot_id"].unique().tolist()
    n_plots = len(plots)
    fig, axes = plt.subplots(1, n_plots + 1, figsize=(6 * (n_plots + 1), 5))
    if n_plots == 0:
        return

    axes_list = axes if hasattr(axes, "__len__") else [axes]
    vi_traits = [vi(tr) for tr in TRAITS]

    for ax, pid in zip(axes_list, plots):
        corr = df[df["plot_id"] == pid][TRAITS].corr()
        corr.columns = vi_traits
        corr.index = vi_traits
        sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", ax=ax,
                    vmin=-1, vmax=1, linewidths=0.5)
        ax.set_title(t(f"Tương quan — {pid}", f"Correlation — {pid}"))

    corr_all = df[TRAITS].corr()
    corr_all.columns = vi_traits
    corr_all.index = vi_traits
    sns.heatmap(corr_all, annot=True, fmt=".2f", cmap="coolwarm",
                ax=axes_list[-1], vmin=-1, vmax=1, linewidths=0.5)
    axes_list[-1].set_title(t("Tương quan — Tổng hợp", "Correlation — Overall"))

    fig.suptitle(t("Ma trận Tương quan Pearson giữa các Đặc trưng",
                   "Pearson Correlation Matrix Between Features"), fontsize=14)
    fig.tight_layout()
    out = FIG_DIR / "fig_03_correlation_heatmap.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def fig_04_pairplot(df: pd.DataFrame):
    plot_df = rename_cols(df[TRAITS_4 + ["plot_id"]])
    g = sns.pairplot(plot_df, hue=label("plot_id"), diag_kind="kde",
                     plot_kws={"alpha": 0.5, "s": 20}, palette="Set1")
    g.fig.suptitle(t("Biểu đồ Phân tán — Đặc trưng Hình thái Bông Lúa mì",
                     "Scatter Plot — Wheat Spike Morphological Traits"), y=1.02, fontsize=14)
    out = FIG_DIR / "fig_04_pairplot.png"
    g.fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(g.fig)
    print(f"Saved {out}")


def summary_stats(df: pd.DataFrame):
    stats = df.groupby("plot_id")[TRAITS].describe()
    out = REPORT_DIR / "summary_stats.csv"
    stats.to_csv(out)
    print(f"Saved {out}")
    print("\nThống kê mô tả:\n", stats)


def main():
    df = load_clean(DATA_CSV)
    print(f"Loaded {len(df)} rows (duplicates excluded)")

    fig_01_distributions(df)
    fig_02_boxplots(df)
    fig_03_correlation(df)
    summary_stats(df)


if __name__ == "__main__":
    main()
