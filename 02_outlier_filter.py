"""
Script 02 — Outlier Filtering
Lọc lỗi segmentation bằng IQR per-plot + hard domain constraints.
Không lọc outlier nông học thực sự.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from labels_vi import label, t, vi

plt.style.use("seaborn-v0_8-whitegrid")

DATA_CSV = Path("data/merged_traits.csv")
OUTPUT_CSV = Path("data/filtered_traits.csv")
from labels_vi import fig_dir as _fig_dir
FIG_DIR = _fig_dir()

# Hard constraints từ domain knowledge lúa mì
HARD_CONSTRAINTS = {
    "length": (0.03, 0.25),
    "inclination": (0.0, 90.0),
    "curvature": (1.0, 3.0),
}

IQR_COLS = ["length", "curvature", "inclination"]


def iqr_mask(series: pd.Series) -> pd.Series:
    q1, q3 = series.quantile(0.25), series.quantile(0.75)
    iqr = q3 - q1
    return series.between(q1 - 1.5 * iqr, q3 + 1.5 * iqr)


def filter_plot(df_plot: pd.DataFrame) -> pd.Series:
    """Return boolean mask (True = keep) cho một plot."""
    mask = pd.Series(True, index=df_plot.index)
    for col in IQR_COLS:
        if col in df_plot.columns:
            mask &= iqr_mask(df_plot[col])
    for col, (lo, hi) in HARD_CONSTRAINTS.items():
        if col in df_plot.columns:
            mask &= df_plot[col].between(lo, hi)
    return mask


def main():
    df_raw = pd.read_csv(DATA_CSV)
    df_raw = df_raw[~df_raw["is_duplicate"]].copy()
    print(f"Input: {len(df_raw)} rows")

    keep_masks = []
    for pid, grp in df_raw.groupby("plot_id"):
        mask = filter_plot(grp)
        keep_masks.append(mask)
        n_total = len(grp)
        n_keep = mask.sum()
        print(f"  {pid}: {n_total} → {n_keep} giữ lại ({n_keep/n_total*100:.1f}%)")

    keep_mask_all = pd.concat(keep_masks).reindex(df_raw.index).fillna(False)
    df_filtered = df_raw[keep_mask_all].copy()
    print(f"\nTổng giữ lại: {len(df_filtered)} / {len(df_raw)} ({len(df_filtered)/len(df_raw)*100:.1f}%)")

    cols_plot = ["length", "curvature", "inclination"]
    fig, axes = plt.subplots(2, len(cols_plot), figsize=(5 * len(cols_plot), 10))

    for j, col in enumerate(cols_plot):
        sns.boxplot(data=df_raw, x="plot_id", y=col, ax=axes[0, j], palette="Set2")
        axes[0, j].set_title(t(f"Trước lọc — {vi(col)}", f"Before filtering — {vi(col)}"))
        axes[0, j].set_xlabel("")
        axes[0, j].set_ylabel(vi(col))

        sns.boxplot(data=df_filtered, x="plot_id", y=col, ax=axes[1, j], palette="Set2")
        axes[1, j].set_title(t(f"Sau lọc — {vi(col)}", f"After filtering — {vi(col)}"))
        axes[1, j].set_xlabel(label("plot_id"))
        axes[1, j].set_ylabel(vi(col))

    fig.suptitle(t("So sánh Phân phối Trước và Sau Lọc Outlier",
                   "Distribution Comparison Before and After Outlier Filtering"), fontsize=14)
    fig.tight_layout()
    out_fig = FIG_DIR / "fig_05_outlier_before_after.png"
    fig.savefig(out_fig, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_fig}")

    df_filtered.to_csv(OUTPUT_CSV, index=False)
    print(f"Saved → {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
