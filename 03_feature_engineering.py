"""
Script 03 — Feature Engineering
Tạo đặc trưng nông học: aspect_ratio, SVI (global norm), svi_group, posture, spatial features.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

from labels_vi import label, t, vi

plt.style.use("seaborn-v0_8-whitegrid")

DATA_CSV = Path("data/filtered_traits.csv")
OUTPUT_CSV = Path("data/engineered_traits.csv")
from labels_vi import fig_dir as _fig_dir
FIG_DIR = _fig_dir()
REPORT_DIR = Path("outputs/reports")


def add_morphological_features(df: pd.DataFrame):
    df = df.copy()
    df["aspect_ratio"] = df["length"] / df["width"]

    # SVI: normalize globally across all plots combined (not per-plot)
    scaler = MinMaxScaler()
    normed = scaler.fit_transform(df[["length", "width", "inclination"]])
    length_n, width_n, incl_n = normed[:, 0], normed[:, 1], normed[:, 2]
    df["SVI"] = 0.4 * length_n + 0.35 * width_n + 0.25 * (1.0 - incl_n)

    # Q1/Q3 global split — extreme 25% each, middle 50% excluded (NaN)
    q1 = df["SVI"].quantile(0.25)
    q3 = df["SVI"].quantile(0.75)
    df["svi_group"] = None  # object dtype; None → NaN when read back
    df.loc[df["SVI"] > q3, "svi_group"] = "high"
    df.loc[df["SVI"] < q1, "svi_group"] = "low"

    df["posture"] = df["inclination"].apply(
        lambda x: (None if pd.isna(x) else ("erect" if x < 15 else ("semi-erect" if x < 35 else "prostrate")))
    )
    return df, q1, q3


def add_spatial_features(df: pd.DataFrame) -> pd.DataFrame:
    df["dist_from_center"] = np.nan
    df["quadrant"] = ""

    for pid, grp in df.groupby("plot_id"):
        x_mean, y_mean = grp["X"].mean(), grp["Y"].mean()
        dist = np.sqrt((grp["X"] - x_mean) ** 2 + (grp["Y"] - y_mean) ** 2)
        df.loc[grp.index, "dist_from_center"] = dist

        east = grp["X"] >= x_mean
        north = grp["Y"] >= y_mean
        quadrant = np.where(east & north, "NE",
                   np.where(~east & north, "NW",
                   np.where(east & ~north, "SE", "SW")))
        df.loc[grp.index, "quadrant"] = quadrant

    return df


def plot_new_features(df: pd.DataFrame, q1: float, q3: float):
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # 1. SVI distribution with Q1/Q3 thresholds
    axes[0].hist(df["SVI"].dropna(), bins=30, color="#2196F3", alpha=0.7, edgecolor="white")
    axes[0].axvline(q1, color="#F44336", linestyle="--", linewidth=1.5,
                    label=f"Q1 = {q1:.3f}")
    axes[0].axvline(q3, color="#4CAF50", linestyle="--", linewidth=1.5,
                    label=f"Q3 = {q3:.3f}")
    axes[0].set_title(t("Phân phối Chỉ số Sức sống (SVI)",
                        "Spike Vigor Index (SVI) Distribution"))
    axes[0].set_xlabel(vi("SVI"))
    axes[0].set_ylabel(t("Số lượng bông", "Count"))
    axes[0].legend(fontsize=9)

    # 2. svi_group counts (high / middle / low)
    group_counts = df["svi_group"].fillna("middle").value_counts()
    colors_map = {"high": "#4CAF50", "low": "#F44336", "middle": "#9E9E9E"}
    bar_colors = [colors_map.get(g, "#9E9E9E") for g in group_counts.index]
    axes[1].bar(group_counts.index, group_counts.values, color=bar_colors, alpha=0.85)
    axes[1].set_title(t("Số lượng theo Nhóm Sức sống", "Count by Vigor Group"))
    axes[1].set_xlabel(t("svi_group", "svi_group"))
    axes[1].set_ylabel(t("Số lượng bông", "Count"))

    # 3. Posture distribution
    posture_map = {p: label(p) for p in ["erect", "semi-erect", "prostrate"]}
    df_p = df.copy()
    df_p["posture"] = df_p["posture"].map(posture_map).fillna(df_p["posture"])
    posture_counts = df_p["posture"].value_counts()
    axes[2].bar(posture_counts.index, posture_counts.values,
                color=["#4CAF50", "#FF9800", "#F44336"][:len(posture_counts)], alpha=0.85)
    axes[2].set_title(t("Phân bố Tư thế Bông", "Spike Posture Distribution"))
    axes[2].set_xlabel(label("posture"))
    axes[2].set_ylabel(t("Số lượng bông", "Count"))
    axes[2].tick_params(axis="x", rotation=15)

    fig.suptitle(t("Đặc trưng Kỹ thuật — Phân nhóm SVI Toàn cục",
                   "Engineered Features — Global SVI Grouping"), fontsize=14)
    fig.tight_layout()
    out = FIG_DIR / "fig_00_engineered_features.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def main():
    df = pd.read_csv(DATA_CSV)
    print(f"Input: {len(df)} rows")

    df, q1, q3 = add_morphological_features(df)
    df = add_spatial_features(df)

    n_high = (df["svi_group"] == "high").sum()
    n_low = (df["svi_group"] == "low").sum()
    n_mid = df["svi_group"].isna().sum()
    print(f"\nSVI thresholds (global): Q1={q1:.4f}, Q3={q3:.4f}")
    print(f"svi_group: high={n_high}, low={n_low}, middle(NaN)={n_mid}")
    print(df[["plot_id", "SVI", "svi_group", "aspect_ratio", "posture"]].head(10))

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    thresh_path = REPORT_DIR / "svi_thresholds.txt"
    thresh_path.write_text(
        f"SVI thresholds (global, computed on filtered dataset)\n"
        f"Q1 = {q1:.6f}\n"
        f"Q3 = {q3:.6f}\n"
        f"high: SVI > {q3:.6f}  (n={n_high})\n"
        f"low:  SVI < {q1:.6f}  (n={n_low})\n"
        f"middle (excluded): Q1 <= SVI <= Q3  (n={n_mid})\n",
        encoding="utf-8"
    )
    print(f"Saved {thresh_path}")

    plot_new_features(df, q1, q3)

    df.to_csv(OUTPUT_CSV, index=False)
    print(f"\nSaved → {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
