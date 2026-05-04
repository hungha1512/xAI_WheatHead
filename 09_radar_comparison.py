"""
Script 09 — Radar Chart So sánh Nhóm Sức sống
Visualization tổng hợp profile kiểu hình 3D: nhóm cao (high) vs nhóm thấp (low).
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from labels_vi import LANG, label, t, vi

plt.style.use("seaborn-v0_8-whitegrid")

DATA_CSV = Path("data/engineered_traits.csv")
from labels_vi import fig_dir as _fig_dir
FIG_DIR = _fig_dir()

TRAITS = ["length", "width", "inclination", "curvature", "SVI", "ptnr"]
TRAIT_LABELS = (
    ["Spike\nlength", "Spike\nwidth", "Inclination", "Curvature", "Spike Vigor\n(SVI)", "Gaussian pts"]
    if LANG == "en" else
    ["Chiều dài\nbông", "Chiều rộng\nbông", "Góc nghiêng", "Độ cong", "Sức sống\n(SVI)", "Điểm 3D"]
)
COLORS = {"high": "#2196F3", "low": "#F44336"}
GROUP_LABELS = {
    "high": t("Nhóm cao (High)", "High vigor"),
    "low": t("Nhóm thấp (Low)", "Low vigor"),
}


def radar_chart(df: pd.DataFrame):
    # Use only classified spikes — drop middle NaN group
    df_clean = df.dropna(subset=["svi_group"]).copy()
    available_traits = [tr for tr in TRAITS if tr in df_clean.columns]
    available_labels = [TRAIT_LABELS[TRAITS.index(tr)] for tr in available_traits]

    group_means = df_clean.groupby("svi_group")[available_traits].mean()

    # Normalize [0, 1] — higher always better except inclination/curvature (inverted)
    group_norm = group_means.copy()
    for col in available_traits:
        col_min, col_max = group_means[col].min(), group_means[col].max()
        if col_max > col_min:
            if col in ("inclination", "curvature"):
                group_norm[col] = 1 - (group_means[col] - col_min) / (col_max - col_min)
            else:
                group_norm[col] = (group_means[col] - col_min) / (col_max - col_min)
        else:
            group_norm[col] = 0.5

    N = len(available_traits)
    if N == 0:
        print("No available traits found in dataframe — skipping radar chart.")
        return
    angles = [n / float(N) * 2 * np.pi for n in range(N)]
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(9, 9), subplot_kw=dict(polar=True))

    for grp_id, row in group_norm.iterrows():
        values = row.tolist() + [row.tolist()[0]]
        color = COLORS.get(grp_id, "#9E9E9E")
        display_name = GROUP_LABELS.get(grp_id, grp_id)
        ax.plot(angles, values, "o-", linewidth=2.5, color=color, label=display_name)
        ax.fill(angles, values, alpha=0.12, color=color)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(available_labels, size=11)
    ax.set_ylim(0, 1)
    ax.set_yticks([0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["0.25", "0.50", "0.75", "1.00"], size=8, color="grey")
    ax.grid(color="grey", linestyle="--", linewidth=0.5, alpha=0.7)

    ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.15), fontsize=12,
              title=t("Nhóm Sức sống", "Vigor Group"), title_fontsize=11)
    ax.set_title(t(
        "So sánh Profile Kiểu hình 3D: Nhóm Cao vs Nhóm Thấp\n(Chuẩn hóa, cao hơn = tốt hơn)",
        "3D Phenotype Profile: High Vigor vs Low Vigor\n(Normalized, higher = better)"
    ), size=14, y=1.12, fontweight="bold")

    fig.tight_layout()
    out = FIG_DIR / "fig_19_radar_variety_comparison.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")

    print("\nGiá trị trung bình per group:")
    print(group_means.round(4).to_string())
    print("\nGiá trị đã chuẩn hóa [0,1]:")
    print(group_norm.round(4).to_string())


def main():
    df = pd.read_csv(DATA_CSV)
    n_high = (df["svi_group"] == "high").sum() if "svi_group" in df.columns else 0
    n_low = (df["svi_group"] == "low").sum() if "svi_group" in df.columns else 0
    print(f"Loaded {len(df)} rows | high={n_high} low={n_low}")
    radar_chart(df)


if __name__ == "__main__":
    main()
