"""
Script 10 — Counterfactual Explanation (DiCE)
Trả lời: "Bông này cần thay đổi gì để vào nhóm tốt nhất?"
Actionable insight cho nhà chọn tạo giống.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from pandas.plotting import parallel_coordinates
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

import dice_ml
from dice_ml import Dice

from labels_vi import label, t, vi

plt.style.use("seaborn-v0_8-whitegrid")

DATA_CSV = Path("data/engineered_traits.csv")
from labels_vi import fig_dir as _fig_dir
FIG_DIR = _fig_dir()
REPORT_DIR = Path("outputs/reports")

# SVI đã bỏ khỏi FEATURES (tránh data leakage)
FEATURES = ["length", "width", "volume", "inclination", "curvature", "aspect_ratio"]

# DiCE cần biết range của tất cả features trong training data
CONTINUOUS = ["length", "width", "volume", "inclination", "curvature", "aspect_ratio"]

# volume ít có ý nghĩa nông học để thay đổi chủ động → giữ immutable
MUTABLE = ["length", "width", "inclination", "curvature", "aspect_ratio"]


def prepare(df: pd.DataFrame):
    target_col = "svi_group"
    df = df.dropna(subset=FEATURES + [target_col]).copy()
    best_class = "high"
    print(f"Target: '{target_col}' | Source: 'low' → desired: '{best_class}'")
    return df, target_col, best_class


def split_no_encode(df: pd.DataFrame, target_col: str):
    X = df[FEATURES].reset_index(drop=True)
    y = df[target_col].values

    counts = pd.Series(y).value_counts()
    can_stratify = counts.min() >= 2
    if not can_stratify:
        print("Warning: class(es) with <2 samples — stratify disabled")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y if can_stratify else None, random_state=42
    )
    return X_train, X_test, y_train, y_test


def find_bad_spikes(rf, X_test, y_test, best_class, n=5):
    classes = list(rf.classes_)
    best_idx = classes.index(best_class)
    proba = rf.predict_proba(X_test)[:, best_idx]
    mask = np.array(y_test) != best_class
    if mask.sum() == 0:
        print("All test samples already in best class. Using lowest-confidence samples.")
        mask = np.ones(len(y_test), dtype=bool)
    candidates = np.where(mask)[0]
    sorted_cands = candidates[np.argsort(proba[candidates])]
    return sorted_cands[:n]


def generate_and_plot(exp, X_test, bad_idx, best_class, best_class_idx, target_col):
    all_cf_dfs = []

    for rank, idx in enumerate(bad_idx):
        query = X_test.iloc[[idx]]
        print(f"\n--- Sample {rank+1} (row {idx}) | desired: {best_class} (idx={best_class_idx}) ---")
        try:
            cf_result = exp.generate_counterfactuals(
                query,
                total_CFs=3,
                desired_class=best_class_idx,
                features_to_vary=MUTABLE,
                proximity_weight=1.5,
                diversity_weight=1.0,
                verbose=False,
            )
            cf_df = cf_result.cf_examples_list[0].final_cfs_df
            orig_df = query.copy()
            orig_df[target_col] = "ORIGINAL"
            combined = pd.concat([orig_df, cf_df], ignore_index=True)
            combined.insert(0, "sample_rank", rank + 1)
            all_cf_dfs.append(combined)
            print(cf_df.to_string(index=False))
        except KeyboardInterrupt:
            raise
        except Exception as e:
            print(f"  CF generation failed for sample {idx}: {type(e).__name__}: {e}")

    if all_cf_dfs:
        out_csv = REPORT_DIR / "counterfactuals.csv"
        pd.concat(all_cf_dfs, ignore_index=True).to_csv(out_csv, index=False)
        print(f"\nSaved {out_csv}")

    return all_cf_dfs


def plot_cf_delta(all_cf_dfs, target_col):
    if not all_cf_dfs:
        return

    delta_rows = []
    for combined in all_cf_dfs:
        orig_row = combined[combined[target_col] == "ORIGINAL"].iloc[0]
        cf_rows = combined[combined[target_col] != "ORIGINAL"]
        for _, cf_row in cf_rows.iterrows():
            delta = {}
            for feat in MUTABLE:
                if feat in orig_row and feat in cf_row:
                    delta[feat] = cf_row[feat] - orig_row[feat]
            delta_rows.append(delta)

    if not delta_rows:
        return

    delta_df = pd.DataFrame(delta_rows)
    delta_df = delta_df.rename(columns={f: vi(f) for f in delta_df.columns})
    fig, ax = plt.subplots(figsize=(10, max(3, len(delta_df) * 0.4 + 1)))
    sns.heatmap(
        delta_df,
        annot=True, fmt=".3f", cmap="RdYlGn", center=0,
        linewidths=0.5, ax=ax
    )
    ax.set_title(t(
        "Lượng Thay đổi cần thiết để đạt Nhóm Sức sống Cao (low → high)\n(xanh = tăng có lợi, đỏ = giảm cần thiết)",
        "Required Changes to Reach High Vigor Group (low → high)\n(green = beneficial increase, red = necessary decrease)"
    ), fontsize=12)
    ax.set_xlabel(t("Đặc trưng", "Feature"))
    ax.set_ylabel(t("Phương án thay thế (CF)", "Counterfactual (CF)"))
    fig.tight_layout()
    out = FIG_DIR / "fig_21_counterfactual_delta_heatmap.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def plot_cf_parallel(all_cf_dfs, target_col):
    if not all_cf_dfs:
        return

    combined = all_cf_dfs[0].copy()
    cols_keep = [f for f in MUTABLE if f in combined.columns] + [target_col]
    plot_df = combined[cols_keep].copy()

    for feat in MUTABLE:
        if feat in plot_df.columns:
            mn, mx = plot_df[feat].min(), plot_df[feat].max()
            if mx > mn:
                plot_df[feat] = (plot_df[feat] - mn) / (mx - mn)

    fig, ax = plt.subplots(figsize=(12, 5))
    unique_labels = plot_df[target_col].unique().tolist()
    palette = ["#F44336", "#2196F3", "#4CAF50", "#FF9800", "#9C27B0"]
    colors = palette[:len(unique_labels)]
    parallel_coordinates(plot_df, class_column=target_col, color=colors, ax=ax, linewidth=2)
    ax.set_title(t(
        "Parallel Coordinates — Bông nhóm thấp vs Phương án Counterfactual\n(Bông 1, chuẩn hóa [0,1])",
        "Parallel Coordinates — Low vigor spike vs Counterfactual\n(Spike 1, normalized [0,1])"
    ), fontsize=12)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=30, ha="right")
    fig.tight_layout()
    out = FIG_DIR / "fig_22_counterfactual_parallel.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def main():
    df = pd.read_csv(DATA_CSV)
    print(f"Loaded {len(df)} rows")

    df_clean, target_col, best_class = prepare(df)
    X_train, X_test, y_train, y_test = split_no_encode(df_clean, target_col)

    rf = RandomForestClassifier(n_estimators=200, max_depth=8, random_state=42)
    rf.fit(X_train, y_train)
    print(f"RF accuracy: {rf.score(X_test, y_test):.3f}")

    df_train_dice = X_train.copy()
    df_train_dice[target_col] = y_train

    d = dice_ml.Data(
        dataframe=df_train_dice,
        continuous_features=CONTINUOUS,
        outcome_name=target_col,
    )
    m = dice_ml.Model(model=rf, backend="sklearn")
    exp = Dice(d, m, method="genetic")

    best_class_idx = sorted(rf.classes_.tolist()).index(best_class)
    print(f"best_class='{best_class}' → DiCE class index={best_class_idx}")

    bad_idx = find_bad_spikes(rf, X_test, y_test, best_class, n=3)
    print(f"\nAnalyzing {len(bad_idx)} bad spike(s): rows {bad_idx.tolist()}")

    all_cf_dfs = generate_and_plot(exp, X_test, bad_idx, best_class, best_class_idx, target_col)
    plot_cf_delta(all_cf_dfs, target_col)
    plot_cf_parallel(all_cf_dfs, target_col)


if __name__ == "__main__":
    main()