# ablation_weights.py
# Chạy SAU khi đã có file engineered_traits.csv (sau pipeline tiền xử lý)

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score


def compute_labels(df, wL, wW, wT, q1=None, q3=None):
    svi = wL * df["length_norm"] + wW * df["width_norm"] + wT * (1 - df["inclination_norm"])
    if q1 is None:
        q1, q3 = svi.quantile(0.25), svi.quantile(0.75)
    labels = pd.Series("mid", index=df.index)
    labels.loc[svi > q3] = "high"
    labels.loc[svi < q1] = "low"
    return labels, q1, q3


def main():
    df = pd.read_csv("data/engineered_traits.csv")

    # Chuẩn hóa min-max (sau khi đã lọc outlier)
    for col in ["length", "width", "inclination"]:
        df[f"{col}_norm"] = (df[col] - df[col].min()) / (df[col].max() - df[col].min())

    # Bộ gốc làm reference
    labels_ref, q1_ref, q3_ref = compute_labels(df, 0.40, 0.35, 0.25)
    ref_mask = labels_ref != "mid"

    weight_sets = [
        ("Bộ gốc (được chọn)",  0.40, 0.35, 0.25),
        ("Trọng số đồng đều",   0.33, 0.33, 0.33),
        ("Ưu tiên chiều rộng",  0.30, 0.45, 0.25),
    ]

    print(f"{'Bộ trọng số':<30} {'wL':>5} {'wW':>5} {'wT':>5} {'κ':>8}")
    print("-" * 55)

    for name, wL, wW, wT in weight_sets:
        labels_cmp, _, _ = compute_labels(df, wL, wW, wT)
        # Chỉ so sánh các mẫu mà CẢ HAI bộ đều gán nhãn high/low (không phải mid)
        both_mask = ref_mask & (labels_cmp != "mid")
        kappa = cohen_kappa_score(labels_ref[both_mask], labels_cmp[both_mask])
        print(f"{name:<30} {wL:>5.2f} {wW:>5.2f} {wT:>5.2f} {kappa:>8.3f}")


if __name__ == "__main__":
    main()
