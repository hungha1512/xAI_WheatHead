"""
Script 00 — Load & Merge
Load tất cả file xlsx từ data/, xử lý file_id trùng, lưu merged_traits.csv
"""

import re
from pathlib import Path

import pandas as pd

DATA_DIR = Path("data")
OUTPUT_CSV = DATA_DIR / "merged_traits.csv"


def extract_base_id(file_id: str) -> str:
    """wh_0001_a → wh_0001, wh_0001 → wh_0001"""
    return re.sub(r"_[a-z]$", "", str(file_id))


def load_plot(path: Path) -> pd.DataFrame:
    df = pd.read_excel(path)
    # plot_id từ tên file: plot_A_traits.xlsx → plot_A
    plot_id = path.stem.replace("_traits", "")
    df["plot_id"] = plot_id
    return df


def resolve_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Với mỗi base_id, giữ candidate có ptnr cao nhất, đánh dấu phần còn lại."""
    df = df.copy()
    df["base_id"] = df["file_id"].apply(extract_base_id)
    df["is_duplicate"] = False

    # Tìm idx tốt nhất cho mỗi (plot_id, base_id)
    best_idx = df.groupby(["plot_id", "base_id"])["ptnr"].idxmax()
    all_idx = set(df.index)
    best_set = set(best_idx.values)
    dup_idx = all_idx - best_set
    df.loc[list(dup_idx), "is_duplicate"] = True

    return df


def main():
    xlsx_files = sorted(DATA_DIR.glob("*.xlsx"))
    if not xlsx_files:
        print("Không tìm thấy file xlsx trong data/. Thêm file rồi chạy lại.")
        return

    frames = [load_plot(f) for f in xlsx_files]
    df = pd.concat(frames, ignore_index=True)
    print(f"Loaded {len(df)} rows từ {len(xlsx_files)} file(s): {[f.name for f in xlsx_files]}")

    df = resolve_duplicates(df)

    n_dup = df["is_duplicate"].sum()
    n_keep = (~df["is_duplicate"]).sum()
    print(f"Tổng: {len(df)} | Giữ lại: {n_keep} | Loại (duplicate): {n_dup}")
    print("\nPer plot:")
    print(df.groupby("plot_id")["is_duplicate"].value_counts().unstack(fill_value=0))

    df.to_csv(OUTPUT_CSV, index=False)
    print(f"\nSaved → {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
