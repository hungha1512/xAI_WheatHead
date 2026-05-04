#!/usr/bin/env bash
# Chạy toàn bộ pipeline XAI phân tích bông lúa mì (VI + EN)
# Dừng ngay nếu bất kỳ script nào lỗi (set -e)
set -e

echo "======================================================"
echo "  XAI Wheat Head Phenotyping Pipeline"
echo "======================================================"

mkdir -p outputs/figures/vi outputs/figures/en outputs/reports

echo ""
echo "[00] Load & Merge dữ liệu (once)..."
python 00_load_and_merge.py

for lang in vi en; do
    echo ""
    echo "====== Language: $lang ======"
    export LANG_OUT=$lang

    echo "[01] EDA..."
    python 01_eda.py

    echo "[02] Lọc outlier..."
    python 02_outlier_filter.py

    echo "[03] Feature engineering..."
    python 03_feature_engineering.py

    echo "[04] Decision Tree (white-box)..."
    python 04_white_box_model.py

    echo "[05] SHAP global explanation..."
    python 05_shap_global.py

    echo "[06] Partial Dependence Plots..."
    python 06_pdp.py

    echo "[07] SHAP local explanation..."
    python 07_local_explain.py

    echo "[08] Spatial analysis..."
    python 08_spatial_analysis.py

    echo "[09] Radar chart so sánh giống..."
    python 09_radar_comparison.py

    echo "[10] Counterfactual (DiCE)..."
    python 10_counterfactual.py
done

echo ""
echo "======================================================"
echo "  Hoàn thành! Kết quả lưu tại:"
echo "    outputs/figures/vi/  — $(ls outputs/figures/vi/*.png 2>/dev/null | wc -l | tr -d ' ') hình (VI)"
echo "    outputs/figures/en/  — $(ls outputs/figures/en/*.png 2>/dev/null | wc -l | tr -d ' ') hình (EN)"
echo "    outputs/reports/     — $(ls outputs/reports/ 2>/dev/null | wc -l | tr -d ' ') file"
echo "======================================================"
