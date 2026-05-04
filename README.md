# XAI Wheat Head Phenotyping Pipeline

Explainable AI pipeline for 3D wheat spike morphological analysis from **Wheat3DGS** point cloud output.  
Built for plant breeding research — answers *which traits separate high-vigor from low-vigor spikes* and *what must change for a spike to reach the top group*.

Bilingual output: Vietnamese (`vi`) for local reports, English (`en`) for international submission.

---

## Problem Definition (IMPORTANT — read before running)

### Target variable: `svi_group` (replaces `plot_id`)

The classification target is **spike quality group** derived from the Spike Vigor Index (SVI):

```
SVI = 0.40 × length_norm + 0.35 × width_norm + 0.25 × (1 − inclination_norm)
```

where each feature is **min-max normalized globally** across all plots combined (not per-plot).

**Grouping rule (Q1/Q3 global split — 2 classes):**

| Group | Condition | Label | Size |
|-------|-----------|-------|------|
| High vigor | SVI > Q3 (global) | `high` | ~25% of spikes |
| Low vigor  | SVI < Q1 (global) | `low`  | ~25% of spikes |
| Excluded   | Q1 ≤ SVI ≤ Q3    | dropped | ~50% of spikes |

The middle 50% is intentionally excluded to create a clear separation between extreme groups — standard practice in phenotyping studies comparing top vs bottom performers. Document this design choice explicitly in the report.

### Why not `plot_id`?

`plot_id` (461, 462, …) identifies the **field location** of each measurement session, not a wheat variety. Statistical tests show the two plots are not significantly different in length (p=0.096) or width (p=0.072) — only inclination differs significantly (p=0.0001). Classifying by plot_id means the model learns measurement-session artifacts, not biologically meaningful spike traits.

---

## Pipeline Overview

```
data/*.xlsx  →  [00] Merge  →  [01] EDA  →  [02] Filter  →  [03] Engineer
                                                                    ↓
                              [10] Counterfactual ← [04–07] ML + XAI
                              [09] Radar           [08] Spatial
```

| Script | Name | Output |
|--------|------|--------|
| `00` | Load & Merge | `data/merged_traits.csv` |
| `01` | EDA | Distribution, boxplot, correlation per plot |
| `02` | Outlier Filter | `data/filtered_traits.csv` |
| `03` | Feature Engineering | `data/engineered_traits.csv`, SVI + svi_group + posture |
| `04` | Decision Tree | Tree figure, confusion matrix, CV score |
| `05` | SHAP Global | Beeswarm per class, bar importance, heatmap |
| `06` | PDP | 1-way + 2-way Partial Dependence Plots |
| `07` | SHAP Local | Waterfall + force plot for 3 key cases |
| `08` | Spatial Analysis | SVI map, heatmap, edge vs center, elevation |
| `09` | Radar & Bar | Radar chart + bar chart comparing high vs low group |
| `10` | Counterfactual (DiCE) | "What must change?" delta heatmap + parallel coords |

---

## Input Data

Place `.xlsx` files exported from Wheat3DGS in `data/`. Filename becomes `plot_id` (used only for spatial analysis and EDA grouping — **not** the classification target).

**Required columns:**

| Column | Description |
|--------|-------------|
| `file_id` | Spike ID (supports `_a`/`_b` duplicate suffix) |
| `length` | Spike length (m), range 0.03–0.25 |
| `width` | Spike width (m) |
| `volume` | Spike volume (m³) |
| `inclination` | Inclination angle (°), range 0–90 |
| `curvature` | Curvature index, range 1–3 |
| `ptnr` | Gaussian point count (3D quality proxy) |
| `X`, `Y`, `Z` | 3D centroid coordinates (m) |

---

## Engineered Features (script `03`)

| Feature | Formula | Notes |
|---------|---------|-------|
| `aspect_ratio` | `length / width` | Shape index |
| `svi_raw` | `0.4×Ln + 0.35×Wn + 0.25×(1−In)` | Normalized **globally** across all plots |
| `svi_group` | `high` if SVI > Q3_global, `low` if SVI < Q1_global, else `NaN` | **Classification target** |
| `posture` | erect (<15°), semi-erect (<35°), prostrate (≥35°) | Ordinal from inclination |
| `dist_from_center` | Euclidean distance from plot centroid | Spatial feature |
| `quadrant` | NE / NW / SE / SW relative to plot centroid | Spatial feature |

**Important:** Q1 and Q3 are computed on the **filtered** dataset (after script `02`) and saved to `outputs/reports/svi_thresholds.txt` for reproducibility.

---

## Models (scripts `04`–`10`)

| Model | Target | Use |
|-------|--------|-----|
| Decision Tree (depth=4) | `svi_group` | White-box: human-readable rules |
| Random Forest (200 trees, depth=8) | `svi_group` | SHAP, PDP, DiCE explanations |

**Note:** The `svi_group` column contains `NaN` for excluded middle spikes. Scripts `04`–`10` must **drop NaN rows** before fitting. EDA scripts `01`–`03` and spatial script `08` use the full dataset.

---

## Key Changes vs Previous Version

| Item | Before | After |
|------|--------|-------|
| Classification target | `plot_id` (461 vs 462) | `svi_group` (high vs low) |
| Label meaning | Field location (no biological meaning) | Spike quality group |
| Normalization for SVI | Per-plot | Global (all plots combined) |
| Middle group | Kept as separate class | Dropped (NaN) |
| Script `09` | Radar per plot | Radar comparing high vs low group |
| Counterfactual direction | plot_462 → plot_461 | `low` → `high` |

---

## Setup

```bash
pip install -r requirements.txt
```

**requirements.txt:**
```
pandas>=2.0
numpy>=1.24
matplotlib>=3.7
seaborn>=0.12
scikit-learn>=1.3
shap>=0.44
scipy>=1.11
openpyxl>=3.1
dice-ml>=0.9
```

---

## Run

```bash
bash run_all.sh          # full pipeline, Vietnamese figures
LANG_OUT=en bash run_all.sh   # English figures
python 05_shap_global.py      # single script
```

**Output locations:**
```
outputs/figures/vi/      ← Vietnamese figures
outputs/figures/en/      ← English figures
outputs/reports/         ← CSV + TXT reports (incl. svi_thresholds.txt)
```

---

## Bilingual System

```python
from labels_vi import label, t, vi, fig_dir
label("length")           # → "Chiều dài bông (m)" or "Spike length (m)"
t("Nhóm tốt", "High vigor")  # → picks current language
fig_dir()                 # → Path("outputs/figures/vi") or .../en
```

---

## Output Figures

| Figure | Description |
|--------|-------------|
| `fig_00` | Engineered features (SVI distribution, svi_group counts, posture) |
| `fig_01` | Trait distributions per plot (EDA only) |
| `fig_02` | Boxplots per plot (before filtering) |
| `fig_03` | Pearson correlation heatmaps per plot + combined |
| `fig_05` | Outlier filtering before/after |
| `fig_06` | Decision tree: high vs low svi_group |
| `fig_07` | Confusion matrix |
| `fig_08_high` | SHAP beeswarm — class `high` |
| `fig_08_low`  | SHAP beeswarm — class `low` |
| `fig_09` | SHAP feature importance bar |
| `fig_10` | SHAP heatmap |
| `fig_11_high` | PDP — class `high` |
| `fig_11_low`  | PDP — class `low` |
| `fig_12` | 2-way PDP: length × inclination |
| `fig_13_best` | SHAP waterfall — highest confidence correct |
| `fig_13_uncertain` | SHAP waterfall — highest entropy |
| `fig_13_wrong` | SHAP waterfall — misclassified |
| `fig_15` | Spatial SVI map top-view (per plot) |
| `fig_17` | Edge vs center zone comparison |
| `fig_19` | Radar chart: high vs low group profile |
| `fig_21` | Counterfactual delta heatmap: low → high |
| `fig_22` | Counterfactual parallel coordinates |

**Removed figures:** `fig_04` (pairplot), `fig_14` (force plot), `fig_16` (interpolated heatmap), `fig_18` (elevation vs length), `fig_20` (bar chart) — redundant with remaining figures.

---

## Project Structure

```
xAI_WheatHead/
├── data/
│   ├── plot_461.xlsx
│   ├── plot_462.xlsx
│   ├── merged_traits.csv       ← after script 00
│   ├── filtered_traits.csv     ← after script 02
│   └── engineered_traits.csv   ← after script 03 (contains svi_group)
├── outputs/
│   ├── figures/
│   │   ├── vi/
│   │   └── en/
│   └── reports/
│       ├── svi_thresholds.txt  ← Q1, Q3 values for reproducibility
│       ├── dt_classification_report.csv
│       ├── shap_values.csv
│       ├── summary_stats.csv
│       ├── decision_rules.txt
│       └── counterfactuals.csv
├── labels_vi.py
├── 00_load_and_merge.py
├── 01_eda.py
├── 02_outlier_filter.py
├── 03_feature_engineering.py
├── 04_white_box.py
├── 05_shap_global.py
├── 06_pdp.py
├── 07_local_explain.py
├── 08_spatial.py
├── 09_radar.py
├── 10_counterfactual.py
├── requirements.txt
└── run_all.sh
```