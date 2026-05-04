"""
Bilingual label system for pipeline figures.
Set env var LANG_OUT=en for English, LANG_OUT=vi (default) for Vietnamese.

Usage:
    label("length")        → "Chiều dài bông (m)" or "Spike length (m)"
    t("Tiêu đề VI", "EN title")  → picks based on LANG
    fig_dir()              → Path("outputs/figures/vi") or .../en
    rename_cols(df)        → rename df columns to current language
"""

import os
from pathlib import Path

LANG: str = os.environ.get("LANG_OUT", "vi").lower()

# ── Vietnamese labels ────────────────────────────────────────────────────────
VI = {
    "length": "Chiều dài bông (m)",
    "width": "Chiều rộng bông (m)",
    "volume": "Thể tích bông (m³)",
    "inclination": "Góc nghiêng (°)",
    "curvature": "Độ cong",
    "ptnr": "Số điểm 3D",
    "aspect_ratio": "Tỉ lệ dài/rộng",
    "SVI": "Chỉ số sức sống (SVI)",
    "X": "Tọa độ X (m)",
    "Y": "Tọa độ Y (m)",
    "Z": "Độ cao (m)",
    "dist_from_center": "Khoảng cách từ tâm (m)",
    "quadrant": "Góc phần tư",
    "plot_id": "Ô thí nghiệm",
    "posture": "Tư thế bông",
    "zone": "Vùng",
    "erect": "Thẳng đứng",
    "semi-erect": "Hơi nghiêng",
    "prostrate": "Nằm ngang",
    "edge": "Vùng biên",
    "center": "Vùng trung tâm",
    "Biên (edge)": "Vùng biên",
    "Trung tâm (center)": "Vùng trung tâm",
    "ORIGINAL": "Bông gốc",
    "svi_group": "Nhóm sức sống",
    "high": "Nhóm cao (High)",
    "low": "Nhóm thấp (Low)",
}

# ── English labels ───────────────────────────────────────────────────────────
EN = {
    "length": "Spike length (m)",
    "width": "Spike width (m)",
    "volume": "Spike volume (m³)",
    "inclination": "Inclination angle (°)",
    "curvature": "Curvature",
    "ptnr": "Gaussian points",
    "aspect_ratio": "Aspect ratio",
    "SVI": "Spike Vigor Index (SVI)",
    "X": "X coordinate (m)",
    "Y": "Y coordinate (m)",
    "Z": "Elevation (m)",
    "dist_from_center": "Distance from center (m)",
    "quadrant": "Quadrant",
    "plot_id": "Field plot",
    "posture": "Spike posture",
    "zone": "Zone",
    "erect": "Erect",
    "semi-erect": "Semi-erect",
    "prostrate": "Prostrate",
    "edge": "Edge zone",
    "center": "Center zone",
    "Biên (edge)": "Edge zone",
    "Trung tâm (center)": "Center zone",
    "ORIGINAL": "Original",
    "svi_group": "Vigor group",
    "high": "High vigor",
    "low": "Low vigor",
}

# Short labels (for radar chart axes, tight spaces)
VI_SHORT = {
    "length": "Chiều dài",
    "width": "Chiều rộng",
    "volume": "Thể tích",
    "inclination": "Góc nghiêng",
    "curvature": "Độ cong",
    "ptnr": "Điểm 3D",
    "aspect_ratio": "Tỉ lệ dài/rộng",
    "SVI": "Sức sống",
    "plot_id": "Ô TN",
    "posture": "Tư thế",
}
EN_SHORT = {
    "length": "Length",
    "width": "Width",
    "volume": "Volume",
    "inclination": "Inclination",
    "curvature": "Curvature",
    "ptnr": "Gaussian pts",
    "aspect_ratio": "Aspect ratio",
    "SVI": "SVI",
    "plot_id": "Plot",
    "posture": "Posture",
}


def label(key: str, short: bool = False) -> str:
    """Return label in current language. Falls back to key if not found."""
    if LANG == "en":
        d = EN_SHORT if short else EN
    else:
        d = VI_SHORT if short else VI
    return d.get(key, key)


# Alias for backward compat with scripts that import vi()
def vi(key: str, short: bool = False) -> str:
    return label(key, short)


def t(vi_str: str, en_str: str) -> str:
    """Return vi_str or en_str depending on current LANG."""
    return en_str if LANG == "en" else vi_str


def fig_dir() -> Path:
    """Output figure directory for current language. Created automatically."""
    d = Path(f"outputs/figures/{LANG}")
    d.mkdir(parents=True, exist_ok=True)
    return d


def rename_cols(df, short: bool = False):
    """Return copy of DataFrame with columns renamed to current language."""
    d = (EN_SHORT if short else EN) if LANG == "en" else (VI_SHORT if short else VI)
    return df.rename(columns={c: d.get(c, c) for c in df.columns})
