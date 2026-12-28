"""NusaRasa AI — Dashboard Web Interaktif Multi-Task Kuliner Nusantara & Explainable AI.

Desain Minimalis 1-Warna (Deep Botanical Green #234C32 + Warm Cream #FAF8F5):
- Palet monokrom tegas dengan kontras tinggi (WCAG AAA) agar tidak menyatu dengan latar
- Auto-load aset `assets/Logo.jpeg`, `assets/BG-Welcome.jpeg`, dan `assets/BG-All.jpeg`
- Header bersih 2-zona (Brand + 5 Navigasi) tanpa status sistem bertumpuk & tanpa tombol Deploy
- Sidebar khusus Pengaturan Sistem yang ringkas dan rapi
- Peta Interaktif 38 Provinsi Indonesia (Top-K masakan khas) + Peta Daerah Asal di Prediksi Live

Jalankan dari root proyek:
    pdm run streamlit run app.py
"""

from __future__ import annotations

import base64
import gc
import html
import io
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import torch

try:
    from dotenv import load_dotenv
except ImportError:

    def load_dotenv(*_args: Any, **_kwargs: Any) -> bool:
        return False


try:
    from huggingface_hub.utils import HfHubHTTPError
except ImportError:
    HfHubHTTPError = RuntimeError  # type: ignore[misc, assignment]

try:
    from requests.exceptions import RequestException
except ImportError:
    RequestException = OSError  # type: ignore[misc, assignment]

try:
    import plotly.graph_objects as go

    HAS_PLOTLY = True
except ImportError:
    go = None
    HAS_PLOTLY = False

# Dukungan impor fleksibel (root proyek maupun folder src/)
THIS_DIR = Path(__file__).resolve().parent
for _path in (THIS_DIR, THIS_DIR / "src"):
    if _path.exists() and str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from mtl_engine import UnifiedMTLPredictor, get_hf_token, resolve_project_root
from nusantara_data import (
    ISLAND_GROUPS,
    PROVINCES_38,
    detect_culinary_origin,
)

# ==================== PATHS & AUTO-DISCOVERY ASSETS ====================
ROOT_DIR = resolve_project_root()
load_dotenv(ROOT_DIR / ".env")

DATA_DIR = ROOT_DIR / "data_mtl"
MODEL_DIR = ROOT_DIR / "artifacts" / "models"
METRICS_DIR = ROOT_DIR / "artifacts" / "metrics"
FIG_DIR = ROOT_DIR / "artifacts" / "figures"

MODEL_EXCEPTIONS = (
    FileNotFoundError,
    OSError,
    ValueError,
    KeyError,
    RuntimeError,
    ImportError,
    HfHubHTTPError,
    RequestException,
)

IMG_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".svg"}
MIME_MAP = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".svg": "image/svg+xml",
}


def discover_ui_assets(root: Path) -> dict[str, Path | None]:
    """Deteksi otomatis Logo.jpeg, BG-Welcome.jpeg, dan BG-All.jpeg dari `assets/` atau `asset/`."""
    candidate_dirs = [
        root / "assets",
        root / "asset",
        THIS_DIR / "assets",
        THIS_DIR / "asset",
    ]
    seen_dirs: list[Path] = []
    for d in candidate_dirs:
        if (
            d.exists()
            and d.is_dir()
            and d.resolve() not in [x.resolve() for x in seen_dirs]
        ):
            seen_dirs.append(d)

    all_imgs: list[Path] = []
    for d in seen_dirs:
        for f in sorted(d.iterdir()):
            if f.is_file() and f.suffix.lower() in IMG_EXTS:
                all_imgs.append(f)

    def _find_by_keywords(keywords: tuple[str, ...], exclude: set[Path]) -> Path | None:
        for kw in keywords:
            for f in all_imgs:
                if f not in exclude and f.stem.lower() == kw:
                    return f
        for kw in keywords:
            for f in all_imgs:
                if f not in exclude and kw in f.stem.lower():
                    return f
        return None

    used: set[Path] = set()
    logo_path = _find_by_keywords(("logo", "nusarasa", "emblem", "brand", "icon"), used)
    if logo_path:
        used.add(logo_path)

    welcome_bg = _find_by_keywords(
        ("bg-welcome", "bg_welcome", "welcome", "hero", "landing"), used
    )
    if welcome_bg:
        used.add(welcome_bg)

    main_bg = _find_by_keywords(
        ("bg-all", "bg_all", "main", "all", "background", "bg"), used
    )
    if main_bg:
        used.add(main_bg)

    return {
        "asset_dir": seen_dirs[0] if seen_dirs else None,
        "logo": logo_path,
        "welcome_bg": welcome_bg,
        "main_bg": main_bg,
    }


UI_ASSETS = discover_ui_assets(ROOT_DIR)
_favicon: Any = "🌿"
if UI_ASSETS["logo"] is not None and UI_ASSETS["logo"].suffix.lower() in {
    ".png",
    ".jpg",
    ".jpeg",
    ".webp",
}:
    _favicon = str(UI_ASSETS["logo"])

st.set_page_config(
    page_title="NusaRasa AI — Kuliner Nusantara & Deteksi Alergen",
    page_icon=_favicon,
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ==================== MONOCHROME 1-COLOR DESIGN TOKENS ====================
MONO_RAMP = ["#183523", "#234C32", "#4B785B", "#95B3A0"]
NAV_PAGES = ["Beranda", "Prediksi Live", "Batch Query", "Benchmark", "About"]

MODEL_REGISTRY = {
    "indobert": {
        "short": "IndoBERT",
        "label": "IndoBERT-base-p1 (F1: 0.9706)",
        "full_label": "IndoBERT-base-p1 (MTL)",
        "meta": "Composite F1: 0.9706 • Multi-Task",
        "file": MODEL_DIR / "indobert_mtl_best.pt",
        "artifact": "indobert_mtl_best.pt",
    },
    "bilstm": {
        "short": "BiLSTM",
        "label": "BiLSTM + Attention (F1: 0.9703)",
        "full_label": "BiLSTM + Attention (Scratch)",
        "meta": "Composite F1: 0.9703 • 4.16M Params",
        "file": MODEL_DIR / "bilstm_mtl_best.pt",
        "artifact": "bilstm_mtl_best.pt",
    },
    "xlmr": {
        "short": "XLM-R",
        "label": "XLM-RoBERTa-base (F1: 0.9698)",
        "full_label": "XLM-RoBERTa-base (MTL)",
        "meta": "Best Metode: 0.9175 • Multi-Task",
        "file": MODEL_DIR / "xlmr_mtl_best.pt",
        "artifact": "xlmr_mtl_best.pt",
    },
    "tfidf": {
        "short": "TF-IDF",
        "label": "Baseline TF-IDF + LogReg (F1: 0.9025)",
        "full_label": "Baseline TF-IDF + LogReg",
        "meta": "Baseline Klasik • F1: 0.9025",
        "file": MODEL_DIR / "tfidf_baseline.joblib",
        "artifact": "tfidf_baseline.joblib",
    },
}

LIVE_PRESETS: dict[str, dict[str, str]] = {}
for _p in PROVINCES_38.values():
    _d0 = _p["dishes"][0]
    LIVE_PRESETS[f"{_d0['title']} ({_p['name']})"] = {
        "title": _d0["title"],
        "ingredients": _d0["ingredients"],
        "steps": _d0["steps"],
    }
LIVE_PRESETS["Macaroni Schotel Panggang (Umum / Fusion • Dairy, Gluten, Telur)"] = {
    "title": "Macaroni Schotel Panggang Keju Susu",
    "ingredients": (
        "200 gr makaroni tepung terigu rebus, 250 ml susu cair full cream, 100 gr keju cheddar parut, "
        "50 gr keju mozzarella, 2 sdm mentega, 2 sdm tepung terigu, 2 butir telur kocok lepas, "
        "100 gr daging asap, bawang bombay, pala bubuk, merica, garam"
    ),
    "steps": (
        "Lelehkan mentega, tumis bawang bombay dan daging asap, masukkan tepung terigu lalu tuang susu cair sedikit demi sedikit. "
        "Tambahkan keju cheddar, makaroni, dan telur kocok, aduk rata. "
        "Tuang ke loyang, taburi keju mozzarella, lalu panggang di oven suhu 180 C selama 30 menit."
    ),
}


# ==================== ARTIFACT & HF HUB HELPERS ====================
def is_cloud_env() -> bool:
    return Path("/mount/src").exists() or bool(os.getenv("STREAMLIT_SHARING_MODE"))


def has_hf_hub_fallback() -> bool:
    return bool(get_hf_token(ROOT_DIR))


def get_selectable_model_keys() -> list[str]:
    """Di Streamlit Cloud CPU/RAM terbatas, hindari memuat XLM-R (1.12 GB) secara default."""
    keys = list(MODEL_REGISTRY.keys())
    if is_cloud_env() and not torch.cuda.is_available():
        return [k for k in keys if k != "xlmr"]
    return keys


def render_model_availability_notice(selected_key: str, context: str = "live") -> None:
    info = MODEL_REGISTRY[selected_key]
    if info["file"].exists():
        return
    if has_hf_hub_fallback():
        st.info(
            f"Checkpoint `{info['artifact']}` belum ada di `{MODEL_DIR}` — "
            "akan diunduh otomatis dari Hugging Face Hub (`3cdiqolbu/nusarasa-mtl-models`) saat inferensi."
        )
    elif context == "batch":
        st.error(
            "File model belum ditemukan di `artifacts/models/` dan `HF_TOKEN` belum diatur di Secrets."
        )
    else:
        st.error(
            f"Belum ada file model di `{MODEL_DIR}` dan `HF_TOKEN` belum diatur di Secrets."
        )


# ==================== ZERO-LEAK HTML & ASSET HELPERS ====================
def render_html(markup: str) -> None:
    """Hilangkan indentasi baris agar Streamlit Markdown tidak pernah merender HTML sebagai blok kode."""
    cleaned = "\n".join(line.lstrip() for line in markup.splitlines() if line.strip())
    st.markdown(cleaned, unsafe_allow_html=True)


@st.cache_data
def file_to_data_uri(path_str: str) -> str:
    p = Path(path_str)
    mime = MIME_MAP.get(p.suffix.lower(), "image/jpeg")
    b64 = base64.b64encode(p.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def get_brand_logo_html(size_px: int = 42) -> str:
    """Render `assets/Logo.jpeg` menyatu bersih di atas permukaan Warm Cream."""
    logo_file = UI_ASSETS["logo"]
    if logo_file is not None and logo_file.exists():
        uri = file_to_data_uri(str(logo_file))
        return (
            f'<div style="width:{size_px}px;height:{size_px}px;border-radius:11px;overflow:hidden;'
            f"background:#FAF8F5;border:1px solid #DFDDD6;display:inline-flex;align-items:center;"
            f'justify-content:center;flex-shrink:0;">'
            f'<img src="{uri}" alt="Logo NusaRasa AI" style="width:100%;height:100%;object-fit:contain;padding:2px;mix-blend-mode:multiply;" />'
            f"</div>"
        )
    return (
        f'<div style="width:{size_px}px;height:{size_px}px;border-radius:11px;background:#234C32;color:#FAF8F5;'
        f'display:inline-flex;align-items:center;justify-content:center;flex-shrink:0;">'
        f'<svg width="{int(size_px * 0.58)}" height="{int(size_px * 0.58)}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9">'
        f'<path d="M12 3l7 3v5c0 4.5-3 8.3-7 9.5C8 19.3 5 15.5 5 11V6l7-3z"></path>'
        f'<polygon points="12,7.5 15.2,14 8.8,14" fill="currentColor" stroke="none"></polygon>'
        f"</svg></div>"
    )


def get_brand_wordmark_html(
    title_size: str = "1.14rem", show_subtitle: bool = True
) -> str:
    """Wordmark 1-warna tegas: Charcoal Ink + Deep Botanical Green."""
    sub = (
        '<div style="font-size:11px;color:#5D6961;font-weight:500;line-height:1.2;">'
        "Kuliner Nusantara &amp; Keamanan Pangan</div>"
        if show_subtitle
        else ""
    )
    return (
        f'<div><div style="font-size:{title_size};font-weight:800;line-height:1.15;letter-spacing:-0.025em;color:#17201A;">'
        f'NusaRasa <span style="color:#234C32;">AI</span></div>{sub}</div>'
    )


def render_fig(fig: plt.Figure, caption: str | None = None) -> None:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    cap = (
        f'<div style="text-align:center;font-size:0.80rem;color:#6E7871;margin-top:4px;">{html.escape(caption)}</div>'
        if caption
        else ""
    )
    render_html(
        f'<div style="width:100%;margin-bottom:0.5rem;">'
        f'<img src="data:image/png;base64,{b64}" style="width:100%;height:auto;border-radius:10px;border:1px solid #E4E0D8;" />'
        f"{cap}</div>"
    )


def render_image_file(img_path: Path, caption: str | None = None) -> None:
    uri = file_to_data_uri(str(img_path))
    cap = (
        f'<div style="text-align:center;font-size:0.82rem;color:#49544D;margin-top:4px;">{html.escape(caption)}</div>'
        if caption
        else ""
    )
    render_html(
        f'<div style="width:100%;margin-bottom:0.75rem;">'
        f'<img src="{uri}" style="width:100%;height:auto;border-radius:10px;border:1px solid #E4E0D8;" />'
        f"{cap}</div>"
    )


def format_size(path: Path) -> str:
    if not path.exists():
        return "HF Hub" if has_hf_hub_fallback() else "belum ada"
    mb = path.stat().st_size / (1024**2)
    return f"{mb / 1024:.2f} GB" if mb >= 1024 else f"{mb:.0f} MB"


def render_xai_highlight_html(word_weights: list[tuple[str, float]]) -> str:
    """Sorotan token XAI monokrom Deep Botanical Green (#234C32) dengan tag struktural tegas."""
    if not word_weights:
        return '<p style="color:#6E7871;"><em>Tidak ada token untuk divisualisasikan.</em></p>'

    raw_vals = np.array([max(0.0, float(w)) for _, w in word_weights], dtype=np.float32)
    max_val = float(raw_vals.max()) if len(raw_vals) > 0 else 1.0
    if max_val <= 1e-12:
        max_val = 1.0

    sections: list[list[str]] = [[]]
    for word, w in word_weights:
        lw = word.lower()
        safe = html.escape(word)
        if lw in {"[judul]", "[bahan]", "[langkah]"}:
            if sections[-1]:
                sections.append([])
            sections[-1].append(
                f'<span style="display:inline-block;background:#17201A;color:#FAF8F5;'
                f"font-family:'JetBrains Mono',monospace;font-size:11.5px;font-weight:600;"
                f'padding:2px 8px;border-radius:6px;margin-right:6px;vertical-align:middle;">{safe.upper()}</span>'
            )
            continue

        norm = min(1.0, max(0.0, float(w) / max_val))
        alpha = round(0.10 + 0.72 * (norm**0.65), 3) if norm > 0.04 else 0.0
        txt_col = "#FFFFFF" if alpha >= 0.50 else "#17201A"
        bg = f"rgba(35, 76, 50, {alpha})" if alpha > 0 else "transparent"
        fw = "600" if norm >= 0.22 else "400"
        sections[-1].append(
            f'<span title="Bobot Atribusi: {w:.4f}" style="display:inline-block;padding:1px 5px;margin:2px 1px;'
            f'border-radius:6px;background:{bg};color:{txt_col};font-weight:{fw};">{safe}</span>'
        )

    paragraphs = "".join(
        f'<p style="margin:0 0 10px 0;line-height:1.95;font-size:14px;color:#17201A;">{" ".join(sec)}</p>'
        for sec in sections
        if sec
    )
    return f'<div style="background:#FAF8F5;border:1px solid #E4E0D8;border-radius:12px;padding:16px 18px;">{paragraphs}</div>'


# ==================== INTERACTIVE 38-PROVINCE MAP (MONOCHROME) ====================
def build_plotly_indonesia_map(
    active_code: str | None,
    island_filter: str = "Semua Wilayah",
    height: int = 440,
    compact_origin_mode: bool = False,
):
    """Peta Interaktif 38 Provinsi Indonesia dalam skema monokrom Deep Botanical Green."""
    assert go is not None

    provs_all = list(PROVINCES_38.values())
    provs_visible = (
        [p for p in provs_all if p["island"] == island_filter]
        if island_filter != "Semua Wilayah"
        else provs_all
    )

    others = [p for p in provs_visible if p["code"] != active_code]
    active_p = PROVINCES_38.get(active_code) if active_code is not None else None

    fig = go.Figure()

    if others:
        fig.add_trace(
            go.Scattergeo(
                lat=[p["lat"] for p in others],
                lon=[p["lon"] for p in others],
                text=[p["name"] for p in others],
                customdata=[
                    [p["code"], p["name"], p["capital"], p["island"]] for p in others
                ],
                hovertemplate=(
                    "<b>%{text}</b><br>"
                    "Ibu Kota: %{customdata[2]} • %{customdata[3]}<br>"
                    "<i>Klik pin untuk melihat Top-K masakan khas</i><extra></extra>"
                ),
                mode="markers",
                marker={
                    "size": 8.5 if not compact_origin_mode else 6.5,
                    "color": "#6E8F79" if not compact_origin_mode else "#A8BCAE",
                    "opacity": 0.90 if not compact_origin_mode else 0.55,
                    "line": {"width": 1.3, "color": "#FAF8F5"},
                },
                name="38 Provinsi Nusantara",
                showlegend=False,
            )
        )

    if active_p is not None:
        fig.add_trace(
            go.Scattergeo(
                lat=[active_p["lat"]],
                lon=[active_p["lon"]],
                mode="markers",
                marker={
                    "size": 26,
                    "color": "rgba(35, 76, 50, 0.22)",
                    "line": {"width": 1.4, "color": "#234C32"},
                },
                hoverinfo="skip",
                showlegend=False,
            )
        )
        top_preview = ", ".join(d["title"] for d in active_p["dishes"][:2])
        fig.add_trace(
            go.Scattergeo(
                lat=[active_p["lat"]],
                lon=[active_p["lon"]],
                text=[f"  {active_p['name']}"],
                textposition="top center",
                textfont={
                    "family": "Plus Jakarta Sans",
                    "size": 12,
                    "color": "#183523",
                },
                customdata=[
                    [
                        active_p["code"],
                        active_p["name"],
                        active_p["capital"],
                        top_preview,
                    ]
                ],
                hovertemplate=(
                    "<b>%{customdata[1]}</b> (Aktif)<br>"
                    "Ibu Kota: %{customdata[2]}<br>"
                    "Khas: %{customdata[3]}<extra></extra>"
                ),
                mode="markers+text",
                marker={
                    "size": 14,
                    "color": "#183523",
                    "line": {"width": 2.4, "color": "#FAF8F5"},
                },
                name="Provinsi Terpilih",
                showlegend=False,
            )
        )

    if island_filter == "Semua Wilayah" or not provs_visible:
        lat_range = [-11.5, 6.8]
        lon_range = [94.2, 141.8]
    else:
        lats = [p["lat"] for p in provs_visible]
        lons = [p["lon"] for p in provs_visible]
        lat_range = [min(lats) - 2.6, max(lats) + 2.6]
        lon_range = [min(lons) - 3.5, max(lons) + 3.5]

    fig.update_geos(
        resolution=50,
        showcountries=True,
        countrycolor="#DCD7CD",
        countrywidth=0.8,
        showcoastlines=True,
        coastlinecolor="#97A89D",
        coastlinewidth=1.0,
        showland=True,
        landcolor="#EBE8E0",
        showocean=True,
        oceancolor="#F8F6F1",
        showlakes=True,
        lakecolor="#F8F6F1",
        lataxis={
            "range": lat_range,
            "showgrid": True,
            "gridcolor": "rgba(35,76,50,0.08)",
        },
        lonaxis={
            "range": lon_range,
            "showgrid": True,
            "gridcolor": "rgba(35,76,50,0.08)",
        },
        projection_type="mercator",
        bgcolor="#F8F6F1",
    )
    fig.update_layout(
        margin={"l": 0, "r": 0, "t": 0, "b": 0},
        height=height,
        paper_bgcolor="#F8F6F1",
        plot_bgcolor="#F8F6F1",
        clickmode="event+select",
        dragmode="pan",
    )
    return fig


def build_svg_38_fallback_map(
    active_code: str | None, island_filter: str = "Semua Wilayah"
) -> str:
    """Fallback SVG 38 provinsi monokrom Deep Botanical Green."""

    def _proj(lat: float, lon: float) -> tuple[float, float]:
        x = 30.0 + ((lon - 94.5) / (141.5 - 94.5)) * 760.0
        y = 30.0 + ((6.5 - lat) / (6.5 - (-11.2))) * 255.0
        return round(x, 1), round(y, 1)

    pins = []
    for code, p in PROVINCES_38.items():
        if island_filter != "Semua Wilayah" and p["island"] != island_filter:
            continue
        cx, cy = _proj(p["lat"], p["lon"])
        is_act = code == active_code
        pulse = (
            f'<circle class="pin-pulse-ring" cx="{cx}" cy="{cy}" r="11" fill="#234C32"></circle>'
            if is_act
            else ""
        )
        r = "7.5" if is_act else "4.8"
        fill = "#183523" if is_act else "#6E8F79"
        lbl = (
            f'<text x="{cx}" y="{cy - 11}" text-anchor="middle" fill="#183523" '
            f'style="font-size:11.5px;font-weight:700;">{html.escape(p["name"])}</text>'
            if is_act
            else ""
        )
        pins.append(
            f'<a href="?page=Beranda&region={code}" target="_self" style="text-decoration:none;">'
            f'<g style="cursor:pointer;"><title>{html.escape(p["name"])} ({html.escape(p["capital"])})</title>'
            f'<circle cx="{cx}" cy="{cy}" r="11" fill="transparent"></circle>{pulse}'
            f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="{fill}" stroke="#FAF8F5" stroke-width="1.6"></circle>{lbl}</g></a>'
        )

    return (
        '<div style="background:#F8F6F1;border:1px solid #E4E0D8;border-radius:0 0 14px 14px;padding:14px 16px;">'
        '<svg viewBox="0 0 820 315" style="width:100%;height:auto;display:block;" role="img" aria-label="Peta 38 Provinsi Indonesia">'
        '<line x1="20" y1="125" x2="800" y2="125" stroke="#234C32" stroke-width="0.5" stroke-dasharray="4 4" opacity="0.22"></line>'
        '<line x1="20" y1="215" x2="800" y2="215" stroke="#234C32" stroke-width="0.5" stroke-dasharray="4 4" opacity="0.22"></line>'
        '<g fill="#EBE8E0" stroke="#97A89D" stroke-width="1.0" stroke-linejoin="round">'
        '<path d="M40,46 L68,42 L106,82 L148,134 L196,196 L180,210 L132,162 L84,108 L46,66 Z"></path>'
        '<path d="M198,216 L264,218 L342,226 L388,236 L380,248 L308,244 L214,234 Z"></path>'
        '<path d="M394,238 L420,238 L422,248 L394,248 Z"></path>'
        '<path d="M430,242 L516,244 L524,254 L430,252 Z"></path>'
        '<path d="M524,258 L570,254 L574,264 L528,268 Z"></path>'
        '<path d="M262,102 L310,66 L364,68 L402,94 L390,148 L352,174 L290,170 L256,136 Z"></path>'
        '<path d="M438,108 L496,92 L522,104 L486,120 L488,154 L468,186 L444,196 L432,158 Z"></path>'
        '<path d="M548,96 L568,94 L574,116 L552,126 Z"></path>'
        '<path d="M546,154 L582,152 L586,164 L548,166 Z"></path>'
        '<path d="M614,126 L662,114 L718,136 L778,152 L786,228 L740,214 L676,184 L622,152 Z"></path>'
        "</g>" + "".join(pins) + "</svg></div>"
    )


# ==================== SESSION STATE & QUERY PARAMS ====================
def init_session_state() -> None:
    defaults = {
        "entered_dashboard": False,
        "active_page": "Beranda",
        "selected_province": "jatim",
        "island_filter": "Semua Wilayah",
        "top_k_dishes": 3,
        "device_choice": "CUDA GPU" if torch.cuda.is_available() else "CPU",
        "ablation_mode": False,
        "live_title": PROVINCES_38["jatim"]["dishes"][0]["title"],
        "live_ingredients": PROVINCES_38["jatim"]["dishes"][0]["ingredients"],
        "live_steps": PROVINCES_38["jatim"]["dishes"][0]["steps"],
        "xai_head": "alergen",
        "auto_run_live": False,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

    selectable = get_selectable_model_keys()
    if (
        "model_key" not in st.session_state
        or st.session_state["model_key"] not in selectable
    ):
        avail = [k for k in selectable if MODEL_REGISTRY[k]["file"].exists()]
        st.session_state["model_key"] = avail[0] if avail else selectable[0]

    qp = st.query_params
    if "region" in qp and qp["region"] in PROVINCES_38:
        st.session_state["entered_dashboard"] = True
        st.session_state["active_page"] = "Beranda"
        st.session_state["selected_province"] = qp["region"]
        st.query_params.clear()
    elif "page" in qp and qp["page"] in NAV_PAGES:
        st.session_state["entered_dashboard"] = True
        st.session_state["active_page"] = qp["page"]
        st.query_params.clear()


init_session_state()


# ==================== CACHED MODEL & BENCHMARK LOADERS ====================
@st.cache_resource(max_entries=1, show_spinner=False)
def load_predictor(model_key: str, device_str: str) -> UnifiedMTLPredictor:
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()
    return UnifiedMTLPredictor(
        model_key=model_key,
        model_dir=MODEL_DIR,
        data_dir=DATA_DIR,
        device=device_str,
    )


@st.cache_data
def load_benchmark_artifacts():
    comp_path = METRICS_DIR / "all_models_comparison.csv"
    comp_df = pd.read_csv(comp_path) if comp_path.exists() else None

    metric_jsons: dict[str, dict] = {}
    for key, fname in [
        ("indobert", "metrics_indobert_mtl.json"),
        ("bilstm", "metrics_bilstm_mtl.json"),
        ("xlmr", "metrics_xlmr_mtl.json"),
        ("tfidf", "metrics_tfidf_baseline.json"),
    ]:
        fp = METRICS_DIR / fname
        if fp.exists():
            with open(fp, "r", encoding="utf-8") as f:
                metric_jsons[key] = json.load(f)

    histories: dict[str, pd.DataFrame] = {}
    for key, fname in [
        ("BiLSTM + Attention", "history_bilstm_mtl.csv"),
        ("IndoBERT-base-p1", "history_indobert_mtl.csv"),
        ("XLM-RoBERTa-base", "history_xlmr_mtl.csv"),
    ]:
        fp = METRICS_DIR / fname
        if fp.exists():
            histories[key] = pd.read_csv(fp)

    return comp_df, metric_jsons, histories


# ==================== GLOBAL MONOCHROME CSS ====================
def inject_global_css(is_welcome: bool, bg_uri: str | None = None) -> None:
    sidebar_hide_css = (
        '[data-testid="stSidebar"], [data-testid="collapsedControl"] { display: none !important; }'
        if is_welcome
        else ""
    )

    if is_welcome and bg_uri:
        app_bg_css = (
            f".stApp {{"
            f"background-color: var(--bg);"
            f"background-image: linear-gradient(96deg, rgba(250,248,245,0.95) 0%, rgba(250,248,245,0.86) 44%, rgba(250,248,245,0.16) 72%, rgba(250,248,245,0.0) 100%), url('{bg_uri}');"
            f"background-size: cover;"
            f"background-position: right center;"
            f"background-attachment: fixed;"
            f"}}"
        )
    elif (not is_welcome) and bg_uri:
        app_bg_css = (
            f".stApp {{"
            f"background-color: var(--bg);"
            f"background-image: linear-gradient(180deg, rgba(250,248,245,0.28) 0%, rgba(250,248,245,0.18) 50%, rgba(250,248,245,0.28) 100%), url('{bg_uri}');"
            f"background-size: cover;"
            f"background-position: center bottom;"
            f"background-attachment: fixed;"
            f"}}"
        )
    else:
        app_bg_css = ".stApp { background-color: var(--bg); }"

    render_html(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600&display=swap');

        :root {{
            --brand: #234C32;
            --brand-dark: #183523;
            --brand-mid: #3D6B4E;
            --brand-soft: #EEF4EF;
            --brand-border: #C5D7CA;
            --bg: #FAF8F5;
            --surface: rgba(255, 255, 255, 0.92);
            --border: #E4E0D8;
            --border-strong: #D0CAC0;
            --ink: #17201A;
            --ink-sub: #49544D;
            --ink-muted: #6E7871;
        }}

        html, body, [class*="css"] {{
            font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
            color: var(--ink);
            accent-color: var(--brand);
        }}
        {app_bg_css}

        #MainMenu, footer,
        [data-testid="stDecoration"],
        [data-testid="stAppDeployButton"],
        [data-testid="stToolbarActions"],
        [data-testid="stStatusWidget"],
        .stDeployButton {{
            display: none !important;
        }}
        header[data-testid="stHeader"] {{
            background: transparent !important;
            height: 2.0rem !important;
        }}
        .block-container {{
            padding-top: 0.45rem !important;
            padding-bottom: 2.5rem !important;
            max-width: 1360px !important;
        }}

        [data-testid="stSidebar"] {{
            background-color: rgba(250, 248, 245, 0.97) !important;
            border-right: 1px solid var(--border) !important;
            backdrop-filter: blur(8px);
        }}
        [data-testid="stSidebar"] .block-container {{ padding-top: 1.1rem !important; }}
        {sidebar_hide_css}

        .nr-topbar-line {{
            height: 3px;
            width: 100%;
            border-radius: 999px;
            background: var(--brand);
            margin-bottom: 14px;
        }}

        @keyframes mapPulse {{
            0% {{ transform: scale(0.95); opacity: 0.78; }}
            70% {{ transform: scale(1.95); opacity: 0; }}
            100% {{ transform: scale(1.95); opacity: 0; }}
        }}
        .pin-pulse-ring {{
            animation: mapPulse 2.2s cubic-bezier(0.2, 0, 0, 1) infinite;
            transform-box: fill-box;
            transform-origin: center;
        }}

        div[role="radiogroup"] label[data-baseweb="radio"] > div:first-child {{
            border-color: var(--brand) !important;
        }}
        div[role="radiogroup"] label[data-baseweb="radio"] > div:first-child > div {{
            background-color: var(--brand) !important;
        }}
        [data-testid="stCheckbox"] span[role="checkbox"][aria-checked="true"],
        [data-baseweb="checkbox"] input:checked + div {{
            background-color: var(--brand) !important;
            border-color: var(--brand) !important;
        }}
        [data-baseweb="slider"] div[role="slider"] {{
            background-color: var(--brand) !important;
            border-color: var(--brand) !important;
        }}

        .stButton > button[kind="primary"] {{
            background-color: var(--brand) !important;
            color: #FFFFFF !important;
            border: 1px solid var(--brand) !important;
            border-radius: 10px !important;
            font-weight: 700 !important;
            padding: 0.48rem 1.05rem !important;
            white-space: nowrap !important;
            box-shadow: 0 2px 6px rgba(35, 76, 50, 0.18) !important;
            transition: all 150ms ease-out !important;
        }}
        .stButton > button[kind="primary"]:hover {{
            background-color: var(--brand-dark) !important;
            border-color: var(--brand-dark) !important;
        }}
        .stButton > button[kind="secondary"] {{
            background-color: rgba(255, 255, 255, 0.92) !important;
            color: var(--ink) !important;
            border: 1px solid var(--border) !important;
            border-radius: 10px !important;
            font-weight: 600 !important;
            padding: 0.44rem 0.90rem !important;
            white-space: nowrap !important;
            transition: all 150ms ease-out !important;
        }}
        .stButton > button[kind="secondary"]:hover {{
            background-color: var(--brand-soft) !important;
            color: var(--brand-dark) !important;
            border-color: var(--brand-border) !important;
        }}

        .stTextInput input, .stTextArea textarea, .stSelectbox [data-baseweb="select"] > div {{
            background-color: rgba(250, 248, 245, 0.96) !important;
            border: 1px solid var(--border-strong) !important;
            border-radius: 10px !important;
            color: var(--ink) !important;
        }}
        .stTextInput input:focus, .stTextArea textarea:focus {{
            background-color: #FFFFFF !important;
            border-color: var(--brand) !important;
            box-shadow: 0 0 0 1px var(--brand) !important;
        }}
        [data-testid="stVerticalBlockBorderWrapper"] {{
            background-color: var(--surface) !important;
            border-color: var(--border) !important;
            border-radius: 14px !important;
            backdrop-filter: blur(8px);
        }}

        .nr-card {{
            background: var(--surface);
            backdrop-filter: blur(8px);
            border: 1px solid var(--border);
            border-radius: 14px;
            padding: 18px 20px;
            box-shadow: 0 2px 8px rgba(23, 32, 26, 0.04);
        }}
        .nr-banner {{
            background: var(--surface);
            backdrop-filter: blur(8px);
            border: 1px solid var(--border);
            border-top: 3px solid var(--brand);
            border-radius: 14px;
            padding: 20px 24px;
            text-align: center;
            margin-bottom: 16px;
            box-shadow: 0 2px 8px rgba(23, 32, 26, 0.035);
        }}
        .nr-banner h1 {{
            margin: 0;
            font-size: 1.48rem;
            font-weight: 800;
            color: var(--ink);
            letter-spacing: -0.025em;
        }}
        .nr-banner p {{
            margin: 6px auto 0 auto;
            font-size: 0.91rem;
            color: var(--ink-sub);
            max-width: 740px;
        }}
        .nr-mono {{
            font-family: 'JetBrains Mono', monospace !important;
            font-variant-numeric: tabular-nums;
        }}

        .nr-pill-neutral {{
            display: inline-flex; align-items: center; gap: 5px;
            padding: 4px 11px; border-radius: 999px;
            background: #FAF8F5; color: var(--ink); border: 1px solid var(--border-strong);
            font-size: 12px; font-weight: 600;
        }}
        .nr-pill-soft {{
            display: inline-flex; align-items: center; gap: 5px;
            padding: 4px 11px; border-radius: 999px;
            background: var(--brand-soft); color: var(--brand-dark); border: 1px solid var(--brand-border);
            font-size: 12px; font-weight: 600;
        }}
        .nr-pill-solid {{
            display: inline-flex; align-items: center; gap: 5px;
            padding: 3px 10px; border-radius: 999px;
            background: var(--brand); color: #FFFFFF; border: 1px solid var(--brand);
            font-size: 11.5px; font-weight: 700;
            letter-spacing: 0.02em;
        }}

        .nr-table {{ width: 100%; border-collapse: collapse; font-size: 13.5px; }}
        .nr-table th {{
            text-align: left; padding: 11px 14px; font-size: 11.5px; font-weight: 700;
            text-transform: uppercase; letter-spacing: 0.04em; color: var(--ink-muted);
            border-bottom: 1px solid var(--border); background: #FAF8F5;
        }}
        .nr-table td {{ padding: 10px 14px; border-bottom: 1px solid #F0ECE4; color: var(--ink); }}
        .nr-table tr:hover td {{ background: rgba(238, 244, 239, 0.55); }}
        </style>
        """
    )


# ==================== SCREEN 0: WELCOME PAGE ====================
def render_landing_page() -> None:
    bg_uri = (
        file_to_data_uri(str(UI_ASSETS["welcome_bg"]))
        if UI_ASSETS["welcome_bg"]
        else None
    )
    inject_global_css(is_welcome=True, bg_uri=bg_uri)

    render_html('<div class="nr-topbar-line"></div>')

    t_left, _, t_right = st.columns([1.8, 2.2, 0.85], vertical_alignment="center")
    with t_left:
        render_html(
            f'<div style="display:flex;align-items:center;gap:12px;">'
            f"{get_brand_logo_html(size_px=44)}"
            f"{get_brand_wordmark_html(title_size='1.24rem', show_subtitle=True)}"
            f"</div>"
        )
    with t_right:
        if st.button(
            "Tentang Sistem", key="landing_about_btn", use_container_width=True
        ):
            st.session_state["entered_dashboard"] = True
            st.session_state["active_page"] = "About"
            st.rerun()

    render_html('<div style="height:30px;"></div>')

    col_l, col_r = st.columns([1.28, 1.0], gap="large")

    with col_l:
        render_html(
            '<div style="background:rgba(250,248,245,0.84);backdrop-filter:blur(6px);border-radius:18px;padding:30px 30px 26px 30px;border:1px solid #E4E0D8;box-shadow:0 8px 28px rgba(23,32,26,0.05);">'
            '<div style="display:inline-flex;align-items:center;gap:6px;padding:4px 12px;border-radius:999px;background:#EEF4EF;border:1px solid #C5D7CA;margin-bottom:18px;">'
            '<span style="font-size:11px;font-weight:700;letter-spacing:0.06em;color:#234C32;text-transform:uppercase;">KULINER NUSANTARA × KEAMANAN PANGAN AI</span></div>'
            '<h1 style="font-size:2.62rem;line-height:1.15;font-weight:800;color:#17201A;letter-spacing:-0.03em;margin:0 0 16px 0;">'
            'Kenali Rasa Nusantara, Lindungi Kesehatan dari <span style="color:#234C32;">Alergen Pangan</span>.</h1>'
            '<p style="font-size:1.01rem;line-height:1.68;color:#49544D;margin:0;">'
            "Platform kecerdasan buatan <strong>Multi-Task</strong> yang memetakan ragam kuliner tradisional dari <strong>38 provinsi Indonesia</strong> yang dapat mendeteksi kategori hidangan, metode memasak, dan 6 alergen pangan utama secara transparan hingga level kata.</p>"
            "</div>"
        )

        render_html('<div style="height:16px;"></div>')
        cta_col, info_col = st.columns([1.05, 1.45], vertical_alignment="center")
        with cta_col:
            if st.button(
                "MULAI",
                key="landing_go_btn",
                type="primary",
                use_container_width=True,
            ):
                st.session_state["entered_dashboard"] = True
                st.session_state["active_page"] = "Beranda"
                st.rerun()
        with info_col:
            render_html(
                '<div style="font-size:13px;color:#49544D;font-weight:500;">Masuk ke Beranda &amp; Prediksi Live</div>'
            )

    with col_r:
        render_html('<div style="height:142px;"></div>')
        render_html(
            '<div style="background:rgba(255,255,255,0.92);backdrop-filter:blur(10px);border:1px solid #E4E0D8;border-left:4px solid #234C32;border-radius:16px;padding:18px 20px;box-shadow:0 10px 30px rgba(23,32,26,0.09);max-width:450px;margin-left:auto;">'
            '<div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:6px;">'
            '<span class="nr-mono" style="font-size:11px;letter-spacing:0.06em;color:#234C32;font-weight:700;">PRATINJAU ANALISIS • JAWA TIMUR</span>'
            '<span class="nr-pill-soft nr-mono">97.06% F1</span></div>'
            '<div style="font-size:1.06rem;font-weight:800;color:#17201A;margin-bottom:10px;">Soto Ayam Lamongan Kuah Kuning</div>'
            '<div style="display:flex;flex-wrap:wrap;gap:6px;margin-bottom:12px;">'
            '<span class="nr-pill-neutral">Hidangan Berkuah</span>'
            '<span class="nr-pill-neutral">Rebus / Kuah</span>'
            '<span class="nr-pill-solid">▲ Telur &amp; Kedelai</span></div>'
            '<div style="background:#FAF8F5;border:1px solid #E4E0D8;border-radius:10px;padding:9px 12px;">'
            '<div class="nr-mono" style="font-size:11.5px;line-height:1.6;color:#17201A;">'
            '<span style="background:#17201A;color:#FAF8F5;padding:1px 6px;border-radius:4px;margin-right:4px;">[BAHAN]</span>'
            '... <mark style="background:#234C32;color:#FFFFFF;padding:1px 5px;border-radius:4px;font-weight:600;">telur rebus</mark>, '
            '<mark style="background:#234C32;color:#FFFFFF;padding:1px 5px;border-radius:4px;font-weight:600;">kecap manis</mark>, kunyit, serai ...</div>'
            "</div></div>"
        )

    render_html('<div style="height:36px;"></div>')
    render_html(
        '<div style="background:rgba(255,255,255,0.94);backdrop-filter:blur(8px);border:1px solid #E4E0D8;border-radius:16px;display:grid;grid-template-columns:repeat(4,1fr);overflow:hidden;box-shadow:0 4px 16px rgba(23,32,26,0.05);">'
        '<div style="padding:18px 22px;border-right:1px solid #E4E0D8;"><div class="nr-mono" style="font-size:1.35rem;font-weight:800;color:#234C32;">68.505</div><div style="font-size:13px;color:#49544D;margin-top:2px;">Resep Nusantara Terkurasi</div></div>'
        '<div style="padding:18px 22px;border-right:1px solid #E4E0D8;"><div class="nr-mono" style="font-size:1.35rem;font-weight:800;color:#234C32;">38 Provinsi</div><div style="font-size:13px;color:#49544D;margin-top:2px;">114 Masakan Khas Siap Uji</div></div>'
        '<div style="padding:18px 22px;border-right:1px solid #E4E0D8;"><div class="nr-mono" style="font-size:1.35rem;font-weight:800;color:#234C32;">4 Model AI</div><div style="font-size:13px;color:#49544D;margin-top:2px;">IndoBERT, XLM-R, BiLSTM, TF-IDF</div></div>'
        '<div style="padding:18px 22px;"><div class="nr-mono" style="font-size:1.35rem;font-weight:800;color:#234C32;">6 Alergen</div><div style="font-size:13px;color:#49544D;margin-top:2px;">Transparansi Kata Bahan Alergen</div></div>'
        "</div>"
    )


# ==================== GLOBAL SHELL ====================
def render_settings_sidebar() -> tuple[str, str, bool, list[str]]:
    selectable_keys = get_selectable_model_keys()
    hf_ready = has_hf_hub_fallback()
    available_keys = (
        selectable_keys
        if hf_ready
        else [k for k in selectable_keys if MODEL_REGISTRY[k]["file"].exists()]
    )

    with st.sidebar:
        render_html(
            '<div style="padding-bottom:12px;border-bottom:1px solid #E4E0D8;margin-bottom:14px;">'
            '<div style="font-size:0.98rem;font-weight:800;color:#17201A;letter-spacing:-0.01em;">Pengaturan Sistem</div>'
            '<div style="font-size:11.5px;color:#6E7871;margin-top:2px;">Konfigurasi model &amp; perangkat inferensi</div></div>'
        )

        render_html(
            '<div style="font-size:12px;font-weight:700;color:#49544D;margin-bottom:4px;">Model Aktif</div>'
        )
        model_options = available_keys if available_keys else selectable_keys
        cur_idx = (
            model_options.index(st.session_state["model_key"])
            if st.session_state["model_key"] in model_options
            else 0
        )
        selected_key = st.selectbox(
            "Model Aktif",
            options=model_options,
            index=cur_idx,
            format_func=lambda k: MODEL_REGISTRY[k]["label"],
            label_visibility="collapsed",
        )
        st.session_state["model_key"] = selected_key
        render_html(
            f'<div class="nr-mono" style="font-size:11.5px;color:#183523;background:#EEF4EF;'
            f'border:1px solid #C5D7CA;border-radius:8px;padding:5px 10px;margin-top:-6px;margin-bottom:14px;">'
            f"{MODEL_REGISTRY[selected_key]['meta']}</div>"
        )

        render_html(
            '<div style="font-size:12px;font-weight:700;color:#49544D;margin-bottom:4px;">Perangkat Inferensi</div>'
        )
        cuda_avail = torch.cuda.is_available()
        dev_opts = ["CUDA GPU", "CPU"] if cuda_avail else ["CPU"]
        cur_dev = (
            st.session_state["device_choice"]
            if st.session_state["device_choice"] in dev_opts
            else dev_opts[0]
        )
        dev_choice = st.radio(
            "Perangkat Inferensi",
            options=dev_opts,
            index=dev_opts.index(cur_dev),
            horizontal=True,
            label_visibility="collapsed",
        )
        st.session_state["device_choice"] = dev_choice
        device_str = "cuda" if dev_choice == "CUDA GPU" else "cpu"
        hw_caption = (
            f"{torch.cuda.get_device_properties(0).name.replace('NVIDIA GeForce ', '')} Ready"
            if device_str == "cuda"
            else "Multi-Core CPU Mode"
        )
        render_html(
            f'<div class="nr-mono" style="font-size:11.5px;color:#234C32;font-weight:600;margin-bottom:14px;">● {html.escape(hw_caption)}</div>'
        )

        render_html(
            '<hr style="border:none;border-top:1px solid #E4E0D8;margin:6px 0 12px 0;" />'
        )

        ablation = st.toggle(
            "Mode Ablation (Bahan Saja)",
            value=st.session_state["ablation_mode"],
            help="Prediksi murni dari daftar bahan tanpa judul atau langkah masak.",
        )
        st.session_state["ablation_mode"] = ablation
        render_html(
            '<div style="font-size:12px;color:#6E7871;line-height:1.45;margin-top:-6px;margin-bottom:14px;">'
            "Uji ketahanan model hanya dari daftar bahan tanpa judul.</div>"
        )

        with st.expander("Status Artefak Model", expanded=False):
            rows = []
            for k, info in MODEL_REGISTRY.items():
                exists = info["file"].exists()
                dot = "#234C32" if (exists or hf_ready) else "#9CA3AF"
                icon = "✓" if exists else ("↓" if hf_ready else "–")
                sz = format_size(info["file"])
                rows.append(
                    f'<div style="display:flex;justify-content:space-between;align-items:center;padding:4px 0;font-size:12px;">'
                    f'<span class="nr-mono" style="color:#17201A;display:inline-flex;align-items:center;gap:6px;">'
                    f'<span style="display:inline-flex;width:15px;height:15px;border-radius:50%;background:{dot};color:#fff;font-size:10px;align-items:center;justify-content:center;font-weight:700;">{icon}</span>'
                    f"{k.upper()}</span>"
                    f'<span class="nr-mono" style="color:#6E7871;">{sz}</span></div>'
                )
            render_html("".join(rows))

        render_html('<div style="height:14px;"></div>')
        if st.button(
            "← Kembali ke Welcome", key="back_to_landing", use_container_width=True
        ):
            st.session_state["entered_dashboard"] = False
            st.rerun()

    return selected_key, device_str, ablation, available_keys


def render_top_navbar() -> None:
    render_html('<div class="nr-topbar-line"></div>')

    c_brand, c_nav = st.columns([1.65, 3.35], vertical_alignment="center")
    with c_brand:
        render_html(
            f'<div style="display:flex;align-items:center;gap:11px;">'
            f"{get_brand_logo_html(size_px=40)}"
            f"{get_brand_wordmark_html(title_size='1.14rem', show_subtitle=True)}"
            f"</div>"
        )

    with c_nav:
        nav_cols = st.columns(len(NAV_PAGES), gap="small")
        for col, page_name in zip(nav_cols, NAV_PAGES):
            is_active = st.session_state["active_page"] == page_name
            with col:
                if st.button(
                    page_name,
                    key=f"nav_{page_name}",
                    type="primary" if is_active else "secondary",
                    use_container_width=True,
                ):
                    st.session_state["active_page"] = page_name
                    st.rerun()

    render_html(
        '<hr style="border:none;border-top:1px solid #E4E0D8;margin:10px 0 18px 0;" />'
    )


# ==================== PAGE 1: BERANDA ====================
def render_beranda_page() -> None:
    render_html(
        '<div class="nr-banner">'
        '<h1>Jelajahi Kuliner <span style="color:#234C32;">Nusantara</span> Dengan <span style="color:#234C32;">Aman</span></h1>'
        "<p>Klik salah satu dari <strong>38 provinsi pada peta Indonesia</strong> untuk melihat Top-K masakan khas daerah beserta profil alergennya, lalu uji langsung ke model Multi-Task AI.</p>"
        "</div>"
    )

    f1, f2, f3 = st.columns([1.25, 1.85, 0.9], vertical_alignment="bottom")
    with f1:
        island_sel = st.selectbox(
            "Wilayah Kepulauan:",
            options=ISLAND_GROUPS,
            index=ISLAND_GROUPS.index(st.session_state["island_filter"]),
        )
        st.session_state["island_filter"] = island_sel

    filtered_codes = [
        code
        for code, p in PROVINCES_38.items()
        if island_sel == "Semua Wilayah" or p["island"] == island_sel
    ]
    if st.session_state["selected_province"] not in filtered_codes:
        st.session_state["selected_province"] = filtered_codes[0]

    with f2:
        sel_code = st.selectbox(
            "Pilih Provinsi (38 Provinsi):",
            options=filtered_codes,
            index=filtered_codes.index(st.session_state["selected_province"]),
            format_func=lambda c: (
                f"{PROVINCES_38[c]['name']} — {PROVINCES_38[c]['capital']} ({PROVINCES_38[c]['island']})"
            ),
        )
        if sel_code != st.session_state["selected_province"]:
            st.session_state["selected_province"] = sel_code

    with f3:
        top_k = st.radio(
            "Tampilakan Top-K Menu:",
            options=[1, 2, 3],
            index=[1, 2, 3].index(st.session_state["top_k_dishes"]),
            horizontal=True,
        )
        st.session_state["top_k_dishes"] = top_k

    active_code = st.session_state["selected_province"]
    prov = PROVINCES_38[active_code]

    col_map, col_spot = st.columns([1.38, 1.0], gap="large")

    with col_map:
        render_html(
            '<div style="display:flex;justify-content:space-between;align-items:center;background:#F8F6F1;border:1px solid #E4E0D8;border-bottom:none;border-radius:14px 14px 0 0;padding:12px 16px;">'
            f'<span style="font-size:12.5px;font-weight:700;color:#234C32;">Peta Nusantara • {len(filtered_codes)} Provinsi</span>'
            '<span class="nr-mono" style="font-size:11.5px;color:#6E7871;">6°LU–11°LS • 95°BT–141°BT</span>'
            "</div>"
        )

        if HAS_PLOTLY:
            fig_map = build_plotly_indonesia_map(
                active_code=active_code, island_filter=island_sel, height=445
            )
            event = st.plotly_chart(
                fig_map,
                use_container_width=True,
                on_select="rerun",
                selection_mode="points",
                key="indonesia_38_map",
                config={"displayModeBar": False, "scrollZoom": True},
            )
            if event and isinstance(event, dict):
                pts = event.get("selection", {}).get("points", [])
                if pts:
                    cd = pts[0].get("customdata")
                    if (
                        isinstance(cd, list)
                        and cd
                        and cd[0] in PROVINCES_38
                        and cd[0] != active_code
                    ):
                        st.session_state["selected_province"] = cd[0]
                        st.rerun()
        else:
            render_html(build_svg_38_fallback_map(active_code, island_sel))
            st.caption(
                "Jalankan `pdm add plotly` untuk peta geografis interaktif beresolusi tinggi."
            )

        render_html(
            '<div style="background:rgba(255,255,255,0.92);border:1px solid #E4E0D8;border-radius:10px;padding:10px 14px;margin-top:6px;display:flex;justify-content:space-between;flex-wrap:wrap;gap:8px;font-size:12px;color:#49544D;">'
            '<span><strong style="color:#183523;">● Pin Gelap:</strong> Provinsi terpilih &nbsp;•&nbsp; <strong style="color:#6E8F79;">● Pin Sage:</strong> Provinsi lain (klik langsung)</span>'
            '<span class="nr-mono" style="color:#6E7871;">38 Provinsi × 3 Menu = 114 Resep</span>'
            "</div>"
        )

    with col_spot:
        render_html(
            f'<div class="nr-card" style="border-top:3px solid #234C32;margin-bottom:12px;padding:16px 18px;">'
            f'<div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:4px;">'
            f'<span class="nr-mono" style="font-size:11px;font-weight:700;color:#6E7871;text-transform:uppercase;">{html.escape(prov["island"])} • {html.escape(prov["capital"])}</span>'
            f'<span class="nr-pill-soft">Top-{top_k} Masakan Khas</span></div>'
            f'<div style="font-size:1.32rem;font-weight:800;color:#17201A;margin-bottom:4px;">{html.escape(prov["name"])}</div>'
            f'<div style="font-size:13px;color:#49544D;line-height:1.5;">{html.escape(prov["tagline"])}</div>'
            f"</div>"
        )

        for idx, dish in enumerate(prov["dishes"][:top_k], start=1):
            alg_html = (
                "".join(
                    f'<span class="nr-pill-solid">▲ {a}</span>'
                    for a in dish["allergens"]
                )
                if dish["allergens"]
                else '<span class="nr-pill-soft">✓ Bebas 6 Alergen</span>'
            )
            border_c = "#234C32" if idx == 1 else "#B8C8BC"
            render_html(
                f'<div class="nr-card" style="padding:14px 16px;margin-bottom:8px;border-left:4px solid {border_c};">'
                f'<div style="font-size:14.5px;font-weight:700;color:#17201A;margin-bottom:4px;">0{idx}. {html.escape(dish["title"])}</div>'
                f'<div style="font-size:12.5px;color:#49544D;line-height:1.45;margin-bottom:9px;">{html.escape(dish["desc"])}</div>'
                f'<div style="display:flex;flex-wrap:wrap;gap:5px;">'
                f'<span class="nr-pill-neutral">{html.escape(dish["kategori"].split(" (")[0])}</span>'
                f'<span class="nr-pill-neutral">{html.escape(dish["metode"])}</span>'
                f"{alg_html}</div></div>"
            )
            if st.button(
                f"Uji Resep 0{idx}: {dish['title']}  →",
                key=f"try_dish_{active_code}_{idx}",
                type="primary" if idx == 1 else "secondary",
                use_container_width=True,
            ):
                st.session_state["live_title"] = dish["title"]
                st.session_state["live_ingredients"] = dish["ingredients"]
                st.session_state["live_steps"] = dish["steps"]
                st.session_state["auto_run_live"] = True
                st.session_state["active_page"] = "Prediksi Live"
                st.rerun()

    render_html('<div style="height:26px;"></div>')
    render_html(
        '<div style="margin-bottom:12px;">'
        '<h2 style="font-size:1.28rem;font-weight:800;color:#17201A;margin:0 0 4px 0;">Mengapa Deteksi Alergen Penting pada Masakan Nusantara?</h2>'
        '<p style="font-size:13.5px;color:#49544D;margin:0;">Banyak bumbu tradisional Indonesia mengandung alergen tersembunyi dalam bentuk pasta, fermentasi, atau pelengkap sajian.</p>'
        "</div>"
        '<div style="display:grid;grid-template-columns:repeat(6,1fr);gap:12px;">'
        '<div class="nr-card" style="padding:14px 16px;border-top:2px solid #234C32;"><div class="nr-mono" style="font-size:11px;color:#6E7871;margin-bottom:2px;">01</div><div style="font-weight:700;color:#17201A;margin-bottom:5px;font-size:14px;">Telur</div><div style="font-size:12.5px;color:#49544D;line-height:1.45;">Telur ayam, telur bebek asin, puyuh, dan adonan pelapis.</div></div>'
        '<div class="nr-card" style="padding:14px 16px;border-top:2px solid #234C32;"><div class="nr-mono" style="font-size:11px;color:#6E7871;margin-bottom:2px;">02</div><div style="font-weight:700;color:#17201A;margin-bottom:5px;font-size:14px;">Kacang</div><div style="font-size:12.5px;color:#49544D;line-height:1.45;">Kacang tanah, bumbu pecel, gado-gado, dan kemiri.</div></div>'
        '<div class="nr-card" style="padding:14px 16px;border-top:2px solid #234C32;"><div class="nr-mono" style="font-size:11px;color:#6E7871;margin-bottom:2px;">03</div><div style="font-weight:700;color:#17201A;margin-bottom:5px;font-size:14px;">Seafood</div><div style="font-size:12.5px;color:#49544D;line-height:1.45;">Terasi, ebi, udang, ikan, petis, dan kerupuk ikan.</div></div>'
        '<div class="nr-card" style="padding:14px 16px;border-top:2px solid #234C32;"><div class="nr-mono" style="font-size:11px;color:#6E7871;margin-bottom:2px;">04</div><div style="font-weight:700;color:#17201A;margin-bottom:5px;font-size:14px;">Dairy</div><div style="font-size:12.5px;color:#49544D;line-height:1.45;">Susu kental manis, mentega, keju parut, dan krimer.</div></div>'
        '<div class="nr-card" style="padding:14px 16px;border-top:2px solid #234C32;"><div class="nr-mono" style="font-size:11px;color:#6E7871;margin-bottom:2px;">05</div><div style="font-weight:700;color:#17201A;margin-bottom:5px;font-size:14px;">Gluten</div><div style="font-size:12.5px;color:#49544D;line-height:1.45;">Tepung terigu, mie telur, kulit pangsit, dan roti.</div></div>'
        '<div class="nr-card" style="padding:14px 16px;border-top:2px solid #234C32;"><div class="nr-mono" style="font-size:11px;color:#6E7871;margin-bottom:2px;">06</div><div style="font-weight:700;color:#17201A;margin-bottom:5px;font-size:14px;">Kedelai</div><div style="font-size:12.5px;color:#49544D;line-height:1.45;">Kecap manis, tahu, tempe, tauco, dan susu kedelai.</div></div>'
        "</div>"
    )

    render_html('<div style="height:22px;"></div>')
    render_html(
        '<div style="margin-bottom:12px;">'
        '<h2 style="font-size:1.28rem;font-weight:800;color:#17201A;margin:0 0 4px 0;">Bagaimana Multi-Task AI Bekerja</h2>'
        '<p style="font-size:13.5px;color:#49544D;margin:0;">Arsitektur Deep Learning terpadu yang dirancang khusus untuk struktur teks resep berbahasa Indonesia.</p>'
        "</div>"
        '<div style="display:grid;grid-template-columns:repeat(3,1fr);gap:16px;">'
        '<div class="nr-card"><div class="nr-mono" style="display:inline-block;padding:3px 9px;border-radius:6px;background:#EEF4EF;color:#234C32;font-size:11.5px;font-weight:700;margin-bottom:10px;">01 • DATASET</div><div style="font-size:1rem;font-weight:700;color:#17201A;margin-bottom:4px;">68.505 Resep Nusantara</div><div style="font-size:13px;color:#49544D;line-height:1.5;">Dataset terkurasi dan terstratifikasi (80/10/10) dari beragam daerah kuliner Indonesia.</div></div>'
        '<div class="nr-card"><div class="nr-mono" style="display:inline-block;padding:3px 9px;border-radius:6px;background:#EEF4EF;color:#234C32;font-size:11.5px;font-weight:700;margin-bottom:10px;">02 • MULTI-TASK</div><div style="font-size:1rem;font-weight:700;color:#17201A;margin-bottom:4px;">3 Prediksi Sekaligus</div><div style="font-size:13px;color:#49544D;line-height:1.5;">Kategori hidangan, metode memasak, dan 6 alergen pangan diprediksi serentak dalam satu proses.</div></div>'
        '<div class="nr-card"><div class="nr-mono" style="display:inline-block;padding:3px 9px;border-radius:6px;background:#EEF4EF;color:#234C32;font-size:11.5px;font-weight:700;margin-bottom:10px;">03 • EXPLAINABLE AI</div><div style="font-size:1rem;font-weight:700;color:#17201A;margin-bottom:4px;">Transparansi Level Kata</div><div style="font-size:13px;color:#49544D;line-height:1.5;">Task-Specific Additive Attention menyorot kata pemicu alergi agar keputusan AI mudah diverifikasi.</div></div>'
        "</div>"
    )


# ==================== PAGE 2: PREDIKSI LIVE ====================
def render_prediksi_live_page(
    selected_key: str, device_str: str, ablation_mode: bool, available_keys: list[str]
) -> None:
    render_html(
        '<div class="nr-banner">'
        '<h1>Prediksi Live <span style="color:#234C32;">Multi-Task</span>, Peta Daerah Asal &amp; Explainable AI</h1>'
        "<p>Masukkan resep Nusantara untuk memprediksi kategori hidangan, metode memasak, 6 alergen pangan, asal daerah di peta Indonesia, dan kata pemicu keputusan AI.</p>"
        "</div>"
    )

    p_col1, p_col2, p_col3 = st.columns([2.4, 0.7, 0.7])
    with p_col1:
        preset_names = ["-- Pilih Contoh dari 38 Provinsi Nusantara --"] + list(
            LIVE_PRESETS.keys()
        )
        chosen_preset = st.selectbox(
            "Contoh Resep", options=preset_names, index=0, label_visibility="collapsed"
        )
    with p_col2:
        if (
            st.button("Muat Contoh", key="load_preset_btn", use_container_width=True)
            and chosen_preset in LIVE_PRESETS
        ):
            st.session_state["live_title"] = LIVE_PRESETS[chosen_preset]["title"]
            st.session_state["live_ingredients"] = LIVE_PRESETS[chosen_preset][
                "ingredients"
            ]
            st.session_state["live_steps"] = LIVE_PRESETS[chosen_preset]["steps"]
            st.rerun()
    with p_col3:
        if st.button("Reset", key="reset_live_btn", use_container_width=True):
            st.session_state["live_title"] = ""
            st.session_state["live_ingredients"] = ""
            st.session_state["live_steps"] = ""
            st.session_state.pop("last_live_pred", None)
            st.rerun()

    with st.container(border=True):
        title_val = st.text_input(
            "Judul Resep",
            value=st.session_state["live_title"],
            placeholder="Contoh: Soto Ayam Lamongan Kuah Kuning, Pempek Palembang, Rendang Padang...",
        )
        c_ing, c_stp = st.columns(2, gap="medium")
        with c_ing:
            ing_val = st.text_area(
                "Daftar Bahan",
                value=st.session_state["live_ingredients"],
                height=135,
                placeholder="Masukkan bahan-bahan dipisahkan koma atau baris baru...",
            )
        with c_stp:
            stp_val = st.text_area(
                "Langkah Memasak",
                value=st.session_state["live_steps"],
                height=135,
                placeholder="Masukkan tahapan memasak...",
            )

        st.session_state["live_title"] = title_val
        st.session_state["live_ingredients"] = ing_val
        st.session_state["live_steps"] = stp_val

        _, cta_col = st.columns([2.2, 1.1])
        with cta_col:
            analyze_clicked = st.button(
                "Analisis Resep & Deteksi Alergen",
                key="analyze_live_btn",
                type="primary",
                use_container_width=True,
            )

    should_run = analyze_clicked or st.session_state.pop("auto_run_live", False)

    if should_run:
        if not available_keys:
            st.error(
                f"Belum ada file model di `{MODEL_DIR}` dan `HF_TOKEN` belum diatur di Secrets."
            )
        elif not (title_val.strip() or ing_val.strip() or stp_val.strip()):
            st.warning("Mohon isi minimal daftar bahan atau judul resep.")
        else:
            try:
                with st.spinner(
                    f"Memuat {MODEL_REGISTRY[selected_key]['short']} & menjalankan inferensi + XAI..."
                ):
                    predictor = load_predictor(selected_key, device_str)
                    t0 = time.perf_counter()
                    out = predictor.predict(
                        title=title_val,
                        ingredients=ing_val,
                        steps=stp_val,
                        bahan_only=ablation_mode,
                    )
                    infer_ms = (time.perf_counter() - t0) * 1000.0
                    origin_info = detect_culinary_origin(
                        title="" if ablation_mode else title_val,
                        ingredients=ing_val,
                        steps="" if ablation_mode else stp_val,
                    )
                st.session_state["last_live_pred"] = {
                    "out": out,
                    "origin": origin_info,
                    "model_label": MODEL_REGISTRY[selected_key]["full_label"],
                    "device": device_str.upper(),
                    "infer_ms": infer_ms,
                    "ablation_mode": ablation_mode,
                }
            except MODEL_EXCEPTIONS as exc:
                st.error(f"Gagal memuat atau menjalankan model: {exc}")

    if "last_live_pred" in st.session_state:
        lp = st.session_state["last_live_pred"]
        out = lp["out"]
        origin = lp.get("origin") or detect_culinary_origin(
            st.session_state["live_title"],
            st.session_state["live_ingredients"],
            st.session_state["live_steps"],
        )
        mode_str = (
            "input_bahan_only (Ablation)" if lp["ablation_mode"] else "input_full"
        )

        render_html(
            f'<div style="background:#EEF4EF;color:#183523;border:1px solid #C5D7CA;border-radius:10px;padding:9px 16px;display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;margin:12px 0 16px 0;">'
            f'<span class="nr-mono" style="font-size:12px;font-weight:600;">✓ {html.escape(lp["model_label"])} • {lp["device"]} • {lp["infer_ms"]:.1f} ms • {mode_str}</span>'
            f'<span class="nr-mono" style="font-size:11.5px;color:#234C32;font-weight:700;">3 HEAD + ASAL DAERAH</span></div>'
        )

        r1, r2, r3 = st.columns(3, gap="medium")

        with r1:
            sorted_kat = sorted(
                out["kategori"]["probs"].items(), key=lambda x: x[1], reverse=True
            )
            kat_bars = []
            for idx, (kname, prob) in enumerate(sorted_kat):
                pct = prob * 100.0
                bar_c = "#234C32" if idx == 0 else "#B8C8BC"
                tc = "#17201A" if idx == 0 else "#6E7871"
                kat_bars.append(
                    f'<div style="margin-bottom:9px;">'
                    f'<div style="display:flex;justify-content:space-between;font-size:12.5px;margin-bottom:3px;">'
                    f'<span style="color:{tc};font-weight:{"600" if idx == 0 else "400"};">{html.escape(kname)}</span>'
                    f'<span class="nr-mono" style="color:{tc};">{pct:.2f}%</span></div>'
                    f'<div style="width:100%;height:7px;background:#EFECE5;border-radius:999px;overflow:hidden;">'
                    f'<div style="width:{pct:.1f}%;height:100%;background:{bar_c};border-radius:999px;"></div></div></div>'
                )
            render_html(
                f'<div class="nr-card" style="border-top:3px solid #234C32;height:100%;">'
                f'<div class="nr-mono" style="font-size:11px;font-weight:700;color:#6E7871;letter-spacing:0.05em;margin-bottom:6px;">HEAD 1 • KATEGORI HIDANGAN</div>'
                f'<div style="display:flex;justify-content:space-between;align-items:baseline;gap:8px;margin-bottom:14px;">'
                f'<div style="font-size:1.08rem;font-weight:800;color:#17201A;line-height:1.3;">{html.escape(out["kategori"]["label"])}</div>'
                f'<span class="nr-mono" style="font-size:13.5px;font-weight:700;color:#234C32;">{out["kategori"]["confidence"] * 100:.2f}%</span></div>'
                f'<div style="border-top:1px solid #E4E0D8;padding-top:12px;">{"".join(kat_bars)}</div></div>'
            )

        with r2:
            sorted_met = sorted(
                out["metode"]["probs"].items(), key=lambda x: x[1], reverse=True
            )
            met_bars = []
            for idx, (mname, prob) in enumerate(sorted_met):
                pct = prob * 100.0
                bar_c = "#234C32" if idx == 0 else "#B8C8BC"
                tc = "#17201A" if idx == 0 else "#6E7871"
                met_bars.append(
                    f'<div style="margin-bottom:9px;">'
                    f'<div style="display:flex;justify-content:space-between;font-size:12.5px;margin-bottom:3px;">'
                    f'<span style="color:{tc};font-weight:{"600" if idx == 0 else "400"};">{html.escape(mname)}</span>'
                    f'<span class="nr-mono" style="color:{tc};">{pct:.2f}%</span></div>'
                    f'<div style="width:100%;height:7px;background:#EFECE5;border-radius:999px;overflow:hidden;">'
                    f'<div style="width:{pct:.1f}%;height:100%;background:{bar_c};border-radius:999px;"></div></div></div>'
                )
            render_html(
                f'<div class="nr-card" style="border-top:3px solid #234C32;height:100%;">'
                f'<div class="nr-mono" style="font-size:11px;font-weight:700;color:#6E7871;letter-spacing:0.05em;margin-bottom:6px;">HEAD 2 • METODE MEMASAK</div>'
                f'<div style="display:flex;justify-content:space-between;align-items:baseline;gap:8px;margin-bottom:14px;">'
                f'<div style="font-size:1.08rem;font-weight:800;color:#17201A;line-height:1.3;">{html.escape(out["metode"]["label"])}</div>'
                f'<span class="nr-mono" style="font-size:13.5px;font-weight:700;color:#234C32;">{out["metode"]["confidence"] * 100:.2f}%</span></div>'
                f'<div style="border-top:1px solid #E4E0D8;padding-top:12px;">{"".join(met_bars)}</div></div>'
            )

        with r3:
            detected = [a for a in out["alergen"] if a["terdeteksi"]]
            chips = (
                "".join(
                    f'<span class="nr-pill-solid">▲ {a["alergen"].upper()} {a["probabilitas"] * 100:.0f}%</span>'
                    for a in detected
                )
                if detected
                else '<span class="nr-pill-soft">✓ Bebas 6 Alergen Utama</span>'
            )
            alg_sorted = sorted(
                out["alergen"], key=lambda x: x["probabilitas"], reverse=True
            )
            alg_rows = []
            for a in alg_sorted:
                pct = a["probabilitas"] * 100.0
                th_pct = a["threshold"] * 100.0
                bar_col = "#183523" if a["terdeteksi"] else "#CFD7D1"
                txt_col = "#183523" if a["terdeteksi"] else "#6E7871"
                alg_rows.append(
                    f'<div style="display:grid;grid-template-columns:68px 1fr 44px;align-items:center;gap:8px;margin-bottom:7px;">'
                    f'<span style="font-size:12px;font-weight:{"700" if a["terdeteksi"] else "500"};color:{"#17201A" if a["terdeteksi"] else "#6E7871"};">{a["alergen"].capitalize()}</span>'
                    f'<div style="position:relative;height:9px;background:#EFECE5;border-radius:999px;overflow:hidden;">'
                    f'<div style="width:{pct:.1f}%;height:100%;background:{bar_col};border-radius:999px;"></div>'
                    f'<div title="Threshold {th_pct:.0f}%" style="position:absolute;top:0;bottom:0;left:{th_pct:.1f}%;width:2px;background:#17201A;opacity:0.65;"></div></div>'
                    f'<span class="nr-mono" style="font-size:11.5px;text-align:right;color:{txt_col};font-weight:{"700" if a["terdeteksi"] else "500"};">{pct:.0f}%</span></div>'
                )
            render_html(
                f'<div class="nr-card" style="border-top:3px solid #183523;height:100%;">'
                f'<div class="nr-mono" style="font-size:11px;font-weight:700;color:#234C32;letter-spacing:0.05em;margin-bottom:8px;">HEAD 3 • PERINGATAN ALERGEN</div>'
                f'<div style="display:flex;flex-wrap:wrap;gap:6px;margin-bottom:12px;">{chips}</div>'
                f'<div style="border-top:1px solid #E4E0D8;padding-top:10px;">'
                f'<div style="display:flex;justify-content:space-between;font-size:11px;color:#6E7871;margin-bottom:8px;">'
                f'<span style="font-weight:600;">Probabilitas 6 Alergen</span><span class="nr-mono">Garis = Threshold</span></div>'
                f"{''.join(alg_rows)}</div></div>"
            )

        render_html('<div style="height:16px;"></div>')
        with st.container(border=True):
            if origin["found"]:
                p_orig = origin["province"]
                om_l, om_r = st.columns([1.45, 1.0], gap="large")
                with om_l:
                    render_html(
                        f'<div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;flex-wrap:wrap;gap:6px;">'
                        f'<span style="font-size:1.05rem;font-weight:800;color:#17201A;">Peta Daerah Asal Kuliner Nusantara</span>'
                        f'<span class="nr-pill-solid">{html.escape(p_orig["name"])} • {html.escape(p_orig["island"])}</span></div>'
                    )
                    if HAS_PLOTLY:
                        fig_orig = build_plotly_indonesia_map(
                            active_code=p_orig["code"],
                            island_filter="Semua Wilayah",
                            height=275,
                            compact_origin_mode=True,
                        )
                        st.plotly_chart(
                            fig_orig,
                            use_container_width=True,
                            key="origin_detection_map",
                            config={"displayModeBar": False},
                        )
                    else:
                        render_html(
                            build_svg_38_fallback_map(p_orig["code"], "Semua Wilayah")
                        )

                with om_r:
                    terms_html = "".join(
                        f'<span class="nr-mono" style="display:inline-block;padding:2px 8px;border-radius:6px;background:#EEF4EF;border:1px solid #C5D7CA;font-size:11.5px;color:#183523;margin:2px 4px 2px 0;">{html.escape(t)}</span>'
                        for t in origin["matched_terms"]
                    )
                    other_dishes = ", ".join(d["title"] for d in p_orig["dishes"][:3])
                    render_html(
                        f'<div style="background:#FAF8F5;border:1px solid #E4E0D8;border-radius:12px;padding:16px 18px;margin-top:4px;">'
                        f'<div class="nr-mono" style="font-size:11px;color:#234C32;font-weight:700;text-transform:uppercase;margin-bottom:4px;">{html.escape(origin["confidence_label"])}</div>'
                        f'<div style="font-size:1.22rem;font-weight:800;color:#17201A;margin-bottom:4px;">{html.escape(p_orig["name"])}</div>'
                        f'<div style="font-size:12.5px;color:#6E7871;margin-bottom:10px;">Ibu Kota: <strong>{html.escape(p_orig["capital"])}</strong> • Kepulauan {html.escape(p_orig["island"])}</div>'
                        f'<div style="font-size:13px;color:#49544D;line-height:1.5;margin-bottom:10px;">{html.escape(p_orig["tagline"])}</div>'
                        f'<div style="font-size:11.5px;font-weight:600;color:#6E7871;margin-bottom:4px;">Sinyal Kuliner Terdeteksi:</div>'
                        f'<div style="margin-bottom:10px;">{terms_html}</div>'
                        f'<div style="font-size:12px;color:#49544D;border-top:1px solid #E4E0D8;padding-top:8px;"><strong>Top-3 Khas {html.escape(p_orig["name"])}:</strong> {html.escape(other_dishes)}</div>'
                        f"</div>"
                    )
                    render_html('<div style="height:8px;"></div>')
                    if st.button(
                        f"Jelajahi Top-3 Kuliner {p_orig['name']} di Beranda  →",
                        key="jump_origin_beranda",
                        use_container_width=True,
                    ):
                        st.session_state["selected_province"] = p_orig["code"]
                        st.session_state["island_filter"] = "Semua Wilayah"
                        st.session_state["active_page"] = "Beranda"
                        st.rerun()
            else:
                render_html(
                    '<div style="display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:10px;padding:4px 6px;">'
                    '<div><div style="font-size:1rem;font-weight:700;color:#17201A;">Deteksi Daerah Asal: Hidangan Umum / Fusion / Non-Spesifik Daerah</div>'
                    '<div style="font-size:13px;color:#49544D;margin-top:2px;">Resep tidak terikat pada satu provinsi khusus di Nusantara (atau berada pada Mode Ablation tanpa judul). Prediksi kategori, metode, dan alergen tetap berjalan penuh.</div></div>'
                    '<span class="nr-pill-neutral">Resep Umum</span></div>'
                )

        render_html('<div style="height:16px;"></div>')
        with st.container(border=True):
            xh1, xh2 = st.columns([2.2, 1.3], vertical_alignment="center")
            with xh1:
                render_html(
                    '<div style="font-size:1.10rem;font-weight:800;color:#17201A;">Bukti Explainable AI — Kata Pemicu Keputusan Model</div>'
                )
            with xh2:
                xt1, xt2, xt3 = st.columns(3, gap="small")
                for col, hk, lbl in [
                    (xt1, "kategori", "Kategori"),
                    (xt2, "metode", "Metode"),
                    (xt3, "alergen", "Alergen"),
                ]:
                    with col:
                        if st.button(
                            lbl,
                            key=f"xai_sw_{hk}",
                            type="primary"
                            if st.session_state["xai_head"] == hk
                            else "secondary",
                            use_container_width=True,
                        ):
                            st.session_state["xai_head"] = hk
                            st.rerun()

            active_hk = st.session_state["xai_head"]
            hk_title = {
                "kategori": "Kategori Hidangan",
                "metode": "Metode Memasak",
                "alergen": "Profil Alergen",
            }[active_hk]

            c_text, c_bars = st.columns([1.65, 1.0], gap="large")
            with c_text:
                render_html(
                    f'<div style="display:flex;justify-content:space-between;margin:8px 0 6px 0;font-size:12.5px;">'
                    f'<span style="font-weight:600;color:#17201A;">Atribusi Token Resep (Task-Specific Attention)</span>'
                    f'<span class="nr-mono" style="color:#6E7871;">Head: {hk_title}</span></div>'
                )
                render_html(
                    render_xai_highlight_html(out["xai_word_weights"][active_hk])
                )

            with c_bars:
                top_items = out["xai_top_tokens"][active_hk]
                max_w = max((wt for _, wt in top_items), default=1.0) or 1.0
                bar_rows = []
                for wd, wt in top_items:
                    w_pct = min(100.0, (wt / max_w) * 100.0)
                    bar_rows.append(
                        f'<div style="display:grid;grid-template-columns:86px 1fr 56px;align-items:center;gap:8px;margin-bottom:8px;">'
                        f'<span class="nr-mono" style="font-size:12px;color:#17201A;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">{html.escape(wd)}</span>'
                        f'<div style="height:9px;background:#EFECE5;border-radius:999px;overflow:hidden;">'
                        f'<div style="width:{w_pct:.1f}%;height:100%;background:#234C32;border-radius:999px;"></div></div>'
                        f'<span class="nr-mono" style="font-size:11.5px;text-align:right;color:#49544D;">{wt:.3f}</span></div>'
                    )
                render_html(
                    f'<div style="background:#FAF8F5;border:1px solid #E4E0D8;border-radius:12px;padding:14px 16px;margin-top:8px;">'
                    f'<div style="display:flex;justify-content:space-between;margin-bottom:10px;">'
                    f'<span style="font-size:13.5px;font-weight:700;color:#17201A;">Top-8 Kata Paling Berpengaruh</span>'
                    f'<span class="nr-mono" style="font-size:11.5px;color:#6E7871;">Bobot</span></div>'
                    f"{''.join(bar_rows) if bar_rows else '<div style=font-size:12.5px;color:#6E7871;>Tidak ada token signifikan.</div>'}</div>"
                )

        with st.expander("Lihat Teks Terstruktur yang Masuk ke Model"):
            st.code(out["structured_input"], language="text")

    render_model_availability_notice(selected_key, context="live")


# ==================== PAGE 3: BATCH QUERY (CSV) ====================
def render_batch_query_page(
    selected_key: str, device_str: str, ablation_mode: bool, available_keys: list[str]
) -> None:
    render_html(
        '<div class="nr-banner">'
        '<h1>Batch Query — <span style="color:#234C32;">Analisis Keamanan Alergen Massal</span> (CSV)</h1>'
        "<p>Unggah daftar menu restoran, katalog katering, atau dataset riset kuliner untuk memindai kategori, metode masak, daerah asal, dan 6 alergen pangan secara serentak.</p>"
        "</div>"
    )

    c_up, c_quick = st.columns([1.45, 1.0], gap="large")
    with c_up, st.container(border=True):
        render_html(
            '<div style="font-weight:700;color:#17201A;font-size:15px;margin-bottom:4px;">Unggah Berkas CSV Resep</div>'
            '<div style="font-size:12.5px;color:#49544D;margin-bottom:10px;">Kolom wajib: <code>title_clean</code> (atau <code>title</code>), <code>ing_clean</code> (atau <code>ingredients</code>), opsional <code>steps_clean</code></div>'
        )
        uploaded_csv = st.file_uploader(
            "Unggah CSV", type=["csv"], label_visibility="collapsed"
        )

    with c_quick, st.container(border=True):
        render_html(
            '<div style="font-weight:700;color:#17201A;font-size:15px;margin-bottom:8px;">Uji Cepat Dataset Sampel</div>'
        )
        gold_path = DATA_DIR / "gold_test_300.csv"
        use_gold = st.checkbox(
            "Gunakan sampel `gold_test_300.csv`",
            value=gold_path.exists() and uploaded_csv is None,
            disabled=not gold_path.exists(),
        )
        row_limit = st.slider(
            "Batas Baris Diproses:", min_value=5, max_value=100, value=15, step=5
        )
        run_batch = st.button(
            "Jalankan Batch Query",
            key="run_batch_btn",
            type="primary",
            use_container_width=True,
        )

    batch_df = None
    source_name = ""
    if uploaded_csv is not None:
        batch_df = pd.read_csv(uploaded_csv)
        source_name = uploaded_csv.name
    elif use_gold and gold_path.exists():
        batch_df = pd.read_csv(gold_path)
        source_name = "gold_test_300.csv"

    if run_batch:
        if not available_keys:
            st.error(
                "File model belum ditemukan di `artifacts/models/` dan `HF_TOKEN` belum diatur di Secrets."
            )
        elif batch_df is None:
            st.warning(
                "Unggah berkas CSV atau centang opsi sampel `gold_test_300.csv` terlebih dahulu."
            )
        else:
            t_col = next(
                (
                    c
                    for c in ("title_clean", "title", "Title", "judul")
                    if c in batch_df.columns
                ),
                None,
            )
            i_col = next(
                (
                    c
                    for c in ("ing_clean", "ingredients", "Ingredients", "bahan")
                    if c in batch_df.columns
                ),
                None,
            )
            s_col = next(
                (
                    c
                    for c in ("steps_clean", "steps", "Steps", "langkah")
                    if c in batch_df.columns
                ),
                None,
            )

            if not (t_col and i_col):
                st.error(
                    "Kolom judul (`title_clean`/`title`) dan bahan (`ing_clean`/`ingredients`) wajib ada."
                )
            else:
                try:
                    predictor = load_predictor(selected_key, device_str)
                    sub = batch_df.iloc[: min(row_limit, len(batch_df))].copy()
                    t0 = time.perf_counter()
                    prog = st.progress(0.0, text=f"Memproses 0/{len(sub)} resep...")
                    records = []
                    alg_counts: dict[str, int] = {}

                    for idx, (_, row) in enumerate(sub.iterrows(), start=1):
                        t_str = str(row[t_col])
                        i_str = str(row[i_col])
                        s_str = str(row[s_col]) if s_col else ""
                        res = predictor.predict(
                            title=t_str,
                            ingredients=i_str,
                            steps=s_str,
                            bahan_only=ablation_mode,
                        )
                        orig = detect_culinary_origin(t_str, i_str, s_str)
                        algs = [
                            a["alergen"].upper()
                            for a in res["alergen"]
                            if a["terdeteksi"]
                        ]
                        for a in algs:
                            alg_counts[a] = alg_counts.get(a, 0) + 1
                        records.append(
                            {
                                "Judul": t_str,
                                "Asal_Daerah": orig["province"]["name"]
                                if orig["found"]
                                else "Umum",
                                "Kategori": res["kategori"]["label"],
                                "Metode": res["metode"]["label"],
                                "Confidence": float(
                                    np.mean(
                                        [
                                            res["kategori"]["confidence"],
                                            res["metode"]["confidence"],
                                        ]
                                    )
                                ),
                                "Alergen_List": algs,
                                "Alergen": ", ".join(algs) if algs else "Aman",
                            }
                        )
                        prog.progress(
                            idx / len(sub), text=f"Memproses {idx}/{len(sub)} resep..."
                        )

                    elapsed = time.perf_counter() - t0
                    prog.empty()
                    st.session_state["last_batch"] = {
                        "records": records,
                        "alg_counts": alg_counts,
                        "elapsed": elapsed,
                        "source": source_name,
                        "model_short": MODEL_REGISTRY[selected_key]["short"],
                        "model_key": selected_key,
                    }
                except MODEL_EXCEPTIONS as exc:
                    st.error(f"Gagal memproses batch: {exc}")

    if "last_batch" in st.session_state:
        lb = st.session_state["last_batch"]
        recs = lb["records"]
        n_proc = len(recs)
        if lb["alg_counts"]:
            top_a, top_c = max(lb["alg_counts"].items(), key=lambda kv: kv[1])
            top_alg_str = (
                f"Alergen Terbanyak: {top_a.capitalize()} ({top_c / n_proc * 100:.0f}%)"
            )
        else:
            top_alg_str = "Alergen Terbanyak: Tidak ada"

        k_left, k_right = st.columns([3.0, 0.9], vertical_alignment="center")
        with k_left:
            render_html(
                f'<div style="display:flex;flex-wrap:wrap;gap:8px;margin:8px 0;">'
                f'<span class="nr-pill-soft">✓ {n_proc} Resep Diproses</span>'
                f'<span class="nr-pill-solid">▲ {html.escape(top_alg_str)}</span>'
                f'<span class="nr-pill-neutral">Model: {html.escape(lb["model_short"])}</span>'
                f'<span class="nr-mono" style="font-size:12px;color:#6E7871;align-self:center;margin-left:4px;">{lb["elapsed"]:.2f} dtk</span></div>'
            )
        with k_right:
            export_df = pd.DataFrame(
                [{k: v for k, v in r.items() if k != "Alergen_List"} for r in recs]
            )
            st.download_button(
                "Unduh Hasil CSV",
                data=export_df.to_csv(index=False).encode("utf-8"),
                file_name=f"nusarasa_batch_{lb['model_key']}.csv",
                mime="text/csv",
                use_container_width=True,
            )

        tbody_rows = []
        for r in recs:
            alg_html = (
                " ".join(
                    f'<span class="nr-pill-solid">▲ {a}</span>'
                    for a in r["Alergen_List"]
                )
                if r["Alergen_List"]
                else '<span class="nr-pill-soft">✓ Aman</span>'
            )
            asal_badge = (
                f'<span style="font-size:12px;font-weight:700;color:#234C32;">{html.escape(r["Asal_Daerah"])}</span>'
                if r["Asal_Daerah"] != "Umum"
                else '<span style="font-size:12px;color:#6E7871;">Umum</span>'
            )
            tbody_rows.append(
                f'<tr><td style="font-weight:600;color:#17201A;">{html.escape(r["Judul"])}</td>'
                f"<td>{asal_badge}</td>"
                f'<td><span class="nr-pill-neutral">{html.escape(r["Kategori"].split(" (")[0])}</span></td>'
                f'<td><span class="nr-pill-neutral">{html.escape(r["Metode"])}</span></td>'
                f'<td class="nr-mono" style="text-align:right;font-weight:600;color:#234C32;">{r["Confidence"] * 100:.2f}%</td>'
                f'<td><div style="display:flex;flex-wrap:wrap;gap:4px;">{alg_html}</div></td></tr>'
            )

        render_html(
            f'<div class="nr-card" style="padding:0;overflow:hidden;margin-top:6px;">'
            f'<div style="overflow-x:auto;"><table class="nr-table"><thead><tr>'
            f"<th>Judul Resep</th><th>Daerah Asal</th><th>Kategori</th><th>Metode</th>"
            f'<th style="text-align:right;">Confidence</th><th>Peringatan Alergen</th>'
            f"</tr></thead><tbody>{''.join(tbody_rows)}</tbody></table></div>"
            f'<div style="padding:10px 16px;background:#FAF8F5;border-top:1px solid #E4E0D8;display:flex;justify-content:space-between;flex-wrap:wrap;gap:8px;font-size:12px;color:#6E7871;">'
            f"<span>Menampilkan {n_proc} resep • Sumber: <strong>{html.escape(lb['source'])}</strong></span>"
            f"<span>▲ Alergen Terdeteksi • ✓ Aman Bebas 6 Alergen</span></div></div>"
        )

    render_model_availability_notice(selected_key, context="batch")


# ==================== PAGE 4: BENCHMARK ====================
def render_benchmark_page() -> None:
    comp_df, metric_jsons, histories = load_benchmark_artifacts()

    render_html(
        '<div class="nr-banner">'
        '<h1>Benchmark <span style="color:#234C32;">4 Model &amp; Ablation Study</span> (Test Set: 6.851 Resep)</h1>'
        "<p>Evaluasi komparatif resmi arsitektur Multi-Task Deep Learning vs Baseline Klasik serta uji ketahanan tanpa judul (input_full vs input_bahan_only).</p>"
        "</div>"
    )

    if comp_df is None or comp_df.empty:
        comp_df = pd.DataFrame(
            [
                {
                    "Model": "IndoBERT-base-p1 (MTL)",
                    "Input Mode": "input_full",
                    "Composite Macro-F1": 0.9706,
                    "H1 Kategori F1": 0.9987,
                    "H2 Metode F1": 0.9149,
                    "H3 Alergen Macro-F1": 0.9983,
                    "H3 Hamming Loss": 0.0005,
                },
                {
                    "Model": "BiLSTM + Attention (Scratch)",
                    "Input Mode": "input_full",
                    "Composite Macro-F1": 0.9703,
                    "H1 Kategori F1": 0.9991,
                    "H2 Metode F1": 0.9124,
                    "H3 Alergen Macro-F1": 0.9994,
                    "H3 Hamming Loss": 0.0001,
                },
                {
                    "Model": "XLM-RoBERTa-base (MTL)",
                    "Input Mode": "input_full",
                    "Composite Macro-F1": 0.9698,
                    "H1 Kategori F1": 0.9949,
                    "H2 Metode F1": 0.9175,
                    "H3 Alergen Macro-F1": 0.9969,
                    "H3 Hamming Loss": 0.0010,
                },
                {
                    "Model": "Baseline TF-IDF + LogReg",
                    "Input Mode": "input_full",
                    "Composite Macro-F1": 0.9025,
                    "H1 Kategori F1": 0.9035,
                    "H2 Metode F1": 0.8360,
                    "H3 Alergen Macro-F1": 0.9681,
                    "H3 Hamming Loss": 0.0118,
                },
                {
                    "Model": "IndoBERT-base-p1 (MTL)",
                    "Input Mode": "input_bahan_only (Ablation)",
                    "Composite Macro-F1": 0.5117,
                    "H1 Kategori F1": 0.2149,
                    "H2 Metode F1": 0.3404,
                    "H3 Alergen Macro-F1": 0.9799,
                    "H3 Hamming Loss": 0.0090,
                },
                {
                    "Model": "BiLSTM + Attention (Scratch)",
                    "Input Mode": "input_bahan_only (Ablation)",
                    "Composite Macro-F1": 0.5165,
                    "H1 Kategori F1": 0.1494,
                    "H2 Metode F1": 0.4006,
                    "H3 Alergen Macro-F1": 0.9994,
                    "H3 Hamming Loss": 0.0001,
                },
                {
                    "Model": "XLM-RoBERTa-base (MTL)",
                    "Input Mode": "input_bahan_only (Ablation)",
                    "Composite Macro-F1": 0.5767,
                    "H1 Kategori F1": 0.3133,
                    "H2 Metode F1": 0.4234,
                    "H3 Alergen Macro-F1": 0.9933,
                    "H3 Hamming Loss": 0.0034,
                },
                {
                    "Model": "Baseline TF-IDF + LogReg",
                    "Input Mode": "input_bahan_only (Ablation)",
                    "Composite Macro-F1": 0.7252,
                    "H1 Kategori F1": 0.6606,
                    "H2 Metode F1": 0.5240,
                    "H3 Alergen Macro-F1": 0.9910,
                    "H3 Hamming Loss": 0.0040,
                },
            ]
        )

    df_full = (
        comp_df[comp_df["Input Mode"] == "input_full"]
        .sort_values("Composite Macro-F1", ascending=False)
        .reset_index(drop=True)
    )
    df_abl = comp_df[comp_df["Input Mode"] != "input_full"].reset_index(drop=True)

    best_comp = df_full.iloc[0]
    best_h2 = df_full.sort_values("H2 Metode F1", ascending=False).iloc[0]
    best_h3 = df_full.sort_values("H3 Alergen Macro-F1", ascending=False).iloc[0]

    render_html(
        f'<div style="display:grid;grid-template-columns:repeat(4,1fr);gap:14px;margin-bottom:18px;">'
        f'<div class="nr-card" style="border-top:3px solid #234C32;padding:16px 18px;"><div style="font-size:12px;font-weight:600;color:#6E7871;margin-bottom:6px;">Best Composite F1</div><div class="nr-mono" style="font-size:1.55rem;font-weight:800;color:#234C32;">{best_comp["Composite Macro-F1"]:.4f}</div><div class="nr-mono" style="font-size:12px;color:#49544D;margin-top:4px;">{html.escape(best_comp["Model"].split(" (")[0])}</div></div>'
        f'<div class="nr-card" style="border-top:3px solid #234C32;padding:16px 18px;"><div style="font-size:12px;font-weight:600;color:#6E7871;margin-bottom:6px;">Best Metode Memasak</div><div class="nr-mono" style="font-size:1.55rem;font-weight:800;color:#234C32;">{best_h2["H2 Metode F1"]:.4f}</div><div class="nr-mono" style="font-size:12px;color:#49544D;margin-top:4px;">{html.escape(best_h2["Model"].split(" (")[0])}</div></div>'
        f'<div class="nr-card" style="border-top:3px solid #234C32;padding:16px 18px;"><div style="font-size:12px;font-weight:600;color:#6E7871;margin-bottom:6px;">Best Deteksi Alergen</div><div class="nr-mono" style="font-size:1.55rem;font-weight:800;color:#234C32;">{best_h3["H3 Alergen Macro-F1"]:.4f}</div><div class="nr-mono" style="font-size:12px;color:#49544D;margin-top:4px;">{html.escape(best_h3["Model"].split(" (")[0])}</div></div>'
        f'<div class="nr-card" style="border-top:3px solid #234C32;padding:16px 18px;"><div style="font-size:12px;font-weight:600;color:#6E7871;margin-bottom:6px;">Model Paling Efisien</div><div class="nr-mono" style="font-size:1.45rem;font-weight:800;color:#234C32;">4.16M Params</div><div class="nr-mono" style="font-size:12px;color:#49544D;margin-top:4px;">BiLSTM • 15.9 mnt (30× ringan)</div></div>'
        "</div>"
    )

    max_comp, max_h1 = (
        df_full["Composite Macro-F1"].max(),
        df_full["H1 Kategori F1"].max(),
    )
    max_h2, max_h3, min_hl = (
        df_full["H2 Metode F1"].max(),
        df_full["H3 Alergen Macro-F1"].max(),
        df_full["H3 Hamming Loss"].min(),
    )

    def _cell(val: float, is_best: bool) -> str:
        if is_best:
            return f'<td style="text-align:right;"><span class="nr-mono" style="display:inline-block;padding:3px 8px;border-radius:6px;background:#234C32;color:#FFFFFF;font-weight:700;">{val:.4f}</span></td>'
        return f'<td class="nr-mono" style="text-align:right;color:#17201A;">{val:.4f}</td>'

    comp_rows = []
    for _, row in df_full.iterrows():
        comp_rows.append(
            f'<tr><td style="font-weight:600;color:#17201A;">{html.escape(str(row["Model"]))}</td>'
            + _cell(
                float(row["Composite Macro-F1"]),
                float(row["Composite Macro-F1"]) >= max_comp - 1e-6,
            )
            + _cell(
                float(row["H1 Kategori F1"]),
                float(row["H1 Kategori F1"]) >= max_h1 - 1e-6,
            )
            + _cell(
                float(row["H2 Metode F1"]), float(row["H2 Metode F1"]) >= max_h2 - 1e-6
            )
            + _cell(
                float(row["H3 Alergen Macro-F1"]),
                float(row["H3 Alergen Macro-F1"]) >= max_h3 - 1e-6,
            )
            + _cell(
                float(row["H3 Hamming Loss"]),
                float(row["H3 Hamming Loss"]) <= min_hl + 1e-6,
            )
            + "</tr>"
        )

    render_html(
        f'<div class="nr-card" style="padding:0;overflow:hidden;margin-bottom:18px;">'
        f'<div style="padding:14px 20px;background:#FAF8F5;border-bottom:1px solid #E4E0D8;display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;">'
        f'<span style="font-size:1.05rem;font-weight:800;color:#17201A;">Tabel Perbandingan Resmi 4 Model (input_full)</span>'
        f'<span class="nr-pill-soft">Sorotan hijau tua = metrik terbaik per kolom</span></div>'
        f'<div style="overflow-x:auto;"><table class="nr-table"><thead><tr>'
        f'<th>Arsitektur Model</th><th style="text-align:right;">Composite F1</th><th style="text-align:right;">H1 Kategori</th>'
        f'<th style="text-align:right;">H2 Metode</th><th style="text-align:right;">H3 Alergen</th><th style="text-align:right;">Hamming Loss</th>'
        f"</tr></thead><tbody>{''.join(comp_rows)}</tbody></table></div></div>"
    )

    c_bar, c_heat = st.columns([1.08, 1.0], gap="large")
    with c_bar:
        groups_svg = []
        for idx, (_, row) in enumerate(df_full.iterrows()):
            gx = 64 + idx * 114
            short_lbl = (
                str(row["Model"])
                .split(" (")[0]
                .replace("Baseline ", "")
                .replace("-base-p1", "")
                .replace("-base", "")
                .replace(" + Attention", "")
                .replace(" + LogReg", "")
            )
            vals = [
                (float(row["H1 Kategori F1"]), MONO_RAMP[0]),
                (float(row["H2 Metode F1"]), MONO_RAMP[1]),
                (float(row["H3 Alergen Macro-F1"]), MONO_RAMP[2]),
                (float(row["Composite Macro-F1"]), MONO_RAMP[3]),
            ]
            bars = []
            for bi, (v, col_hex) in enumerate(vals):
                bh = max(4.0, ((max(0.80, min(1.00, v)) - 0.80) / 0.20) * 168.0)
                bars.append(
                    f'<rect x="{gx + bi * 21}" y="{188.0 - bh:.1f}" width="18" height="{bh:.1f}" rx="3" fill="{col_hex}"><title>{short_lbl}: {v:.4f}</title></rect>'
                )
            groups_svg.append(
                "".join(bars)
                + f'<text x="{gx + 40}" y="210" text-anchor="middle" fill="#17201A" style="font-size:12px;font-weight:600;">{html.escape(short_lbl)}</text>'
            )

        render_html(
            '<div class="nr-card" style="height:100%;">'
            '<div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;margin-bottom:12px;">'
            '<span style="font-size:1.05rem;font-weight:800;color:#17201A;">Perbandingan Macro-F1 per Head</span>'
            '<div style="display:flex;gap:10px;font-size:11.5px;color:#49544D;font-weight:600;">'
            f'<span><span style="display:inline-block;width:9px;height:9px;border-radius:2px;background:{MONO_RAMP[0]};margin-right:4px;"></span>H1</span>'
            f'<span><span style="display:inline-block;width:9px;height:9px;border-radius:2px;background:{MONO_RAMP[1]};margin-right:4px;"></span>H2</span>'
            f'<span><span style="display:inline-block;width:9px;height:9px;border-radius:2px;background:{MONO_RAMP[2]};margin-right:4px;"></span>H3</span>'
            f'<span><span style="display:inline-block;width:9px;height:9px;border-radius:2px;background:{MONO_RAMP[3]};margin-right:4px;"></span>Comp</span></div></div>'
            '<svg viewBox="0 0 520 222" style="width:100%;height:auto;display:block;">'
            '<line x1="44" y1="20" x2="508" y2="20" stroke="#E4E0D8" stroke-width="1"></line><text x="38" y="24" text-anchor="end" fill="#6E7871" style="font-family:JetBrains Mono,monospace;font-size:11px;">1.00</text>'
            '<line x1="44" y1="62" x2="508" y2="62" stroke="#E4E0D8" stroke-width="1" stroke-dasharray="3 3"></line><text x="38" y="66" text-anchor="end" fill="#6E7871" style="font-family:JetBrains Mono,monospace;font-size:11px;">0.95</text>'
            '<line x1="44" y1="104" x2="508" y2="104" stroke="#E4E0D8" stroke-width="1" stroke-dasharray="3 3"></line><text x="38" y="108" text-anchor="end" fill="#6E7871" style="font-family:JetBrains Mono,monospace;font-size:11px;">0.90</text>'
            '<line x1="44" y1="146" x2="508" y2="146" stroke="#E4E0D8" stroke-width="1" stroke-dasharray="3 3"></line><text x="38" y="150" text-anchor="end" fill="#6E7871" style="font-family:JetBrains Mono,monospace;font-size:11px;">0.85</text>'
            '<line x1="44" y1="188" x2="508" y2="188" stroke="#D0CAC0" stroke-width="1"></line><text x="38" y="192" text-anchor="end" fill="#6E7871" style="font-family:JetBrains Mono,monospace;font-size:11px;">0.80</text>'
            + "".join(groups_svg)
            + "</svg></div>"
        )

    with c_heat:
        alg_cols = ["telur", "kacang", "seafood", "dairy", "gluten", "kedelai"]
        fallback_per_alg = {
            "indobert": {
                "telur": 0.9998,
                "kacang": 0.9979,
                "seafood": 0.9992,
                "dairy": 0.9972,
                "gluten": 0.9960,
                "kedelai": 0.9996,
            },
            "bilstm": {
                "telur": 1.0000,
                "kacang": 0.9986,
                "seafood": 0.9998,
                "dairy": 1.0000,
                "gluten": 0.9983,
                "kedelai": 1.0000,
            },
            "xlmr": {
                "telur": 0.9998,
                "kacang": 0.9986,
                "seafood": 0.9985,
                "dairy": 0.9937,
                "gluten": 0.9920,
                "kedelai": 0.9989,
            },
            "tfidf": {
                "telur": 0.9872,
                "kacang": 0.9777,
                "seafood": 0.9765,
                "dairy": 0.9317,
                "gluten": 0.9477,
                "kedelai": 0.9877,
            },
        }
        heat_rows = []
        for mkey, mlbl in [
            ("indobert", "IndoBERT"),
            ("bilstm", "BiLSTM"),
            ("xlmr", "XLM-R"),
            ("tfidf", "TF-IDF"),
        ]:
            vals = (
                [
                    float(
                        metric_jsons[mkey]["test_input_full"]["head3_alergen"][
                            "per_label"
                        ][a]["f1"]
                    )
                    for a in alg_cols
                ]
                if mkey in metric_jsons
                else [fallback_per_alg[mkey][a] for a in alg_cols]
            )
            tds = []
            for v in vals:
                if v >= 0.9985:
                    bg, tc, fw = "#234C32", "#FFFFFF", "700"
                elif v >= 0.990:
                    bg, tc, fw = "#DCE8DF", "#183523", "600"
                else:
                    bg, tc, fw = "#F3F1EC", "#49544D", "500"
                tds.append(
                    f'<td class="nr-mono" style="background:{bg};color:{tc};font-weight:{fw};border-radius:6px;padding:10px 4px;text-align:center;font-size:12px;">{v:.4f}</td>'
                )
            heat_rows.append(
                f'<tr><th style="text-align:left;font-size:12px;font-weight:700;color:#17201A;padding-right:8px;">{mlbl}</th>{"".join(tds)}</tr>'
            )

        render_html(
            '<div class="nr-card" style="height:100%;">'
            '<div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:14px;">'
            '<span style="font-size:1.05rem;font-weight:800;color:#17201A;">Heatmap F1-Score per Alergen (4×6)</span>'
            '<span class="nr-mono" style="font-size:11.5px;color:#6E7871;">Test Set</span></div>'
            '<div style="overflow-x:auto;"><table style="width:100%;border-collapse:separate;border-spacing:5px;">'
            '<thead><tr><th style="text-align:left;font-size:11.5px;color:#6E7871;">Model</th>'
            + "".join(
                f'<th style="font-size:11.5px;color:#6E7871;text-align:center;">{a.capitalize()}</th>'
                for a in alg_cols
            )
            + f"</tr></thead><tbody>{''.join(heat_rows)}</tbody></table></div></div>"
        )

    render_html('<div style="height:18px;"></div>')
    if not df_abl.empty:
        merged_abl = df_full[["Model", "H1 Kategori F1", "H3 Alergen Macro-F1"]].merge(
            df_abl[["Model", "H1 Kategori F1", "H3 Alergen Macro-F1"]],
            on="Model",
            suffixes=("_full", "_bahan"),
        )
        with st.container(border=True):
            render_html(
                '<div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;padding-bottom:12px;border-bottom:1px solid #E4E0D8;margin-bottom:14px;">'
                '<div><div style="font-size:1.10rem;font-weight:800;color:#17201A;">Uji Ketahanan Tanpa Judul — input_full vs input_bahan_only</div>'
                '<div style="font-size:13px;color:#49544D;">Mengukur stabilitas deteksi alergen ketika [JUDUL] dan [LANGKAH] dihapus sepenuhnya.</div></div>'
                '<span class="nr-mono" style="font-size:11.5px;color:#6E7871;">Ablation Protocol • 6.851 Resep</span></div>'
            )

            ab1, ab2 = st.columns(2, gap="large")
            alg_rows_html, kat_rows_html = [], []
            for _, r in merged_abl.iterrows():
                mshort = str(r["Model"]).split(" (")[0].replace("Baseline ", "")
                a_f, a_b = (
                    float(r["H3 Alergen Macro-F1_full"]) * 100,
                    float(r["H3 Alergen Macro-F1_bahan"]) * 100,
                )
                k_f, k_b = (
                    float(r["H1 Kategori F1_full"]) * 100,
                    float(r["H1 Kategori F1_bahan"]) * 100,
                )
                alg_rows_html.append(
                    f'<div style="margin-bottom:11px;">'
                    f'<div style="display:flex;justify-content:space-between;font-size:12.5px;margin-bottom:4px;">'
                    f'<span style="font-weight:600;color:#17201A;">{html.escape(mshort)}</span>'
                    f'<span class="nr-mono" style="color:#234C32;">Full {a_f:.2f}% → Bahan {a_b:.2f}%</span></div>'
                    f'<div style="height:7px;background:#EFECE5;border-radius:999px;overflow:hidden;margin-bottom:3px;"><div style="width:{a_f:.1f}%;height:100%;background:#183523;"></div></div>'
                    f'<div style="height:7px;background:#EFECE5;border-radius:999px;overflow:hidden;"><div style="width:{a_b:.1f}%;height:100%;background:#7A9E86;"></div></div></div>'
                )
                kat_rows_html.append(
                    f'<div style="margin-bottom:11px;">'
                    f'<div style="display:flex;justify-content:space-between;font-size:12.5px;margin-bottom:4px;">'
                    f'<span style="font-weight:600;color:#17201A;">{html.escape(mshort)}</span>'
                    f'<span class="nr-mono" style="color:#234C32;">Full {k_f:.2f}% → Bahan {k_b:.2f}%</span></div>'
                    f'<div style="height:7px;background:#EFECE5;border-radius:999px;overflow:hidden;margin-bottom:3px;"><div style="width:{k_f:.1f}%;height:100%;background:#183523;"></div></div>'
                    f'<div style="height:7px;background:#EFECE5;border-radius:999px;overflow:hidden;"><div style="width:{k_b:.1f}%;height:100%;background:#7A9E86;"></div></div></div>'
                )

            with ab1:
                render_html(
                    '<div style="background:#FAF8F5;border:1px solid #E4E0D8;border-radius:12px;padding:16px;">'
                    '<div style="display:flex;justify-content:space-between;margin-bottom:12px;">'
                    '<span style="font-size:13.5px;font-weight:700;color:#17201A;">Head 3: Deteksi Alergen (Stabil)</span>'
                    '<span class="nr-mono" style="font-size:11.5px;color:#234C32;font-weight:600;">97.99% – 99.94%</span></div>'
                    + "".join(alg_rows_html)
                    + "</div>"
                )
            with ab2:
                render_html(
                    '<div style="background:#FAF8F5;border:1px solid #E4E0D8;border-radius:12px;padding:16px;">'
                    '<div style="display:flex;justify-content:space-between;margin-bottom:12px;">'
                    '<span style="font-size:13.5px;font-weight:700;color:#17201A;">Head 1: Kategori Hidangan (Tanpa [JUDUL])</span>'
                    '<span class="nr-mono" style="font-size:11.5px;color:#6E7871;">Shortcut Reliance</span></div>'
                    + "".join(kat_rows_html)
                    + "</div>"
                )

            render_html('<div style="height:12px;"></div>')
            ins1, ins2 = st.columns(2, gap="large")
            with ins1:
                render_html(
                    '<div style="background:#EEF4EF;border:1px solid #C5D7CA;border-radius:10px;padding:14px 16px;">'
                    '<div style="font-weight:700;color:#183523;font-size:13.5px;margin-bottom:4px;">01 • Keamanan Pangan Tetap Andal Tanpa Judul</div>'
                    '<div style="font-size:13px;color:#183523;line-height:1.5;">Head 3 Alergen bertahan di <b>99.94% (BiLSTM)</b>, <b>99.33% (XLM-R)</b>, dan <b>97.99% (IndoBERT)</b> pada mode bahan saja, membuktikan attention benar-benar membaca bahan pemicu alergi.</div></div>'
                )
            with ins2:
                render_html(
                    '<div style="background:#FAF8F5;border:1px solid #E4E0D8;border-radius:10px;padding:14px 16px;">'
                    '<div style="font-weight:700;color:#17201A;font-size:13.5px;margin-bottom:4px;">02 • Judul Resep Krusial untuk Taksonomi Hidangan</div>'
                    '<div style="font-size:13px;color:#49544D;line-height:1.5;">Model sekuensial sangat mengandalkan posisi <code>[JUDUL]</code> pada Head 1, sehingga terjadi <i>distribution shift</i> saat judul dihapus — di antara model DL, <b>XLM-RoBERTa (31.33%)</b> paling tangguh.</div></div>'
                )

    render_html('<div style="height:12px;"></div>')
    if histories:
        with st.expander(
            "Kurva Konvergensi Training (Validation Loss & Composite Macro-F1)"
        ):
            ch1, ch2 = st.columns(2)
            with ch1:
                fig, ax = plt.subplots(figsize=(6.2, 3.4))
                styles = ["-o", "--s", ":^"]
                for idx, (mname, hdf) in enumerate(histories.items()):
                    ax.plot(
                        hdf["epoch"],
                        hdf["val_loss"],
                        styles[idx % 3],
                        color=MONO_RAMP[idx],
                        label=mname,
                        linewidth=2,
                    )
                ax.set_title(
                    "Validation Total Loss per Epoch",
                    fontsize=11,
                    fontweight="bold",
                    color="#17201A",
                )
                ax.set_xlabel("Epoch")
                ax.set_ylabel("Val Loss")
                ax.grid(alpha=0.25)
                ax.legend()
                plt.tight_layout()
                render_fig(fig)
            with ch2:
                fig, ax = plt.subplots(figsize=(6.2, 3.4))
                styles = ["-o", "--s", ":^"]
                for idx, (mname, hdf) in enumerate(histories.items()):
                    ax.plot(
                        hdf["epoch"],
                        hdf["val_composite_f1"],
                        styles[idx % 3],
                        color=MONO_RAMP[idx],
                        label=mname,
                        linewidth=2,
                    )
                ax.set_title(
                    "Validation Composite Macro-F1 per Epoch",
                    fontsize=11,
                    fontweight="bold",
                    color="#17201A",
                )
                ax.set_xlabel("Epoch")
                ax.set_ylabel("Composite Macro-F1")
                ax.set_ylim(0.95, 0.98)
                ax.grid(alpha=0.25)
                ax.legend()
                plt.tight_layout()
                render_fig(fig)

    with st.expander("Galeri Confusion Matrix Resmi (`artifacts/figures/`)"):
        fig_files = [
            (
                "Baseline TF-IDF — Confusion Matrix",
                FIG_DIR / "06_cm_tfidf_baseline.png",
            ),
            ("BiLSTM + Attention — Confusion Matrix", FIG_DIR / "08_cm_bilstm_mtl.png"),
            ("IndoBERT — Confusion Matrix", FIG_DIR / "11b_cm_indobert_mtl.png"),
            ("XLM-RoBERTa — Confusion Matrix", FIG_DIR / "12b_cm_xlmr_mtl.png"),
        ]
        existing = [(lbl, fp) for lbl, fp in fig_files if fp.exists()]
        if existing:
            cols_g = st.columns(2)
            for idx, (lbl, fp) in enumerate(existing):
                with cols_g[idx % 2]:
                    render_image_file(fp, caption=lbl)
        else:
            st.info(
                "Belum ada gambar Confusion Matrix ditemukan di `artifacts/figures/`."
            )


# ==================== PAGE 5: ABOUT ====================
def render_about_page() -> None:
    render_html(
        '<div class="nr-banner" style="padding:26px 28px;">'
        '<div style="display:inline-flex;align-items:center;padding:4px 12px;border-radius:999px;background:#EEF4EF;border:1px solid #C5D7CA;margin-bottom:10px;">'
        '<span style="font-size:11px;font-weight:700;color:#234C32;letter-spacing:0.06em;text-transform:uppercase;">MISI &amp; LATAR BELAKANG</span></div>'
        '<h1 style="max-width:820px;margin:0 auto 10px auto;">Tentang NusaRasa <span style="color:#234C32;">AI</span> — Transparansi Kuliner Nusantara untuk Kesehatan</h1>'
        '<p style="max-width:800px;line-height:1.65;">Kekayaan masakan Indonesia memadukan rempah, pasta fermentasi, dan bahan pelengkap yang kerap menyimpan alergen tersembunyi seperti terasi (seafood), kemiri (kacang), kecap (kedelai), maupun telur. NusaRasa AI menjembatani pelestarian kuliner 38 provinsi Indonesia dengan perlindungan keamanan pangan berbasis Multi-Task Explainable AI.</p>'
        "</div>"
    )

    render_html(
        '<div class="nr-card" style="margin-bottom:18px;">'
        '<div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;padding-bottom:12px;border-bottom:1px solid #E4E0D8;margin-bottom:16px;">'
        '<div><div style="font-size:1.10rem;font-weight:800;color:#17201A;">Arsitektur Sistem &amp; Alur Pipeline AI</div>'
        '<div style="font-size:13px;color:#49544D;">Empat tahap pemrosesan terpadu dari kurasi resep hingga visualisasi atribusi kata pemicu alergi.</div></div>'
        '<span class="nr-pill-soft nr-mono">End-to-End MTL Pipeline</span></div>'
        '<div style="display:grid;grid-template-columns:repeat(4,1fr);gap:14px;">'
        '<div style="background:#FAF8F5;border:1px solid #E4E0D8;border-top:3px solid #234C32;border-radius:12px;padding:16px;"><span class="nr-mono" style="background:#EEF4EF;color:#234C32;padding:2px 8px;border-radius:6px;font-size:11.5px;font-weight:700;">STEP 01</span><div style="font-size:15px;font-weight:700;color:#17201A;margin:10px 0 6px 0;">Data Curation</div><div style="font-size:13px;color:#49544D;line-height:1.5;">68.505 Resep Nusantara tervalidasi, split stratified 80/10/10 bebas kebocoran data.</div></div>'
        '<div style="background:#FAF8F5;border:1px solid #E4E0D8;border-top:3px solid #234C32;border-radius:12px;padding:16px;"><span class="nr-mono" style="background:#EEF4EF;color:#234C32;padding:2px 8px;border-radius:6px;font-size:11.5px;font-weight:700;">STEP 02</span><div style="font-size:15px;font-weight:700;color:#17201A;margin:10px 0 6px 0;">Shared Text Encoder</div><div style="font-size:13px;color:#49544D;line-height:1.5;">BiLSTM / IndoBERT / XLM-RoBERTa untuk representasi semantik teks resep.</div></div>'
        '<div style="background:#FAF8F5;border:1px solid #E4E0D8;border-top:3px solid #234C32;border-radius:12px;padding:16px;"><span class="nr-mono" style="background:#EEF4EF;color:#234C32;padding:2px 8px;border-radius:6px;font-size:11.5px;font-weight:700;">STEP 03</span><div style="font-size:15px;font-weight:700;color:#17201A;margin:10px 0 6px 0;">3 Task-Specific Heads</div><div style="font-size:13px;color:#49544D;line-height:1.5;">Additive Attention terpisah untuk Kategori, Metode Memasak, dan 6 Alergen Pangan.</div></div>'
        '<div style="background:#FAF8F5;border:1px solid #E4E0D8;border-top:3px solid #234C32;border-radius:12px;padding:16px;"><span class="nr-mono" style="background:#EEF4EF;color:#234C32;padding:2px 8px;border-radius:6px;font-size:11.5px;font-weight:700;">STEP 04</span><div style="font-size:15px;font-weight:700;color:#17201A;margin:10px 0 6px 0;">Threshold &amp; XAI</div><div style="font-size:13px;color:#49544D;line-height:1.5;">Ambang batas alergen terkalibrasi di Val Set &amp; sorotan kata pemicu level kata.</div></div>'
        "</div></div>"
    )

    c_health, c_tech = st.columns(2, gap="large")
    with c_health:
        render_html(
            '<div class="nr-card" style="height:100%;display:flex;flex-direction:column;justify-content:space-between;gap:16px;">'
            '<div><div style="font-size:1.06rem;font-weight:800;color:#17201A;margin-bottom:12px;">6 Profil Alergen &amp; Panduan Kesehatan</div>'
            '<div style="display:flex;flex-wrap:wrap;gap:6px;margin-bottom:12px;">'
            '<span class="nr-pill-solid">▲ Telur</span><span class="nr-pill-solid">▲ Kacang</span>'
            '<span class="nr-pill-solid">▲ Seafood</span><span class="nr-pill-solid">▲ Dairy</span>'
            '<span class="nr-pill-solid">▲ Gluten</span><span class="nr-pill-solid">▲ Kedelai</span></div>'
            '<p style="font-size:13.5px;color:#49544D;line-height:1.6;margin:0;">Setiap resep dianalisis terhadap enam kelompok alergen utama yang paling sering muncul dalam masakan Indonesia, termasuk bahan turunan seperti terasi, petis, tauco, kecap, dan kemiri.</p></div>'
            '<div style="background:#EEF4EF;border:1px solid #C5D7CA;border-radius:10px;padding:14px 16px;">'
            '<div style="font-size:12.5px;font-weight:700;color:#183523;margin-bottom:4px;">Catatan Keamanan Medis</div>'
            '<div style="font-size:12.5px;color:#183523;line-height:1.55;">Prediksi AI bertujuan membantu kesadaran kuliner dan edukasi bahan pangan, serta tidak menggantikan nasihat medis dokter atau uji alergi klinis resmi.</div></div></div>'
        )
    with c_tech:
        render_html(
            '<div class="nr-card" style="height:100%;display:flex;flex-direction:column;justify-content:space-between;gap:14px;">'
            '<div><div style="font-size:1.06rem;font-weight:800;color:#17201A;margin-bottom:12px;">Spesifikasi Proyek &amp; Teknologi</div>'
            '<table class="nr-table"><tbody>'
            '<tr><td style="color:#6E7871;font-weight:600;">Deep Learning</td><td class="nr-mono" style="text-align:right;">PyTorch • Hugging Face Transformers</td></tr>'
            '<tr><td style="color:#6E7871;font-weight:600;">Baseline &amp; Metrik</td><td class="nr-mono" style="text-align:right;">Scikit-Learn • Threshold Tuning</td></tr>'
            '<tr><td style="color:#6E7871;font-weight:600;">Peta &amp; Antarmuka</td><td class="nr-mono" style="text-align:right;">Streamlit • Plotly 38 Provinsi</td></tr>'
            '<tr><td style="color:#6E7871;font-weight:600;">Identitas Warna</td><td class="nr-mono" style="text-align:right;color:#234C32;font-weight:700;">Deep Botanical #234C32 • Cream #FAF8F5</td></tr>'
            '<tr><td style="color:#6E7871;font-weight:600;">Sumber Dataset</td><td class="nr-mono" style="text-align:right;color:#234C32;">junwatu/indonesian-recipes</td></tr>'
            "</tbody></table></div>"
            '<div style="background:#FAF8F5;border:1px solid #E4E0D8;border-radius:10px;padding:10px 14px;display:flex;justify-content:space-between;font-size:12.5px;">'
            '<span style="color:#49544D;">Versi Platform</span>'
            '<span class="nr-mono" style="font-weight:700;color:#234C32;">NusaRasa AI v3.0 • UAP ML 2026</span></div></div>'
        )


# ==================== MAIN ROUTER ====================
if not st.session_state["entered_dashboard"]:
    render_landing_page()
else:
    main_bg_uri = (
        file_to_data_uri(str(UI_ASSETS["main_bg"])) if UI_ASSETS["main_bg"] else None
    )
    inject_global_css(is_welcome=False, bg_uri=main_bg_uri)
    selected_key, device_str, ablation_mode, available_keys = render_settings_sidebar()
    render_top_navbar()

    page = st.session_state["active_page"]
    if page == "Beranda":
        render_beranda_page()
    elif page == "Prediksi Live":
        render_prediksi_live_page(
            selected_key, device_str, ablation_mode, available_keys
        )
    elif page == "Batch Query":
        render_batch_query_page(selected_key, device_str, ablation_mode, available_keys)
    elif page == "Benchmark":
        render_benchmark_page()
    elif page == "About":
        render_about_page()
