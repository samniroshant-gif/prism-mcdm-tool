"""
PRISM — Sustainability MCDM Assessment Tool
Streamlit implementation

Levels:
  1. System definition (alternatives, categories, custom indicators, units, indicator values)
  1.5 Correlation check (within-category Spearman correlation review, informational)
  2. Indicator processing (MEREC normalisation/weights, N2 normalisation, category scores)
  3. Decision aggregation (Entropy/CRITIC/CILOS weighting + GPM consolidation,
                            TOPSIS/VIKOR/ELECTRE II/MULTIMOORA/WASPAS, PSI compromise ranking,
                            category-combination rank-stability scatter)
  4. Optional verification: weighting-method sensitivity, benefit/cost indicator
     sensitivity, Monte Carlo Dirichlet uncertainty.

Run with:  streamlit run app.py
"""

import functools
import itertools
import os
import base64
from html import escape as _esc
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
import matplotlib.colors as mcolors
import streamlit as st
import io
import plotly.graph_objects as go
from datetime import datetime
try:
    import openpyxl
    from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
    from openpyxl.utils import get_column_letter
    OPENPYXL_OK = True
except ImportError:
    OPENPYXL_OK = False
from scipy.stats import spearmanr
from scipy.special import logsumexp

st.set_page_config(
    page_title="PRISM | Sustainability MCDM Assessment",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Cloud-safe Times New Roman lookalike (Tinos) for matplotlib + CSS @font-face
_FONT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fonts")
_TINO_FILES = [
    ("Tinos-Regular.ttf", "normal", 400),
    ("Tinos-Bold.ttf", "normal", 700),
    ("Tinos-Italic.ttf", "italic", 400),
    ("Tinos-BoldItalic.ttf", "italic", 700),
]
_FONT_FACE_CSS = []
for _fname, _style, _weight in _TINO_FILES:
    _fpath = os.path.join(_FONT_DIR, _fname)
    if os.path.isfile(_fpath):
        try:
            fm.fontManager.addfont(_fpath)
        except Exception:
            pass
        try:
            with open(_fpath, "rb") as _fh:
                _b64 = base64.b64encode(_fh.read()).decode("ascii")
            _FONT_FACE_CSS.append(
                f"@font-face{{font-family:'Tinos';font-style:{_style};font-weight:{_weight};"
                f"src:url(data:font/ttf;base64,{_b64}) format('truetype');"
                f"font-display:swap;}}"
            )
        except Exception:
            pass

_FONT_CSS = '"Inter", "Segoe UI", system-ui, -apple-system, sans-serif'
_FONT_FACES = "\n".join(_FONT_FACE_CSS)

# Brand palette — industry / corporate sustainability tooling
_BRAND_NAVY   = "#0D2B5E"
_BRAND_SLATE  = "#4A5568"
_BRAND_MUTED  = "#6B7A99"
_BRAND_TEXT   = "#1A202C"
_BRAND_BORDER = "#DCE3EF"
_BRAND_BG     = "#F7F9FC"
_BRAND_CARD   = "#FFFFFF"
_BRAND_ACCENT = "#1A3A6E"
_BRAND_TEAL   = "#0E7490"

_PSI_HELP = (
    "PSI trade-off (p): values near 0 favour rank stability across MCDM methods; "
    "values near 1 favour average performance. p = 0.50 balances both."
)

FIELD_HELP = {
    "n_alternatives": "Number of options to compare (2–10). Each alternative receives a name and rank.",
    "alternative_name": "Short label for this option — shown in charts, tables, and the Excel report.",
    "category": "Sustainability dimension to include. Select at least one category to proceed.",
    "use_custom": "Add criteria beyond PRISM's predefined indicator library for this assessment.",
    "custom_count": "How many extra indicators to define for this category (0–5).",
    "indicator_name": "Name of the custom criterion as it appears in tables and charts.",
    "indicator_unit": "Measurement unit (e.g. kg CO₂, £, %, dB).",
    "indicator_direction": "Benefit = higher is better; Cost = lower is better for ranking.",
    "indicator_enable": "Include or exclude this predefined indicator from the assessment.",
    "unit_select": "Measurement unit for this indicator in the decision matrix.",
    "custom_unit": "Enter a unit not available in the preset dropdown.",
    "indicator_value": "Raw measured value for this alternative on this indicator.",
    "l3_category": "Category score carried forward into Level 3 MCDM aggregation.",
    "weight_equal": "Treat every selected category as equally important.",
    "weight_entropy": "Weight categories by data dispersion — more variation means higher influence.",
    "weight_critic": "Weight by contrast and correlation — distinct, non-redundant categories score higher.",
    "weight_cilos": "Weight by criteria impact loss — captures how much the other categories lose when an alternative is chosen for its best performance in one category.",
    "mcdm_method": "Ranking technique applied to weighted category scores before PSI aggregation.",
    "psi_p": _PSI_HELP,
    "combo_p": "p value used when computing PSI ranks across every category subset combination.",
    "psi_combo_p": "p for the PSI-combo tie-breaker when multiple alternatives share rank 1.",
    "analytics_tool": "Optional post-results analysis — contribution, leave-one-out, or stakeholder simulation.",
    "rr_exclude": "Temporarily remove alternatives to test whether rankings reverse.",
    "alt_norm": "Alternative normalisation method to compare against the linear sum-based (N2) baseline.",
    "unc_pct": "Percentage perturbation applied to indicator values in uncertainty analysis.",
    "n_iter": "Number of Monte Carlo or bootstrap iterations — higher values give smoother estimates.",
    "mc_k": "Dirichlet concentration parameter — lower k means more weight uncertainty.",
    "mc_override": "Manually set the Dirichlet k instead of using the automatic estimate.",
    "ben_pct": "Percentage change applied to benefit-type indicators in sensitivity analysis.",
    "cost_pct": "Percentage change applied to cost-type indicators in sensitivity analysis.",
    "stakeholder_weight": "Relative importance assigned to this category in the stakeholder simulation.",
}

def tnr_label(text, *, color="#1A202C", size="12pt", weight="400", strike=False):
    """Render plain UI text in Times/Tinos (st.text uses a fixed sans font)."""
    deco = "text-decoration:line-through;" if strike else ""
    st.markdown(
        f"<div style='font-family:{_FONT_CSS};font-size:{size};font-weight:{weight};"
        f"color:{color};margin:4px 0;line-height:1.4;{deco}'>{text}</div>",
        unsafe_allow_html=True,
    )

st.markdown(f"""
<style>
{_FONT_FACES}
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
@import url('https://fonts.googleapis.com/css2?family=Tinos:ital,wght@0,400;0,700;1,400;1,700&display=swap');
@import url('https://fonts.googleapis.com/css2?family=Material+Symbols+Rounded:opsz,wght,FILL,GRAD@24,400,0,0&display=swap');

/* ── Global Times / Tinos (no blanket span — preserves Material Icons) ── */
html, body, .stApp,
[data-testid="stAppViewContainer"],
[data-testid="stHeader"],
[data-testid="stToolbar"],
[data-testid="stSidebar"],
[data-testid="stMarkdownContainer"],
[data-testid="stWidgetLabel"],
[data-testid="stMetricValue"],
[data-testid="stMetricLabel"],
[data-testid="stMetricDelta"],
[data-testid="stCaptionContainer"],
[data-testid="stText"],
[data-testid="stText"] *,
.stMarkdown, .stText, .stCaption, .stAlert, .stTooltipContent,
.stCheckbox, .stRadio, .stSelectbox, .stMultiSelect,
.stNumberInput, .stTextInput, .stTextArea, .stSlider,
.stDownloadButton > button,
[data-baseweb="select"], [data-baseweb="input"],
[data-baseweb="checkbox"], [data-baseweb="radio"],
[data-baseweb="tag"], [data-baseweb="button"],
[data-testid="stDataFrame"] *,
[data-testid="stTable"] *,
[data-testid="stDataEditor"] *,
table, th, td, .stDataFrame, .stTable, .stDataEditor,
div, p, label, input, textarea, select, button, pre {{
    font-family: {_FONT_CSS} !important;
    font-size: 11pt !important;
}}

/* Force Streamlit fixed/monospace text widgets onto Tinos */
[data-testid="stText"],
[data-testid="stText"] pre,
.stText, .stText pre,
pre, code, .stCodeBlock, .stCode {{
    font-family: {_FONT_CSS} !important;
}}

/* ── Checkbox / radio / widget labels ── */
.stCheckbox label,
.stCheckbox p,
.stRadio label,
.stRadio p,
[data-testid="stWidgetLabel"],
[data-testid="stWidgetLabel"] p,
[data-testid="stMarkdownContainer"] p,
[data-testid="stCaptionContainer"],
.stCaption {{
    font-family: {_FONT_CSS} !important;
    font-size: 11pt !important;
}}

/* ── Headings — dark blue, bold ── */
h1, h2, h3, h4, h5, h6,
[data-testid="stMarkdownContainer"] h1,
[data-testid="stMarkdownContainer"] h2,
[data-testid="stMarkdownContainer"] h3,
[data-testid="stMarkdownContainer"] h4,
[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 {{
    font-family: {_FONT_CSS} !important;
    font-weight: 700 !important;
    color: #0D2B5E !important;
}}

/* ── Sidebar professional styling ── */
[data-testid="stSidebar"] {{
    background: #F7F9FC !important;
    border-right: 1px solid #DCE3EF !important;
}}
[data-testid="stSidebar"] .stMarkdown p,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {{
    font-size: 12pt !important;
    color: #4A5568 !important;
}}

/* ── Hide default Streamlit alert box colours — use neutral cards ── */
.stAlert {{
    border-radius: 4px !important;
    border-left: 3px solid #0D2B5E !important;
    background: #F7F9FC !important;
    color: #1A202C !important;
}}

/* ── Dataframe / table styling ── */
[data-testid="stDataFrame"] th,
[data-testid="stTable"] th {{
    background-color: #0D2B5E !important;
    color: #FFFFFF !important;
    font-weight: 700 !important;
    font-family: {_FONT_CSS} !important;
    font-size: 11pt !important;
}}
[data-testid="stDataFrame"] td,
[data-testid="stTable"] td,
[data-testid="stDataFrame"] *,
[data-testid="stTable"] *,
[data-testid="stDataEditor"] * {{
    font-family: {_FONT_CSS} !important;
    color: #1A202C !important;
}}

/* ── Button styling ── */
.stButton > button {{
    font-family: {_FONT_CSS} !important;
    font-size: 12pt !important;
    font-weight: 600 !important;
    border-radius: 4px !important;
}}
.stButton > button[kind="primary"] {{
    background-color: #0D2B5E !important;
    color: #FFFFFF !important;
    border: none !important;
}}
.stButton > button[kind="primary"]:hover {{
    background-color: #1A3A6E !important;
}}

/* ── Expander header label (not icon spans) ── */
[data-testid="stExpander"] summary p,
[data-testid="stExpander"] summary [data-testid="stMarkdownContainer"] {{
    font-family: {_FONT_CSS} !important;
    font-size: 12pt !important;
    font-weight: 600 !important;
    color: #0D2B5E !important;
}}

/* ── Material icons — sidebar, expanders, header buttons, help tooltips ── */
[data-testid="collapsedControl"] span,
[data-testid="stSidebarCollapseButton"] span,
[data-testid="stExpanderToggleIcon"],
[data-testid="stExpanderToggleIcon"] span,
[data-testid="stExpander"] summary > span,
[data-testid="stExpander"] summary span[class*="material"],
[data-testid="stExpander"] .material-icons,
[data-testid="stExpander"] [class*="material-symbols"],
[data-testid="stTooltipIcon"],
[data-testid="stTooltipIcon"] span,
[data-testid="stTooltipHoverTarget"],
[data-testid="stTooltipHoverTarget"] span,
[data-testid="stHelpButton"],
[data-testid="stHelpButton"] span,
.stCheckbox [data-testid="stTooltipIcon"],
.stCheckbox [data-testid="stTooltipHoverTarget"],
.stRadio [data-testid="stTooltipIcon"],
.stRadio [data-testid="stTooltipHoverTarget"],
span.material-icons,
span[class*="material-symbols"],
.material-icons,
[class*="material-symbols"] {{
    font-family: "Material Symbols Rounded", "Material Icons" !important;
    font-weight: normal !important;
    font-style: normal !important;
    letter-spacing: normal !important;
    text-transform: none !important;
    white-space: nowrap !important;
    font-variation-settings: 'FILL' 0, 'wght' 400, 'GRAD' 0, 'opsz' 24 !important;
}}

/* ── Progress bar ── */
.stProgress > div > div {{
    background-color: #0D2B5E !important;
}}

/* ── Hide Streamlit chrome for a cleaner enterprise shell ── */
#MainMenu {{visibility: hidden;}}
footer {{visibility: hidden;}}
[data-testid="stToolbar"] {{visibility: hidden; height: 0;}}

/* ── Progress sidebar always visible on desktop ── */
[data-testid="stSidebarCollapseButton"] {{ display: none !important; }}
@media (min-width: 768px) {{
    [data-testid="stSidebar"][aria-expanded="false"] {{
        transform: none !important;
        margin-left: 0 !important;
        left: 0 !important;
        width: 300px !important;
        min-width: 300px !important;
        max-width: 300px !important;
        visibility: visible !important;
    }}
    [data-testid="stExpandSidebarButton"] {{ display: none !important; }}
}}
/* Small screens (sidebar overlays): keep the reopen button visible */
[data-testid="stExpandSidebarButton"],
[data-testid="collapsedControl"] {{ visibility: visible !important; }}
[data-testid="stExpandSidebarButton"] span {{ color: #0D2B5E !important; }}

/* ── Main content area ── */
[data-testid="stAppViewContainer"] > .main {{
    background: {_BRAND_BG} !important;
}}
.block-container {{
    padding-top: 2rem !important;
    padding-bottom: 3rem !important;
    max-width: 1180px !important;
}}

/* ── Metrics — dashboard-style KPI tiles ── */
[data-testid="stMetric"] {{
    background: {_BRAND_CARD} !important;
    border: 1px solid {_BRAND_BORDER} !important;
    border-radius: 8px !important;
    padding: 12px 16px !important;
    box-shadow: 0 1px 3px rgba(13,43,94,0.06) !important;
}}
[data-testid="stMetricLabel"] {{
    color: {_BRAND_MUTED} !important;
    font-size: 11pt !important;
    font-weight: 500 !important;
    text-transform: uppercase !important;
    letter-spacing: 0.04em !important;
}}
[data-testid="stMetricValue"] {{
    color: {_BRAND_NAVY} !important;
    font-weight: 700 !important;
}}

/* ── Subheaders — section dividers ── */
[data-testid="stMarkdownContainer"] h3 {{
    border-bottom: 2px solid {_BRAND_BORDER} !important;
    padding-bottom: 6px !important;
    margin-top: 1.5rem !important;
}}

/* ── Sliders and inputs ── */
.stSlider [data-baseweb="slider"] div {{
    font-family: {_FONT_CSS} !important;
}}

/* ── Professional card utility (landing / info blocks) ── */
.prism-hero {{
    background: linear-gradient(135deg, {_BRAND_NAVY} 0%, #1A3A6E 100%);
    color: #FFFFFF;
    border-radius: 10px;
    padding: 36px 40px;
    margin-bottom: 28px;
    box-shadow: 0 4px 16px rgba(13,43,94,0.18);
}}
.prism-hero h1 {{
    color: #FFFFFF !important;
    font-size: 2rem !important;
    margin: 0 0 8px 0 !important;
    letter-spacing: -0.02em !important;
}}
.prism-hero p {{
    color: rgba(255,255,255,0.88) !important;
    font-size: 1.05rem !important;
    margin: 0 !important;
    line-height: 1.55 !important;
}}
.prism-card {{
    background: {_BRAND_CARD};
    border: 1px solid {_BRAND_BORDER};
    border-radius: 8px;
    padding: 20px 22px;
    height: 100%;
    box-shadow: 0 1px 4px rgba(13,43,94,0.05);
}}
.prism-card h4 {{
    color: {_BRAND_NAVY} !important;
    font-size: 13pt !important;
    margin: 0 0 8px 0 !important;
}}
.prism-card p {{
    color: {_BRAND_SLATE} !important;
    font-size: 11pt !important;
    line-height: 1.6 !important;
    margin: 0 !important;
}}
.prism-step-pill {{
    display: inline-block;
    background: {_BRAND_NAVY};
    color: #FFF;
    font-size: 10pt;
    font-weight: 600;
    padding: 4px 12px;
    border-radius: 20px;
    margin-bottom: 8px;
}}
.prism-workflow-step {{
    text-align: center;
    padding: 16px 8px;
}}
.prism-workflow-step .num {{
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 32px;
    height: 32px;
    background: {_BRAND_NAVY};
    color: #FFF;
    border-radius: 50%;
    font-weight: 700;
    font-size: 13pt;
    margin-bottom: 8px;
}}
.prism-workflow-step .lbl {{
    color: {_BRAND_NAVY};
    font-weight: 600;
    font-size: 11pt;
}}
.prism-workflow-step .sub {{
    color: {_BRAND_MUTED};
    font-size: 10pt;
    margin-top: 4px;
}}
.prism-sidebar-badge {{
    display: inline-block;
    background: #E8EEF7;
    color: {_BRAND_NAVY};
    font-size: 9pt;
    font-weight: 600;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    padding: 3px 10px;
    border-radius: 4px;
    margin-top: 6px;
}}
.prism-about-panel {{
    background: {_BRAND_CARD};
    border: 1px solid {_BRAND_BORDER};
    border-left: 4px solid {_BRAND_NAVY};
    border-radius: 8px;
    padding: 28px 32px;
    margin-bottom: 8px;
    box-shadow: 0 2px 8px rgba(13,43,94,0.06);
}}
.prism-about-title {{
    color: {_BRAND_NAVY};
    font-family: {_FONT_CSS};
    font-size: 14pt;
    font-weight: 600;
    margin: 0 0 16px 0;
    letter-spacing: -0.01em;
}}
.prism-about-body {{
    color: {_BRAND_TEXT};
    font-family: {_FONT_CSS};
    font-size: 11pt;
    line-height: 1.8;
    margin: 0 0 14px 0;
}}
.prism-dimension-row {{
    margin: 4px 0 14px 0;
}}
.prism-dimension-pill {{
    display: inline-block;
    background: {_BRAND_BG};
    border: 1px solid {_BRAND_BORDER};
    color: {_BRAND_NAVY};
    font-family: {_FONT_CSS};
    font-size: 9.5pt;
    font-weight: 500;
    padding: 4px 11px;
    border-radius: 4px;
    margin: 3px 6px 3px 0;
}}
.prism-traffic-badge {{
    display: inline-block;
    font-family: {_FONT_CSS};
    font-size: 11pt;
    font-weight: 600;
    padding: 8px 18px;
    border-radius: 6px;
    margin-bottom: 12px;
}}
.prism-traffic-green {{
    background: #DCFCE7;
    color: #166534;
    border: 1px solid #86EFAC;
}}
.prism-traffic-amber {{
    background: #FEF3C7;
    color: #92400E;
    border: 1px solid #FCD34D;
}}
.prism-traffic-red {{
    background: #FEE2E2;
    color: #991B1B;
    border: 1px solid #FCA5A5;
}}
.prism-traffic-na {{
    background: #F3F4F6;
    color: #4B5563;
    border: 1px solid #D1D5DB;
}}
.prism-framework {{
    margin: 8px 0 24px 0;
}}
.prism-framework-heading {{
    color: {_BRAND_NAVY};
    font-family: {_FONT_CSS};
    font-size: 11pt;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    margin: 0 0 14px 0;
}}
.prism-framework-level {{
    border-radius: 8px;
    padding: 16px 18px;
    margin-bottom: 10px;
    border: 1px solid {_BRAND_BORDER};
}}
.prism-framework-level.level-01 {{ background: #E6F1FB; }}
.prism-framework-level.level-02 {{ background: #E1F5EE; }}
.prism-framework-level.level-03 {{ background: #FAEEDA; }}
.prism-framework-level-title {{
    color: {_BRAND_NAVY};
    font-family: {_FONT_CSS};
    font-size: 10pt;
    font-weight: 700;
    letter-spacing: 0.04em;
    text-transform: uppercase;
    margin-bottom: 12px;
}}
.prism-framework-row {{
    display: flex;
    flex-wrap: wrap;
    align-items: stretch;
    gap: 8px;
    justify-content: center;
}}
.prism-framework-box {{
    background: {_BRAND_CARD};
    border: 1px solid {_BRAND_BORDER};
    border-radius: 6px;
    padding: 10px 12px;
    flex: 1 1 140px;
    max-width: 220px;
    min-width: 120px;
    text-align: center;
    box-shadow: 0 1px 3px rgba(13,43,94,0.05);
}}
.prism-framework-box.wide {{
    flex: 2 1 260px;
    max-width: 340px;
}}
.prism-framework-box.dashed {{
    border-style: dashed;
    background: rgba(255,255,255,0.65);
}}
.prism-framework-box strong {{
    display: block;
    color: {_BRAND_NAVY};
    font-family: {_FONT_CSS};
    font-size: 10pt;
    font-weight: 600;
    line-height: 1.3;
    margin-bottom: 4px;
}}
.prism-framework-box span.sub {{
    display: block;
    color: {_BRAND_SLATE};
    font-family: {_FONT_CSS};
    font-size: 8.5pt;
    line-height: 1.45;
}}
.prism-framework-arrow {{
    display: flex;
    align-items: center;
    justify-content: center;
    color: {_BRAND_MUTED};
    font-size: 14pt;
    font-weight: 700;
    min-width: 20px;
}}
.prism-framework-flow {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: center;
    gap: 6px;
    margin-bottom: 10px;
}}
.prism-framework-side {{
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    justify-content: center;
    margin-top: 8px;
    padding-top: 10px;
    border-top: 1px dashed rgba(13,43,94,0.15);
}}
.prism-step-row {{
    display: flex;
    align-items: center;
    gap: 10px;
    margin: 3px 0;
    padding: 2px 0;
}}
.prism-step-row.current {{
    background: #E8EEF7;
    border-radius: 6px;
    border-left: 3px solid {_BRAND_NAVY};
    padding: 6px 10px;
    margin: 2px 0;
}}
.prism-step-check {{
    flex-shrink: 0;
    width: 18px;
    height: 18px;
    border-radius: 4px;
    border: 2px solid #CBD5E0;
    box-sizing: border-box;
    display: inline-flex;
    align-items: center;
    justify-content: center;
}}
.prism-step-check.done {{
    background: #22C55E;
    border-color: #16A34A;
    color: #FFFFFF;
    font-size: 13px;
    font-weight: 700;
    line-height: 1;
}}
.prism-step-check.current {{
    border-color: {_BRAND_NAVY};
    background: #FFFFFF;
    box-shadow: inset 0 0 0 2px {_BRAND_NAVY};
}}
.prism-step-check.pending {{
    background: #FFFFFF;
    border-color: #CBD5E0;
}}
.prism-step-label {{
    font-size: 10pt;
    line-height: 1.3;
    font-family: {_FONT_CSS};
}}
.prism-step-label.done {{
    color: #1A202C;
}}
.prism-step-label.current {{
    color: {_BRAND_NAVY};
    font-weight: 600;
}}
.prism-step-label.pending {{
    color: #9CA3AF;
}}
.prism-section-head {{
    border-bottom: 1px solid {_BRAND_BORDER};
    padding-bottom: 4px;
    margin-bottom: 6px !important;
}}

/* ── Branded progress indicator (sidebar) ── */
.prism-progress-wrap {{
    margin: 4px 0 12px 0;
}}
.prism-progress-label {{
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    font-family: {_FONT_CSS};
    font-size: 10pt;
    font-weight: 600;
    color: {_BRAND_NAVY};
    margin-bottom: 6px;
    letter-spacing: 0.02em;
}}
.prism-progress-pct {{
    font-size: 13pt;
    font-weight: 700;
    color: {_BRAND_NAVY};
}}
.prism-progress-track {{
    height: 8px;
    background: {_BRAND_BORDER};
    border-radius: 999px;
    overflow: hidden;
}}
.prism-progress-fill {{
    height: 100%;
    background: linear-gradient(90deg, {_BRAND_NAVY} 0%, {_BRAND_ACCENT} 100%);
    border-radius: 999px;
    transition: width 0.3s ease;
}}
.prism-progress-caption {{
    font-family: {_FONT_CSS};
    font-size: 9pt;
    color: {_BRAND_MUTED};
    margin: 6px 0 0 0;
}}

/* ── Secondary buttons & download ── */
.stButton > button:not([kind="primary"]),
.stDownloadButton > button {{
    background: {_BRAND_CARD} !important;
    color: {_BRAND_NAVY} !important;
    border: 1px solid {_BRAND_BORDER} !important;
}}
.stButton > button:not([kind="primary"]):hover,
.stDownloadButton > button:hover {{
    background: #E8EEF7 !important;
    border-color: {_BRAND_NAVY} !important;
}}
[data-testid="stSidebar"] .stButton > button[kind="primary"] {{
    background: {_BRAND_NAVY} !important;
}}

/* ── Inputs, selects, radios — brand focus ring ── */
[data-baseweb="input"] input:focus,
[data-baseweb="select"]:focus-within,
[data-baseweb="textarea"]:focus {{
    border-color: {_BRAND_NAVY} !important;
    box-shadow: 0 0 0 1px {_BRAND_NAVY} !important;
}}
/* ── Help icons (?) beside widget labels — must stay outline, not filled ── */
.stCheckbox [data-testid="stWidgetLabel"] svg,
.stRadio [data-testid="stWidgetLabel"] svg,
[data-testid="stWidgetLabel"] svg,
[data-testid="stTooltipIcon"] svg,
[data-testid="stTooltipHoverTarget"] svg {{
    fill: none !important;
    stroke: {_BRAND_MUTED} !important;
    color: {_BRAND_MUTED} !important;
    width: 1rem !important;
    height: 1rem !important;
}}
[data-testid="stTooltipIcon"]:hover svg,
[data-testid="stTooltipHoverTarget"]:hover svg,
.stCheckbox [data-testid="stWidgetLabel"]:hover svg,
.stRadio [data-testid="stWidgetLabel"]:hover svg {{
    stroke: {_BRAND_NAVY} !important;
    color: {_BRAND_NAVY} !important;
}}

/* ── Tooltip help icon containers ── */
[data-testid="stTooltipIcon"],
[data-testid="stTooltipHoverTarget"] {{
    color: {_BRAND_MUTED} !important;
    line-height: 1 !important;
}}
[data-testid="stTooltipIcon"]:hover,
[data-testid="stTooltipHoverTarget"]:hover {{
    color: {_BRAND_NAVY} !important;
}}
.stTooltipContent {{
    background: {_BRAND_NAVY} !important;
    color: #FFFFFF !important;
    font-size: 10pt !important;
    line-height: 1.5 !important;
    border-radius: 6px !important;
    max-width: 320px !important;
}}

/* ── Tabs & expanders — brand accent ── */
[data-baseweb="tab"] {{
    color: {_BRAND_SLATE} !important;
}}
[data-baseweb="tab"][aria-selected="true"] {{
    color: {_BRAND_NAVY} !important;
    border-bottom-color: {_BRAND_NAVY} !important;
}}
[data-testid="stExpander"] {{
    border: 1px solid {_BRAND_BORDER} !important;
    border-radius: 8px !important;
    background: {_BRAND_CARD} !important;
}}

/* ── Scrollable tables on narrow screens ── */
[data-testid="stDataFrame"],
[data-testid="stDataEditor"],
[data-testid="stTable"] {{
    overflow-x: auto !important;
}}

/* ── Mobile-responsive layout ── */
@media (max-width: 768px) {{
    .block-container {{
        padding: 1rem 0.75rem 2rem !important;
        max-width: 100% !important;
    }}
    .prism-hero {{
        padding: 24px 18px !important;
        border-radius: 8px !important;
    }}
    .prism-hero h1 {{
        font-size: 1.5rem !important;
    }}
    .prism-about-panel {{
        padding: 18px 16px !important;
    }}
    .prism-framework-row {{
        flex-direction: column !important;
        align-items: stretch !important;
    }}
    .prism-framework-box,
    .prism-framework-box.wide {{
        flex: 1 1 100% !important;
        min-width: 100% !important;
        max-width: 100% !important;
    }}
    .prism-framework-arrow {{
        transform: rotate(90deg);
        margin: 4px auto !important;
    }}
    .prism-framework-side {{
        flex-direction: column !important;
    }}
    [data-testid="column"] {{
        flex: 1 1 100% !important;
        min-width: 0 !important;
        width: 100% !important;
    }}
    [data-testid="stHorizontalBlock"] {{
        flex-wrap: wrap !important;
        gap: 0.5rem !important;
    }}
    .stButton > button,
    .stDownloadButton > button {{
        width: 100% !important;
    }}
    [data-testid="stSidebar"] {{
        min-width: 280px !important;
    }}
    .prism-progress-pct {{
        font-size: 12pt !important;
    }}
}}

@media (max-width: 480px) {{
    .prism-dimension-pill {{
        display: block !important;
        margin: 4px 0 !important;
        text-align: center;
    }}
    .prism-card {{
        margin-bottom: 12px;
    }}
}}

/* ── Divider ── */
hr {{
    border-color: #DCE3EF !important;
}}
</style>
""", unsafe_allow_html=True)



MPL_STYLE = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Inter", "Segoe UI", "Arial", "DejaVu Sans"],
    "axes.titlecolor": "#0D2B5E",
    "axes.labelcolor": "#0D2B5E",
    "xtick.color": "#0D2B5E",
    "ytick.color": "#0D2B5E",
    "axes.edgecolor": "#0D2B5E",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
}

def apply_mpl_style():
    plt.rcParams.update(MPL_STYLE)

apply_mpl_style()

def mpl_show(fig, alt="chart"):
    """Display a matplotlib figure and close it.

    The PNG is embedded in the page as a base64 data URI instead of using
    st.pyplot, which serves the picture as a separate /media file that the
    browser must fetch afterwards; on Streamlit Cloud those fetches can fail
    and leave a broken-image icon. Same save options as st.pyplot."""
    apply_mpl_style()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    alt_txt = str(alt).replace("&", "&amp;").replace('"', "&quot;").replace("<", "&lt;")
    st.markdown(
        f'<img src="data:image/png;base64,{b64}" alt="{alt_txt}" '
        f'style="width:100%;height:auto;display:block;">',
        unsafe_allow_html=True,
    )


CAT_SHORT = {
    "env": "E",
    "eco": "C",
    "soc": "S",
    "qua": "Q",
    "pro": "P",
}

_IND_SHORT = {
    # Environmental
    "cumulative energy demand": "CED",
    "co2 emissions":            "CO₂",
    "co₂ emissions":            "CO₂",
    "water consumption":        "Water",
    # Economic
    "material cost":            "Mat. cost",
    "machine cost":             "Mach. cost",
    "labour cost":              "Labour",
    "consumables cost":         "Consumab.",
    "energy cost":              "Energy",
    # Social
    "recordable injury rate":   "Injury",
    "job satisfaction":         "Job sat.",
    "average operator wage":    "Wage",
    # Quality
    "tensile strength":         "Tensile",
    "yield strength":           "Yield",
    "elongation":               "Elongation",
    "surface roughness":        "Roughness",
    "hardness":                 "Hardness",
    # Productivity
    "production time":          "Prod. time",
    "material utilisation":     "Mat. util.",
    "material utilization":     "Mat. util.",
    "build rate":               "Build rate",
    "deposition rate":          "Dep. rate",
}


def short_name(full):
    """Short indicator label for chart annotations."""
    return _IND_SHORT.get(full.lower().strip(), full[:10])


# Abbreviations used in the MEREC weights figure (Step 8)
_IND_ABBR = {
    "cumulative energy demand":  "CED",
    "co2 emissions":             "CO₂",
    "co₂ emissions":             "CO₂",
    "water consumption":         "WC",
    "material cost":             "MatC",
    "machine cost":              "MacC",
    "labour cost":               "LC",
    "consumables cost":          "CC",
    "recordable injury rate":    "RIR",
    "job satisfaction":          "JS",
    "tensile strength":          "UTS",
    "yield strength":            "YS",
    "% elongation":              "EL",
    "elongation":                "EL",
    "total production time":     "TPT",
    "material utilisation rate": "MUR",
    "material utilization rate": "MUR",
}


def ind_abbr(full):
    """Indicator abbreviation: known ones from _IND_ABBR, otherwise word initials."""
    key = full.lower().strip()
    if key in _IND_ABBR:
        return _IND_ABBR[key]
    words = [w for w in "".join(ch if ch.isalnum() else " " for ch in full).split() if w]
    initials = "".join(w[0].upper() for w in words)
    return (initials or full[:4])[:5]


def proc_short_labels(names):
    """Generate short labels for alternatives to avoid x-axis overlap."""
    shorts = []
    used = set()
    for name in names:
        words = name.strip().split()
        # Try first letters of each word
        abbr = "".join(w[0].upper() for w in words if w)
        if abbr in used or len(abbr) == 0:
            abbr = name[:4].strip()
        if abbr in used:
            abbr = name[:6].strip()
        used.add(abbr)
        shorts.append(abbr)
    return shorts


PROC_COLORS = ["#2563EB", "#16A34A", "#EA580C", "#9333EA", "#0891B2",
               "#CA8A04", "#DB2777", "#4F46E5", "#65A30D", "#DC2626"]

CATEGORY_ORDER = ["env", "eco", "soc", "qua", "pro"]

CATS = {
    "env": {
        "label": "Environmental", "color": "#0F6E56", "bg": "#E1F5EE",
        "indicators": ["Cumulative energy demand", "CO₂ emissions", "Water consumption"],
        "default_units": ["MJ", "kg CO₂-eq", "L"],
        "unit_options": [
            ["MJ", "GJ", "kWh", "MJ/kg"],
            ["kg CO₂-eq", "t CO₂-eq", "g CO₂-eq"],
            ["L", "m³", "mL", "kg"],
        ],
        "benefit": [False, False, False],
    },
    "eco": {
        "label": "Economic", "color": "#185FA5", "bg": "#E6F1FB",
        "indicators": ["Material cost", "Machine cost", "Labour cost", "Consumables cost"],
        "default_units": ["GBP/part", "GBP/part", "GBP/part", "GBP/part"],
        "unit_options": [
            ["GBP/part", "USD/part", "EUR/part", "GBP/kg", "USD/kg"],
            ["GBP/part", "USD/part", "EUR/part", "GBP/hr", "USD/hr"],
            ["GBP/part", "USD/part", "EUR/part", "GBP/hr", "USD/hr"],
            ["GBP/part", "USD/part", "EUR/part"],
        ],
        "benefit": [False, False, False, False],
    },
    "soc": {
        "label": "Social", "color": "#534AB7", "bg": "#EEEDFE",
        "indicators": ["Recordable injury rate", "Job satisfaction"],
        "default_units": ["per 100 workers", "GBP/year"],
        "unit_options": [
            ["per 100 workers", "per 200,000 h", "TRIR"],
            ["GBP/year", "USD/year", "EUR/year", "score (1-10)", "score (1-5)"],
        ],
        "benefit": [False, True],
    },
    "qua": {
        "label": "Quality", "color": "#854F0B", "bg": "#FAEEDA",
        "indicators": ["Tensile strength", "Yield strength", "% elongation"],
        "default_units": ["MPa", "MPa", "%"],
        "unit_options": [
            ["MPa", "GPa", "ksi", "N/mm²"],
            ["MPa", "GPa", "ksi", "N/mm²"],
            ["%", "ratio"],
        ],
        "benefit": [True, True, True],
    },
    "pro": {
        "label": "Productivity", "color": "#993C1D", "bg": "#FAECE7",
        "indicators": ["Total production time", "Material utilisation rate"],
        "default_units": ["h", "%"],
        "unit_options": [["h", "min", "days", "s"], ["%", "ratio", "g/g"]],
        "benefit": [False, True],
    },
}

CUSTOM_SENTINEL = "Custom..."


# ============================================================================
# CORE MATH
# ============================================================================

def merec_norm(vals, benefit):
    vals = np.asarray(vals, dtype=float)
    if benefit:
        mn = vals.min()
        return np.where(vals > 0, mn / vals, 0.0)
    else:
        mx = vals.max() or 1.0
        return vals / mx


def n2_norm(vals, benefit):
    vals = np.asarray(vals, dtype=float)
    if benefit:
        s = vals.sum() or 1.0
        return vals / s
    else:
        inv = np.where(vals > 0, 1.0 / vals, 0.0)
        s = inv.sum() or 1.0
        return inv / s


def merec_weights(norm_matrix):
    n_crit, n_alt = norm_matrix.shape
    safe = np.clip(norm_matrix, 1e-15, None)
    abs_ln = np.abs(np.log(safe))
    S = np.log(1 + abs_ln.sum(axis=0) / n_crit)
    E = np.zeros(n_crit)
    for j in range(n_crit):
        mask = np.ones(n_crit, dtype=bool)
        mask[j] = False
        s_prime = np.log(1 + abs_ln[mask, :].sum(axis=0) / n_crit)
        E[j] = np.sum(np.abs(s_prime - S))
    total = E.sum()
    # No variation across alternatives: no indicator is more informative, so weight equally.
    return E / total if total > 1e-12 else np.full(n_crit, 1.0 / n_crit)


def entropy_weights(mat):
    k, n = mat.shape
    E = np.zeros(k)
    for j in range(k):
        row = mat[j]
        s = row.sum() or 1.0
        p = row / s
        with np.errstate(divide="ignore", invalid="ignore"):
            term = np.where(p > 0, p * np.log(p), 0.0)
        e = -term.sum() / (np.log(n) or 1.0)
        E[j] = min(max(e, 0.0), 1.0)
    d = 1 - E
    total = d.sum()
    return d / total if total > 1e-12 else np.full(k, 1.0 / k)


def critic_weights(mat):
    k, n = mat.shape
    rescaled = np.zeros_like(mat)
    for j in range(k):
        row = mat[j]
        mx, mn = row.max(), row.min()
        rng = (mx - mn) or 1.0
        rescaled[j] = (row - mn) / rng
    means = rescaled.mean(axis=1)
    stds = rescaled.std(axis=1, ddof=0)
    corr = np.ones((k, k))
    for a in range(k):
        for b in range(k):
            if a == b:
                continue
            da = rescaled[a] - means[a]
            db = rescaled[b] - means[b]
            num = np.sum(da * db)
            den = np.sqrt(np.sum(da ** 2) * np.sum(db ** 2)) or 1.0
            corr[a, b] = num / den
    C = np.array([stds[j] * np.sum(1 - corr[j, :]) for j in range(k)])
    total = C.sum()
    # A single category (no conflict to measure) or no spread: weight equally.
    return C / total if total > 1e-12 else np.full(k, 1.0 / k)


def cilos_weights(mat):
    """
    CILOS (Criteria Impact LOSs) objective weights (Zavadskas & Podvezko, 2016).
    mat: categories (criteria) x alternatives, all benefit-type scores.

      1. Normalise each criterion by its maximum: r_ij = x_ij / max_i x_ij.
      2. For each criterion j take its best alternative k_j and compute the relative
         loss in every criterion i: a_ij = (max r_i - r_i,k_j) / max r_i.
      3. Build the weight-system matrix F: f_ij = a_ij (i != j),
         f_ii = -sum_{j != i} a_ji.
      4. Solve F q = 0 with sum(q) = 1; q are the CILOS weights.
    """
    mat = np.asarray(mat, dtype=float)
    k, n = mat.shape
    if k < 2:
        return np.ones(k)
    R = np.ones_like(mat)
    for j in range(k):
        mx = mat[j].max()
        if mx > 0:
            R[j] = mat[j] / mx
    best = R.argmax(axis=1)
    A = np.zeros((k, k))
    for j in range(k):
        for i in range(k):
            if i != j:
                A[i, j] = 1.0 - R[i, best[j]]
    F = A.copy()
    for i in range(k):
        F[i, i] = -A[:, i].sum()
    M = np.vstack([F, np.ones(k)])
    b = np.zeros(k + 1)
    b[-1] = 1.0
    q = np.linalg.lstsq(M, b, rcond=None)[0]
    q = np.clip(q, 0.0, None)
    tot = q.sum()
    return q / tot if tot > 1e-12 else np.full(k, 1.0 / k)


GPMC_FLOOR = 1e-9   # numerical lower bound for zero-valued weights inside the power mean


def power_mean_weights(weight_sets, p, floor=GPMC_FLOOR):
    """
    Generalised power mean per category:
        P_j(p) = ( (1/m) * sum_r w_rj^p )^(1/p);  geometric mean when p = 0.
    Computed in log-space for numerical stability; p <= -1e6 -> min, p >= 1e6 -> max.
    Zero-valued weights are raised to `floor` (needed for p <= 0).
    """
    W = np.maximum(np.asarray(weight_sets, dtype=float), floor)
    m = W.shape[0]
    if p <= -1e6:
        return W.min(axis=0)
    if p >= 1e6:
        return W.max(axis=0)
    if abs(p) < 1e-9:
        return np.exp(np.mean(np.log(W), axis=0))
    logW = np.log(W)
    return np.exp((logsumexp(p * logW, axis=0) - np.log(m)) / p)


GPM_CASES = [
    (-1e6, "p = −∞ (Min)"),
    (-1.0, "p = −1 (Harmonic)"),
    (0.0,  "p = 0 (Geometric)"),
    (1.0,  "p = 1 (Arithmetic)"),
    (1e6,  "p = +∞ (Max)"),
]
GPM_DEFAULT_LABEL = "p = 1 (Arithmetic)"


def selected_weight_sets(mat, weight_methods):
    """Weight vectors (Entropy, CRITIC, CILOS) for the selected weighting methods."""
    sets = []
    if "entropy" in weight_methods: sets.append(entropy_weights(mat))
    if "critic"  in weight_methods: sets.append(critic_weights(mat))
    if "cilos"   in weight_methods: sets.append(cilos_weights(mat))
    return sets


def gpm_consolidate(weight_sets, p):
    """Generalised Power Mean Consolidation with exponent p, normalised to sum to 1."""
    P = power_mean_weights(weight_sets, p)
    tot = P.sum()
    return P / tot if tot > 1e-12 else np.full(len(P), 1.0 / len(P))


def gpm_case_weights(weight_sets):
    """GPM at the reference configuration p* (when available) and the standard cases
    p = -inf, -1, 0, 1, +inf: list of (label, weights)."""
    return [(label, gpm_consolidate(weight_sets, p)) for p, label in gpm_cases_for(weight_sets)]


# ── GPMC configuration selection: reference p* by minimum mean Hellinger distance ──
REF_LABEL = "p* (Reference — min. mean Hellinger)"
GPMC_SEARCH_LEVELS = [(10.0, 0.1), (50.0, 0.05), (100.0, 0.01)]   # (half-width L, grid step)
GPMC_FLOOR_CHECKS = [1e-6, 1e-12]


def _unit_vectors(weight_sets):
    """Original weight vectors (zeros kept), clipped at 0 and normalised to sum to 1."""
    W = np.clip(np.asarray(weight_sets, dtype=float), 0.0, None)
    s = W.sum(axis=1, keepdims=True)
    s[s <= 0] = 1.0
    return W / s


def gpmc_D_curve(weight_sets, p_values, floor=GPMC_FLOOR):
    """
    Mean Hellinger distance D(p) (Eq. 5.52) between the normalised GPMC vector W(p) and
    each individual weight vector w_k, for every p in p_values (vectorised).
        H_k(p) = sqrt( 0.5 * sum_c ( sqrt(W_c(p)) - sqrt(w_kc) )^2 )      (Eq. 5.50)
    p <= -1e6 / >= 1e6 are the min / max limits. Returns (D[P], H[P, K]).
    """
    ref = _unit_vectors(weight_sets)                          # K x C, zeros retained
    logW = np.log(np.maximum(np.asarray(weight_sets, dtype=float), floor))
    K = logW.shape[0]
    p = np.atleast_1d(np.asarray(p_values, dtype=float))
    P = np.empty((len(p), logW.shape[1]))
    lo, hi = p <= -1e6, p >= 1e6
    zero = (np.abs(p) < 1e-9) & ~lo & ~hi
    gen = ~(lo | hi | zero)
    if lo.any():   P[lo] = logW.min(axis=0)
    if hi.any():   P[hi] = logW.max(axis=0)
    if zero.any(): P[zero] = logW.mean(axis=0)
    if gen.any():
        pg = p[gen][:, None, None]
        P[gen] = (logsumexp(pg * logW[None], axis=1) - np.log(K)) / pg[:, :, 0]
    P = np.exp(P - P.max(axis=1, keepdims=True))              # rescale before normalising
    Wp = P / P.sum(axis=1, keepdims=True)                     # P x C
    H = np.sqrt(0.5 * ((np.sqrt(Wp)[:, None, :] - np.sqrt(ref)[None]) ** 2).sum(axis=2))
    return H.mean(axis=1), H


def _gpmc_search(weight_sets, floor, levels=GPMC_SEARCH_LEVELS):
    """Grid search + bounded Brent refinement over progressively wider / finer grids."""
    from scipy.optimize import minimize_scalar
    f = lambda q: float(gpmc_D_curve(weight_sets, [q], floor)[0][0])
    rows = []
    for L, step in levels:
        grid = np.round(np.arange(-L, L + step / 2, step), 10)
        D, _ = gpmc_D_curve(weight_sets, grid, floor)
        i = int(np.argmin(D))
        a, b = grid[max(i - 1, 0)], grid[min(i + 1, len(grid) - 1)]
        p_best, d_best = float(grid[i]), float(D[i])
        if b > a:
            res = minimize_scalar(f, bounds=(a, b), method="bounded", options={"xatol": 1e-6})
            if res.success and res.fun < d_best:
                p_best, d_best = float(res.x), float(res.fun)
        rows.append({"interval": f"[−{L:g}, {L:g}]", "step": step, "floor": floor,
                     "p": p_best, "D": d_best, "boundary": abs(abs(p_best) - L) < step})
    return rows


@st.cache_data(show_spinner=False, max_entries=64)
def _select_gpmc_p_cached(key):
    weight_sets = np.array(key, dtype=float)
    d_lim, _ = gpmc_D_curve(weight_sets, [-1e6, 1e6])
    levels = _gpmc_search(weight_sets, GPMC_FLOOR)
    fin = levels[-1]
    cands = [(fin["p"], fin["D"]), (-1e6, float(d_lim[0])), (1e6, float(d_lim[1]))]
    d_min = min(d for _, d in cands)
    # lowest mean Hellinger distance; ties (within 1e-12) go to the finite value
    p_star, D_star = next((p, d) for p, d in cands if d <= d_min + 1e-12)
    curve_p = np.unique(np.concatenate([
        np.round(np.arange(-10, 10.0001, 0.02), 6), [-100, -50, -30, -20, -15, 15, 20, 30, 50, 100]]))
    curve_D, _ = gpmc_D_curve(weight_sets, curve_p)
    degenerate = float(np.ptp(curve_D)) < 1e-12 and abs(float(np.ptp(d_lim))) < 1e-12
    if degenerate:
        p_star, D_star = 1.0, float(gpmc_D_curve(weight_sets, [1.0])[0][0])
    floor_rows = []
    for fl in GPMC_FLOOR_CHECKS:
        r = _gpmc_search(weight_sets, fl, levels=GPMC_SEARCH_LEVELS[-1:])[0]
        dl, _ = gpmc_D_curve(weight_sets, [-1e6, 1e6], fl)
        c = [(r["p"], r["D"]), (-1e6, float(dl[0])), (1e6, float(dl[1]))]
        dm = min(d for _, d in c)
        r["p"], r["D"] = next((p, d) for p, d in c if d <= dm + 1e-12)
        floor_rows.append(r)
    case_p = [p for p, _ in GPM_CASES]
    case_D, case_H = gpmc_D_curve(weight_sets, case_p)
    _, H_star = gpmc_D_curve(weight_sets, [p_star])
    return {
        "p_star": float(p_star), "D_star": float(D_star), "H_star": H_star[0].tolist(),
        "W_star": gpm_consolidate(weight_sets, p_star).tolist(),
        "D_minus_inf": float(d_lim[0]), "D_plus_inf": float(d_lim[1]),
        "levels": levels, "floor_rows": floor_rows, "degenerate": degenerate,
        "curve_p": curve_p.tolist(), "curve_D": curve_D.tolist(),
        "case_D": case_D.tolist(), "case_H": case_H.tolist(),
    }


def select_gpmc_p(weight_sets):
    """Reference GPMC configuration p* = argmin_p D(p) (Eq. 5.53) and W* (Eq. 5.55).
    Returns None when fewer than two weight vectors are given."""
    if weight_sets is None or len(weight_sets) < 2:
        return None
    key = tuple(tuple(round(float(v), 12) for v in w) for w in weight_sets)
    return _select_gpmc_p_cached(key)


def gpm_cases_for(weight_sets):
    """(p, label) consolidation options: the reference p* first (when >= 2 weight vectors),
    then the five conventional configurations."""
    ref = select_gpmc_p(weight_sets)
    return ([(ref["p_star"], REF_LABEL)] if ref else []) + list(GPM_CASES)


def fmt_p(p):
    """Readable power parameter: ±∞ for the limits, otherwise 3 decimals."""
    if p <= -1e6:
        return "−∞"
    if p >= 1e6:
        return "+∞"
    return f"{p:.3f}".replace("-", "−")


def current_weight_sets():
    """Weight vectors for the selected weighting methods at the Level 3 category scores."""
    ss = st.session_state
    cats = ordered_l3_cats()
    if not cats or "cat_scores" not in ss:
        return []
    mat = np.array([ss.cat_scores[c] for c in cats])
    return selected_weight_sets(mat, ss.get("sel_weight_methods", set()))


def default_gpm_label(options):
    """Default consolidation label: the reference p* when offered, else p = 1."""
    labels = [lab for _, lab in options]
    return REF_LABEL if REF_LABEL in labels else GPM_DEFAULT_LABEL


def _harmonic_mean_weights(weight_sets):
    """Harmonic mean of a list of weight vectors. Returns unnormalised result."""
    k = len(weight_sets[0])
    h = np.zeros(k)
    n = len(weight_sets)
    for i in range(k):
        s_inv = sum(1.0 / max(ws[i], 1e-10) for ws in weight_sets)
        h[i] = n / s_inv if s_inv > 0 else 0.0
    return h


def hrcw_consolidate(w_equal, w_entropy, w_critic):
    """
    Hierarchical Reciprocal Composite Weighting (HRCW).

    Two-level harmonic consolidation grouped by epistemic basis:

      Group A — Prior-based (no data assumption):
          Equal weighting  →  w_prior = w_equal

      Group B — Posterior-based (data-informed):
          Step 1: Consolidate Entropy and CRITIC within Group B
                  w_posterior = Harmonic(w_entropy, w_critic)
          Step 2: Balance prior against posterior
                  w_HRCW = Harmonic(w_prior, w_posterior)
                  then normalise to sum = 1

    Reference: Novel contribution — see PRISM methodology chapter.
    """
    # Step 1 — within-group consolidation of posterior methods
    w_posterior_raw = _harmonic_mean_weights([w_entropy, w_critic])
    total_post = w_posterior_raw.sum()
    w_posterior = w_posterior_raw / total_post if total_post > 1e-10         else np.full(len(w_equal), 1.0 / len(w_equal))

    # Step 2 — cross-group consolidation: prior vs posterior
    w_hrcw_raw = _harmonic_mean_weights([w_equal, w_posterior])
    total_hrcw = w_hrcw_raw.sum()
    if total_hrcw < 1e-10:
        return np.full(len(w_equal), 1.0 / len(w_equal))
    return w_hrcw_raw / total_hrcw


def rank_with_ties(values, ascending, eps=1e-6):
    n = len(values)
    order = np.argsort(values if ascending else -values, kind="stable")
    ranks = np.zeros(n, dtype=int)
    cur_rank = 1
    for pos in range(n):
        if pos > 0:
            prev_val = values[order[pos - 1]]
            cur_val = values[order[pos]]
            if abs(cur_val - prev_val) > eps:
                cur_rank = pos + 1
        ranks[order[pos]] = cur_rank
    return ranks


def topsis(weighted_mat):
    ideal = weighted_mat.max(axis=1)
    anti = weighted_mat.min(axis=1)
    Dp = np.sqrt(((weighted_mat - ideal[:, None]) ** 2).sum(axis=0))
    Dm = np.sqrt(((weighted_mat - anti[:, None]) ** 2).sum(axis=0))
    with np.errstate(divide="ignore", invalid="ignore"):
        C = np.where((Dp + Dm) > 0, Dm / (Dp + Dm), 0.0)
    return rank_with_ties(C, ascending=False)


def vikor(weighted_mat, weights, v=0.5):
    f_star = weighted_mat.max(axis=1)
    f_minus = weighted_mat.min(axis=1)
    denom = np.where((f_star - f_minus) != 0, f_star - f_minus, 1.0)
    S = np.sum(weights[:, None] * (f_star[:, None] - weighted_mat) / denom[:, None], axis=0)
    R = np.max(weights[:, None] * (f_star[:, None] - weighted_mat) / denom[:, None], axis=0)
    Sm, Sx = S.min(), S.max() or 1.0
    Rm, Rx = R.min(), R.max() or 1.0
    Q = v * (S - Sm) / ((Sx - Sm) or 1.0) + (1 - v) * (R - Rm) / ((Rx - Rm) or 1.0)
    return rank_with_ties(Q, ascending=True)


# ELECTRE II concordance (c1 > c2 > c3) and discordance (d1 > d2) thresholds:
# the default five-threshold configuration of Scikit-Criteria's ELECTRE II.
ELECTRE_II_THRESHOLDS = {"c1": 0.65, "c2": 0.50, "c3": 0.35, "d1": 0.65, "d2": 0.35}
ELECTRE_II_THRESHOLD_INFO = [
    ("c1", "High concordance threshold"),
    ("c2", "Intermediate concordance threshold"),
    ("c3", "Low concordance threshold"),
    ("d1", "Less restrictive discordance threshold"),
    ("d2", "More restrictive discordance threshold"),
]


def _electre2_ranker(outrank_s, outrank_w, invert):
    """Distillation of the strong/weak outranking graphs into ranking classes
    (same procedure as Scikit-Criteria's ``_electre2_ranker``).

    Each pass takes the alternatives that are neither strongly nor weakly
    outranked by any remaining alternative, gives them the current class, and
    removes them. If no such alternative exists (a cycle), every remaining
    alternative shares the current class. With ``invert`` the classes are
    flipped so that 1 is always the best class."""
    n = outrank_s.shape[0]
    ranking = np.zeros(n, dtype=int)
    s, w = outrank_s.copy(), outrank_w.copy()
    remaining = np.arange(n)
    pos = 1
    while len(remaining):
        kernel = ~s.any(axis=0) & ~w.any(axis=0)
        if not kernel.any():
            ranking[remaining] = pos
            break
        ranking[remaining[kernel]] = pos
        keep = ~kernel
        s, w = s[keep][:, keep], w[keep][:, keep]
        remaining = remaining[keep]
        pos += 1
    if invert:
        ranking = ranking.max() + 1 - ranking
    return ranking


def electre_ii(weighted_mat, weights, c1=None, c2=None, c3=None, d1=None, d2=None,
               return_details=False):
    """
    ELECTRE II with three concordance and two discordance thresholds.

    Step 1  Vector normalisation of the category score matrix:
            v_ic = CS_ic / sqrt(sum_j CS_jc^2). ``weighted_mat`` holds CS_ic * w_c,
            and vector normalisation removes the constant factor w_c, so the
            normalised matrix is the same as for the unweighted scores.
            Criterion importance w_c = consolidated (GPMC) category weight.
    Step 2  Concordance set J+_ij = {c : v_ic >= v_jc}, discordance set J-_ij = {c : v_ic < v_jc}.
    Step 3  Concordance index C_ij = sum of w_c over J+_ij.
    Step 4  Discordance index D_ij = max_c max(0, v_jc - v_ic) / L,
            L = max_c [max_i v_ic - min_i v_ic].
    Step 5  Strong outranking:  C_ij > C_ji and [(C_ij >= c1 and D_ij <= d1) or (C_ij >= c2 and D_ij <= d2)]
            Weak outranking:    C_ij > C_ji and C_ij >= c3 and D_ij <= d1 and not strong.
    Step 6  Descending and ascending distillation into ranking vectors r_des, r_asc
            (both expressed best-to-worst).
    Step 7  E_i = (r_des_i + r_asc_i) / 2; alternatives ranked in ascending order of E_i,
            equal E_i sharing a position.

    Follows the ELECTRE II implementation in Scikit-Criteria (electre2_gomez2004tomada).
    ``weighted_mat`` has shape (n_categories, n_alternatives). Returns the rank of each
    alternative (1 = best), or a dict of all intermediate results if ``return_details``.
    """
    t = ELECTRE_II_THRESHOLDS
    c1 = t["c1"] if c1 is None else c1
    c2 = t["c2"] if c2 is None else c2
    c3 = t["c3"] if c3 is None else c3
    d1 = t["d1"] if d1 is None else d1
    d2 = t["d2"] if d2 is None else d2

    wm = np.asarray(weighted_mat, dtype=float)
    n_crit, n_alt = wm.shape
    w = np.asarray(weights, dtype=float)
    w = w / w.sum() if w.sum() > 1e-12 else np.full(n_crit, 1.0 / n_crit)

    # Step 1 — vector normalisation (rows = categories, columns = alternatives)
    norms = np.sqrt((wm ** 2).sum(axis=1))
    v = np.divide(wm, norms[:, None], out=np.zeros_like(wm), where=norms[:, None] > 1e-12)
    A = v.T  # alternatives x categories

    # Steps 2-3 — concordance matrix
    ge = A[:, None, :] >= A[None, :, :]          # [i, j, c] : v_ic >= v_jc
    C = (ge * w[None, None, :]).sum(axis=2)

    # Step 4 — discordance matrix
    L = float((A.max(axis=0) - A.min(axis=0)).max()) if n_alt else 0.0
    gap = np.maximum(A[None, :, :] - A[:, None, :], 0.0).max(axis=2)  # [i, j] max_c (v_jc - v_ic)+
    D = gap / L if L > 1e-12 else np.zeros_like(gap)

    # Step 5 — strong and weak outranking relations
    off = ~np.eye(n_alt, dtype=bool)
    cor = (C > C.T) & off
    Ss = cor & (((C >= c1) & (D <= d1)) | ((C >= c2) & (D <= d2)))
    Sw = cor & (C >= c3) & (D <= d1) & ~Ss

    # Step 6 — descending and ascending rankings
    r_des = _electre2_ranker(Ss, Sw, invert=False)
    r_asc = _electre2_ranker(Ss.T, Sw.T, invert=True)

    # Step 7 — final ranking (dense ranks: equal E_i share a position)
    E = (r_des + r_asc) / 2.0
    uniq = np.unique(E)
    rank = (np.searchsorted(uniq, E) + 1).astype(int)

    if not return_details:
        return rank
    C_out, D_out = C.astype(float), D.astype(float)
    np.fill_diagonal(C_out, np.nan)
    np.fill_diagonal(D_out, np.nan)
    return {
        "v": v, "w": w, "C": C_out, "D": D_out, "L": L,
        "Ss": Ss.astype(int), "Sw": Sw.astype(int),
        "r_des": r_des, "r_asc": r_asc, "E": E, "rank": rank,
        "thresholds": {"c1": c1, "c2": c2, "c3": c3, "d1": d1, "d2": d2},
    }


def electre_ii_detail_tables(det, alt_names, cat_labels, dp=4):
    """Intermediate ELECTRE II results as a list of (title, DataFrame), in step order.
    Pairwise matrices are indexed by alternative a_i (rows) versus a_j (columns)."""
    alt_names = [str(n) for n in alt_names]
    descr = dict(ELECTRE_II_THRESHOLD_INFO)
    thr = pd.DataFrame(
        [{"Threshold": k, "Description": descr[k], "Value": det["thresholds"][k]}
         for k, _ in ELECTRE_II_THRESHOLD_INFO])
    wts = pd.DataFrame({"Category": cat_labels, "Weight w_c": np.round(det["w"], dp)})
    v = pd.DataFrame(np.round(det["v"].T, dp), index=alt_names, columns=cat_labels)

    def _pair(mat, is_int=False):
        # Diagonal (a_i vs itself) is left blank: NaN / <NA>.
        df = pd.DataFrame(mat, index=alt_names, columns=alt_names)
        diag = np.eye(len(alt_names), dtype=bool)
        if is_int:
            return df.astype("Int64").mask(diag)
        return df.astype(float).round(dp)

    final = pd.DataFrame({
        "Descending rank r_des": det["r_des"],
        "Ascending rank r_asc": det["r_asc"],
        "E_i = (r_des + r_asc) / 2": det["E"],
        "ELECTRE II rank": det["rank"],
    }, index=alt_names)
    for df in (v, final):
        df.index.name = "Alternative"
    return [
        ("Thresholds", thr),
        ("Step 1 — Category weights (GPMC)", wts),
        ("Step 1 — Vector-normalised category scores v_ic", v),
        ("Step 3 — Concordance matrix C_ij", _pair(det["C"])),
        (f"Step 4 — Discordance matrix D_ij (L = {det['L']:.{dp}f})", _pair(det["D"])),
        ("Step 5 — Strong outranking S^s_ij (1 = a_i strongly outranks a_j)", _pair(det["Ss"], True)),
        ("Step 5 — Weak outranking S^w_ij (1 = a_i weakly outranks a_j)", _pair(det["Sw"], True)),
        ("Steps 6–7 — Descending, ascending and final ranking", final),
    ]


def multimoora(weighted_mat):
    RS = weighted_mat.sum(axis=0)
    ref = weighted_mat.max(axis=1)
    RP = np.max(np.abs(ref[:, None] - weighted_mat), axis=0)
    FMF = np.prod(np.maximum(weighted_mat, 1e-9), axis=0)
    rs_rank = rank_with_ties(RS, ascending=False)
    rp_rank = rank_with_ties(RP, ascending=True)
    fmf_rank = rank_with_ties(FMF, ascending=False)
    combined = rs_rank + rp_rank + fmf_rank
    return rank_with_ties(combined.astype(float), ascending=True)


def waspas(weighted_mat, lam=0.5):
    # weighted_mat shape: (n_crit, n_alt) — already normalised x weights
    # WSM = sum of weighted normalised values (already in weighted_mat)
    WSM = weighted_mat.sum(axis=0)
    # WPM = product of (normalised_value ^ weight) per criterion
    # Since weighted_mat[j,i] = norm[j,i] * w[j], and we need norm[j,i]^w[j],
    # we use exp(w[j] * log(norm[j,i])) = exp(log(weighted_mat[j,i] / w[j] + 1e-12) * w[j])
    # Simpler: WPM = prod(weighted_mat^1) is wrong; use log space
    # Actually for WASPAS with pre-weighted matrix: WSM is correct already
    # WPM needs raw norm values — approximate via: norm = weighted_mat / weights (row-wise)
    # We pass weights separately via the lambda in MCDM_FUNCS
    Q = WSM  # fallback to WSM only if weights unavailable
    return rank_with_ties(Q, ascending=False)


def waspas_full(weighted_mat, weights, lam=0.5):
    """Correct WASPAS: recovers normalised matrix from weighted_mat and weights."""
    wm = np.asarray(weighted_mat, dtype=float)
    w = np.asarray(weights, dtype=float)
    # Recover normalised matrix: norm[j,i] = wm[j,i] / w[j]
    norm = np.where(w[:, None] > 1e-12, wm / w[:, None], 0.0)
    # WSM = sum of weighted normalised values (= wm.sum(axis=0))
    WSM = wm.sum(axis=0)
    # WPM = product of norm[j,i]^w[j]
    WPM = np.prod(np.maximum(norm, 1e-9) ** w[:, None], axis=0)
    Q = lam * WSM + (1 - lam) * WPM
    return rank_with_ties(Q, ascending=False)



MCDM_FUNCS = {
    "topsis": lambda wm, w: topsis(wm),
    "vikor": lambda wm, w: vikor(wm, w),
    "electre": lambda wm, w: electre_ii(wm, w),
    "multimoora": lambda wm, w: multimoora(wm),
    "waspas": lambda wm, w: waspas_full(wm, w),
}
METHOD_LABELS = {
    "topsis": "TOPSIS", "vikor": "VIKOR", "electre": "ELECTRE II",
    "multimoora": "MULTIMOORA", "waspas": "WASPAS",
}
ALL_MCDM_KEYS = ["topsis", "vikor", "electre", "multimoora", "waspas"]
WEIGHT_COMBO_SETS = [
    (("entropy",), "Entropy"),
    (("critic",), "CRITIC"),
    (("cilos",), "CILOS"),
    (("entropy", "critic"), "GPM(En+Cr)"),
    (("entropy", "cilos"), "GPM(En+Ci)"),
    (("critic", "cilos"), "GPM(Cr+Ci)"),
    (("entropy", "critic", "cilos"), "GPM(En+Cr+Ci)"),
]


def calc_psi(method_ranks, methods, p):
    n_alt = len(next(iter(method_ranks.values())))
    psi = np.zeros(n_alt)
    for i in range(n_alt):
        ranks = np.array([method_ranks[m][i] for m in methods], dtype=float)
        r_bar = ranks.mean()
        cv = ranks.std(ddof=0) / r_bar if (len(ranks) > 1 and r_bar > 0) else 0.0
        M = 1.0 / (r_bar or 1.0)
        A = 1.0 / (1 + cv)
        psi[i] = (M ** p) * (A ** (1 - p))
    return psi


def get_category_weights(mat, weight_methods):
    """
    Compute category weights using Generalised Power Mean Consolidation across the
    selected objective weighting methods, using the case chosen in Step 11
    (session key gpm_forward_p; default p = 1, arithmetic).
    """
    k = mat.shape[0]
    sets = []
    if "entropy" in weight_methods: sets.append(entropy_weights(mat))
    if "critic"  in weight_methods: sets.append(critic_weights(mat))
    if "cilos"   in weight_methods: sets.append(cilos_weights(mat))
    if not sets:
        return np.full(k, 1.0 / k)
    p = st.session_state.get("gpm_override_p")
    if p is None:
        p = st.session_state.get("gpm_forward_p", 1.0)
    return gpm_consolidate(sets, float(p)) if len(sets) > 1 else sets[0]


def current_final_weights():
    """Category weights for the analysis in progress: the power-mean case picked for it
    (gpm_override_p) or, when none is set, the case carried forward from Step 11."""
    p = st.session_state.get("gpm_override_p")
    if p is None:
        return st.session_state.final_cat_weights
    mat = np.array([st.session_state.cat_scores[c] for c in ordered_l3_cats()])
    sets = selected_weight_sets(mat, st.session_state.sel_weight_methods)
    if not sets:
        return np.full(len(mat), 1.0 / len(mat))
    return gpm_consolidate(sets, float(p)) if len(sets) > 1 else sets[0]


def baseline_method_ranks(methods):
    """Unperturbed MCDM ranks at the weights in use for the current analysis, so a
    view's perturbed results are compared against the same power-mean case."""
    ss = st.session_state
    if ss.get("gpm_override_p") is None:
        stored = ss.get("last_method_ranks") or {}
        if all(m in stored for m in methods):
            return stored
    mat = np.array([ss.cat_scores[c] for c in ordered_l3_cats()])
    w = np.asarray(current_final_weights(), dtype=float)
    return run_mcdm_suite(mat * w[:, None], w, methods)


def gpm_picker(key, title="Power mean for weight consolidation"):
    """Let the user choose which power-mean case an analysis uses (default: the case
    carried forward from Step 11). Returns the exponent p."""
    fwd_p = float(st.session_state.get("gpm_forward_p", 1.0))
    if len(st.session_state.get("sel_weight_methods", ())) < 2:
        return fwd_p
    options = gpm_cases_for(current_weight_sets())
    labels = [lab for _, lab in options]
    fwd_label = st.session_state.get("gpm_forward_label")
    idx = labels.index(fwd_label) if fwd_label in labels else labels.index(default_gpm_label(options))
    choice = st.selectbox(
        title, labels, index=idx, key=f"gpm_pick_{key}",
        help="Entropy, CRITIC and CILOS weights are consolidated with this power mean "
             "inside this analysis. The default is the case carried forward from Step 11.")
    return dict((lab, pp) for pp, lab in options)[choice]


def with_gpm_picker(key):
    """Decorator: show the power-mean selector, then run the analysis with that case."""
    def deco(fn):
        @functools.wraps(fn)
        def wrapper(*a, **k):
            p = gpm_picker(key)
            prev = st.session_state.get("gpm_override_p")
            st.session_state["gpm_override_p"] = p
            try:
                return fn(*a, **k)
            finally:
                st.session_state["gpm_override_p"] = prev
        return wrapper
    return deco


def _dash_gpm_p():
    lab = st.session_state.get("gpm_pick_dash")
    options = gpm_cases_for(current_weight_sets())
    return dict((l, pp) for pp, l in options).get(lab, float(st.session_state.get("gpm_forward_p", 1.0)))


def run_mcdm_suite(weighted_mat, weights, methods):
    ranks = {}
    for m in methods:
        ranks[m] = MCDM_FUNCS[m](weighted_mat, weights)
    return ranks




def get_combinations(cats_list):
    order_index = {c: i for i, c in enumerate(CATEGORY_ORDER)}
    cats_sorted = sorted(cats_list, key=lambda c: order_index[c])
    combos = []
    for r in range(1, len(cats_sorted) + 1):
        combos.extend(itertools.combinations(cats_sorted, r))
    combos.sort(key=lambda c: (len(c), [order_index[x] for x in c]))
    return [list(c) for c in combos]


def _compute_combo_rank_grid(l3_cats, cat_scores, methods, combo_p=0.5):
    """Recompute category-combination rank grid (same logic as Step 13)."""
    combos = get_combinations(l3_cats)
    n_proc = st.session_state.n_proc
    rank_grid = np.zeros((n_proc, len(combos)), dtype=int)
    cat_initial = {c: CAT_SHORT.get(c, CATS[c]["label"][:1]) for c in l3_cats}
    combo_labels = ["+".join(cat_initial[c] for c in combo) for combo in combos]
    weight_methods = st.session_state.sel_weight_methods
    for ci, combo in enumerate(combos):
        if len(combo) == 1:
            rank_grid[:, ci] = rank_with_ties(cat_scores[combo[0]], ascending=False)
        else:
            sub_mat = np.array([cat_scores[c] for c in combo])
            sub_w = get_category_weights(sub_mat, weight_methods)
            sub_weighted = sub_mat * sub_w[:, None]
            sub_ranks = run_mcdm_suite(sub_weighted, sub_w, methods)
            psi_combo = calc_psi(sub_ranks, methods, combo_p)
            rank_grid[:, ci] = rank_with_ties(psi_combo, ascending=False)
    return rank_grid, combo_labels


def _resolve_overall_winner(names, method_ranks, methods):
    """Determine overall winner from PSI, PSI-combo, or single MCDM method."""
    ss = st.session_state
    combo_ranks = ss.get("last_psi_combo_ranks")
    if combo_ranks is not None:
        combo_ranks = np.array(combo_ranks, dtype=int)
        min_r = combo_ranks.min()
        leaders = np.where(combo_ranks == min_r)[0]
        if len(leaders) == 1:
            wi = int(leaders[0])
            combo_scores = ss.get("last_psi_combo_scores")
            psi_score = float(combo_scores[wi]) if combo_scores else None
            return {
                "winner_idx": wi,
                "winner_name": names[wi],
                "basis_label": f"PSI-combo tie-breaker (p={ss.get('last_psi_combo_p', 0.5):.2f})",
                "is_tied": False,
                "tied_names": [],
                "psi_score": psi_score,
                "psi_ranks": combo_ranks,
                "psi_scores": np.array(combo_scores, dtype=float) if combo_scores else None,
            }

    if len(methods) > 1:
        psi_scores = ss.get("last_psi_scores")
        psi = np.array(psi_scores, dtype=float) if psi_scores is not None else calc_psi(method_ranks, methods, 0.5)
        psi_ranks = rank_with_ties(psi, ascending=False)
        min_r = psi_ranks.min()
        leaders = np.where(psi_ranks == min_r)[0]
        wi = int(leaders[0])
        return {
            "winner_idx": wi,
            "winner_name": names[wi],
            "basis_label": "PSI compromise rank (p=0.50)",
            "is_tied": len(leaders) > 1,
            "tied_names": [names[i] for i in leaders],
            "psi_score": float(psi[wi]),
            "psi_ranks": psi_ranks,
            "psi_scores": psi,
        }

    m = methods[0]
    ranks = method_ranks[m]
    min_r = ranks.min()
    leaders = np.where(ranks == min_r)[0]
    wi = int(leaders[0])
    return {
        "winner_idx": wi,
        "winner_name": names[wi],
        "basis_label": f"{METHOD_LABELS[m]} rank",
        "is_tied": len(leaders) > 1,
        "tied_names": [names[i] for i in leaders],
        "psi_score": None,
        "psi_ranks": None,
        "psi_scores": None,
    }


def _build_decision_support_tables(winner_info):
    """Build summary, strengths, weaknesses, and category profile tables."""
    names = st.session_state.proc_names
    n_proc = len(names)
    wi = winner_info["winner_idx"]
    method_ranks = st.session_state.last_method_ranks
    methods = list(st.session_state.sel_mcdm_methods) or list(method_ranks.keys())
    l3_cats = ordered_l3_cats()
    cat_scores = st.session_state.cat_scores

    summary_rows = [
        {"Field": "Recommended alternative", "Value": winner_info["winner_name"]},
        {"Field": "Decision basis", "Value": winner_info["basis_label"]},
    ]
    if winner_info.get("is_tied"):
        summary_rows.append({
            "Field": "Tie note",
            "Value": f"Tied with: {', '.join(winner_info.get('tied_names', []))}",
        })
    if winner_info.get("psi_score") is not None:
        summary_rows.append({
            "Field": "PSI score",
            "Value": round(winner_info["psi_score"], 4),
        })

    if winner_info.get("psi_scores") is not None:
        psi = winner_info["psi_scores"]
        for idx in np.argsort(-psi):
            if int(idx) != wi:
                runner_idx = int(idx)
                margin = float(psi[wi] - psi[runner_idx])
                summary_rows.append({
                    "Field": "Runner-up",
                    "Value": f"{names[runner_idx]} (PSI margin {margin:.4f})",
                })
                break
    elif len(methods) == 1:
        ranks = method_ranks[methods[0]]
        for pi in np.argsort(ranks):
            if int(pi) != wi:
                summary_rows.append({"Field": "Runner-up", "Value": names[int(pi)]})
                break

    strengths, weaknesses, profile_rows = [], [], []

    if len(methods) > 1 and winner_info.get("psi_ranks") is not None:
        pr = int(winner_info["psi_ranks"][wi])
        if pr == 1 and not winner_info.get("is_tied"):
            strengths.append({
                "Evidence": "PSI compromise rank",
                "Source": "Step 13",
                "Result": "Rank 1",
                "Interpretation": "Leading overall ranking",
            })
        elif winner_info.get("is_tied"):
            strengths.append({
                "Evidence": "PSI compromise rank",
                "Source": "Step 13",
                "Result": f"Tied rank 1 ({len(winner_info.get('tied_names', []))} alternatives)",
                "Interpretation": "Shared top position — review tie-breaker evidence",
            })
            weaknesses.append({
                "Area": "PSI compromise rank",
                "Source": "Step 13",
                "Result": "Tied at rank 1",
                "Impact": "No unique overall winner on headline PSI",
            })
        else:
            weaknesses.append({
                "Area": "PSI compromise rank",
                "Source": "Step 13",
                "Result": f"Rank {pr}",
                "Impact": "Not the top PSI-ranked alternative",
            })

    for ckey in l3_cats:
        scores = cat_scores[ckey]
        cat_ranks = rank_with_ties(scores, ascending=False)
        w_score = float(scores[wi])
        w_rank = int(cat_ranks[wi])
        best_idx = int(np.argmax(scores))
        best_score = float(scores[best_idx])
        label = CATS[ckey]["label"]
        profile_rows.append({
            "Category": label,
            "Winner score": round(w_score, 4),
            "Winner rank": w_rank,
            "Best alternative": names[best_idx],
            "Best score": round(best_score, 4),
        })
        if w_rank == 1 and best_idx == wi:
            strengths.append({
                "Evidence": f"{label} score",
                "Source": "Step 9",
                "Result": f"{w_score:.4f} (Rank 1 of {n_proc})",
                "Interpretation": f"Strongest on {label.lower()}",
            })
        elif w_rank > 1:
            weaknesses.append({
                "Area": f"{label} category",
                "Source": "Step 9",
                "Result": f"Rank {w_rank} ({w_score:.4f} vs best {best_score:.4f})",
                "Impact": f"Below best on {label.lower()}",
            })

    for m in methods:
        r = int(method_ranks[m][wi])
        if r == 1:
            strengths.append({
                "Evidence": f"{METHOD_LABELS[m]} rank",
                "Source": "Step 13",
                "Result": "Rank 1",
                "Interpretation": "Top-ranked on this MCDM method",
            })
        else:
            weaknesses.append({
                "Area": METHOD_LABELS[m],
                "Source": "Step 13",
                "Result": f"Rank {r}",
                "Impact": "Not top on all MCDM methods",
            })

    if l3_cats and methods:
        rank_grid, combo_labels = _compute_combo_rank_grid(l3_cats, cat_scores, methods)
        n_combos = len(combo_labels)
        rank1_count = int(np.sum(rank_grid[wi, :] == 1))
        if rank1_count > 0:
            strengths.append({
                "Evidence": "Category combinations",
                "Source": "Step 13",
                "Result": f"Rank 1 in {rank1_count} of {n_combos} combinations",
                "Interpretation": "Robust across stakeholder category views",
            })
        bad_combos = [
            (int(rank_grid[wi, ci]), combo_labels[ci])
            for ci in range(n_combos)
            if int(rank_grid[wi, ci]) > 1
        ]
        bad_combos.sort(key=lambda x: -x[0])
        for r, lbl in bad_combos[:5]:
            weaknesses.append({
                "Area": f"{lbl} combo",
                "Source": "Step 13",
                "Result": f"Rank {r}",
                "Impact": "Sensitive to this category subset",
            })
        if len(bad_combos) > 5:
            weaknesses.append({
                "Area": "Other combinations",
                "Source": "Step 13",
                "Result": f"{len(bad_combos) - 5} more combos with rank > 1",
                "Impact": "See Step 13 combination chart for full profile",
            })

    mc_psi = st.session_state.get("mc_psi_rank_counts")
    if mc_psi is not None:
        n_iter = st.session_state.get("mc_n_iter", 1) or 1
        pct_rank1 = 100.0 * mc_psi[wi, 0] / n_iter
        if pct_rank1 >= 50:
            strengths.append({
                "Evidence": "Monte Carlo PSI stability",
                "Source": "Step 14",
                "Result": f"Rank 1 in {pct_rank1:.1f}% of draws",
                "Interpretation": "Stable under weight uncertainty",
            })
        else:
            weaknesses.append({
                "Area": "Monte Carlo PSI stability",
                "Source": "Step 14",
                "Result": f"Rank 1 in only {pct_rank1:.1f}% of draws",
                "Impact": "Ranking sensitive to weight uncertainty",
            })

    val_choice = st.session_state.get("validation_choice", "None - skip verification")
    if val_choice and not val_choice.startswith("None"):
        val_label = val_choice.split(". ", 1)[-1] if ". " in val_choice else val_choice
        strengths.append({
            "Evidence": "Verification reviewed",
            "Source": "Step 14",
            "Result": val_label,
            "Interpretation": "Robustness check reviewed — see Step 14 for details",
        })

    aux_choice = st.session_state.get("auxiliary_radio", "None - skip")
    if aux_choice and not aux_choice.startswith("None"):
        aux_label = aux_choice.split(". ", 1)[-1] if ". " in aux_choice else aux_choice
        strengths.append({
            "Evidence": "Analytics reviewed",
            "Source": "Step 15",
            "Result": aux_label,
            "Interpretation": "Supplementary analysis reviewed — see Step 15 for details",
        })

    if not strengths:
        pass
    if not weaknesses:
        pass

    return summary_rows, strengths, weaknesses, profile_rows


def compute_dirichlet_k(mat):
    """Inter-method agreement (0-100) between the Entropy, CRITIC and CILOS weight vectors."""
    w_en = entropy_weights(mat)
    w_cr = critic_weights(mat)
    w_ci = cilos_weights(mat)
    W = np.array([w_en, w_cr, w_ci])
    n_methods = 3
    var_per_cat = W.var(axis=0, ddof=0)
    mean_var = var_per_cat.mean()
    max_var = ((n_methods - 1) * (1 / n_methods) ** 2 + (1 - 1 / n_methods) ** 2) / n_methods
    dispersion_ratio = min(mean_var / max_var, 1.0) if max_var > 0 else 0.0
    agreement = 1 - dispersion_ratio
    return agreement * 100, w_en, w_cr, w_ci


# ============================================================================
# SESSION STATE
# ============================================================================

def init_state():
    defaults = {
        "step": 0,
        "n_proc": 3,
        "proc_names": [],
        "sel_cats": set(),
        "sel_units": {},
        "indicator_values": {},
        "use_custom_indicators": None,
        "custom_indicator_counts": {},
        "custom_indicators": {},
        "l3_cats": set(),
        "sel_weight_methods": set(),
        "sel_mcdm_methods": set(),
        "computed": False,
        "corr_acknowledged": False,
        "outliers_acknowledged": False,
        "validation_choice": "None - skip verification",
        "disabled_indicators": set(),  # set of (ckey, j) tuples
        "dqa_scores": {},  # (ckey, indicator name) -> [R, C, TC, GC, TeC]
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def reset_all():
    for key in list(st.session_state.keys()):
        del st.session_state[key]
    init_state()


def _reset_with_confirmation(key_prefix, label="Reset all"):
    """Two-step confirm before clearing session data."""
    pending_key = f"_reset_pending_{key_prefix}"
    if st.session_state.get(pending_key):
        st.warning("This will clear all entered data and return to the landing page.")
        c1, c2 = st.columns(2)
        with c1:
            if st.button("Yes, reset all data", key=f"{key_prefix}_reset_confirm", type="primary"):
                st.session_state.pop(pending_key, None)
                reset_all()
                st.rerun()
        with c2:
            if st.button("Cancel", key=f"{key_prefix}_reset_cancel"):
                st.session_state.pop(pending_key, None)
                st.rerun()
    elif st.button(label, key=f"{key_prefix}_reset"):
        st.session_state[pending_key] = True
        st.rerun()


init_state()


def ordered_sel_cats():
    return [c for c in CATEGORY_ORDER if c in st.session_state.sel_cats]


def ordered_l3_cats():
    return [c for c in CATEGORY_ORDER if c in st.session_state.l3_cats]


def get_full_indicators(ckey):
    cat = CATS[ckey]
    disabled = st.session_state.get("disabled_indicators", set())
    names, units, benefits = [], [], []
    for j, ind in enumerate(cat["indicators"]):
        if (ckey, j) not in disabled:
            names.append(ind)
            units.append(st.session_state.sel_units.get(f"{ckey}_{j}", cat["default_units"][j]))
            benefits.append(cat["benefit"][j])
    n_custom = st.session_state.custom_indicator_counts.get(ckey, 0)
    for ci in range(n_custom):
        info = st.session_state.custom_indicators.get((ckey, ci), {})
        names.append(info.get("name") or f"Custom indicator {ci+1}")
        units.append(info.get("unit") or "unit")
        benefits.append(info.get("benefit", True))
    return names, units, benefits


def get_raw_matrix(ckey):
    names, units, benefits = get_full_indicators(ckey)
    n_proc = st.session_state.n_proc
    raw = np.zeros((len(names), n_proc))
    for j in range(len(names)):
        for pi in range(n_proc):
            raw[j, pi] = st.session_state.indicator_values.get((ckey, j, pi), 0.0)
    return raw, benefits


# ── Data quality assessment (pedigree matrix, Weidema & Wesnæs 1996) ─────────
DQA_CRITERIA = [
    ("R", "Reliability"),
    ("C", "Completeness"),
    ("TC", "Temporal correlation"),
    ("GC", "Geographical correlation"),
    ("TeC", "Further technological correlation"),
]
DQA_SCORES = [1, 2, 3, 4, 5]
# 1 = highest assessed data quality ... 5 = lowest
DQA_COLORS = {1: "#C6E5D3", 2: "#E3EFD0", 3: "#F5E6A8", 4: "#EDC491", 5: "#E9A3A0"}
DQA_EMPTY_COLOR = "#EEF1F5"
DQA_GUIDE = {
    "Reliability": [
        "Verified data based on measurements",
        "Verified data partly based on assumptions, or non-verified data based on measurements",
        "Non-verified data partly based on qualified estimates",
        "Qualified estimate (e.g. by an industrial expert)",
        "Non-qualified estimate",
    ],
    "Completeness": [
        "Representative data from all relevant sites, over an adequate period to even out normal fluctuations",
        "Representative data from more than 50% of the relevant sites, over an adequate period",
        "Representative data from only some sites (well below 50%), or from more than 50% of sites but over shorter periods",
        "Representative data from only one relevant site, or from some sites but over shorter periods",
        "Representativeness unknown, or data from a small number of sites over shorter periods",
    ],
    "Temporal correlation": [
        "Less than 3 years of difference to the period of study",
        "Less than 6 years of difference",
        "Less than 10 years of difference",
        "Less than 15 years of difference",
        "Age of data unknown, or more than 15 years of difference",
    ],
    "Geographical correlation": [
        "Data from the area under study",
        "Average data from a larger area that includes the area under study",
        "Data from an area with similar production conditions",
        "Data from an area with slightly similar production conditions",
        "Data from an unknown or distinctly different area",
    ],
    "Further technological correlation": [
        "Data from the enterprises, processes and materials under study",
        "Data from the processes and materials under study, but from different enterprises",
        "Data from the processes and materials under study, but from a different technology",
        "Data on related processes or materials",
        "Data on related processes at laboratory scale, or from a different technology",
    ],
}


def dqa_color(value):
    """Fill colour for a DQA score or average (averages use the nearest score)."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return DQA_EMPTY_COLOR
    return DQA_COLORS[int(min(max(np.floor(float(value) + 0.5), 1), 5))]


def dqa_rows():
    """One row per indicator in display order:
    (category key, indicator name, [R, C, TC, GC, TeC] with None for missing, average or None)."""
    stored = st.session_state.get("dqa_scores", {})
    rows = []
    for ckey in ordered_sel_cats():
        ind_names, _, _ = get_full_indicators(ckey)
        for iname in ind_names:
            vals = list(stored.get((ckey, iname), [None] * len(DQA_CRITERIA)))
            vals = [int(v) if v in DQA_SCORES else None for v in vals]
            given = [v for v in vals if v is not None]
            avg = float(np.mean(given)) if given else None
            rows.append((ckey, iname, vals, avg))
    return rows


def dqa_matrix_html(rows):
    """Colour-coded data quality assessment matrix (HTML, CSS grid)."""
    grid = ("display:grid;grid-template-columns:minmax(150px,2.2fr) repeat(6,minmax(44px,1fr));"
            "column-gap:6px;align-items:center;")
    pill = ("border-radius:6px;padding:6px 0;text-align:center;font-size:13px;color:#1A202C;")
    hdr_cell = "text-align:center;font-size:13px;font-weight:700;color:#1A202C;padding-bottom:4px;"
    head = "".join(f"<div style='{hdr_cell}' title='{name}'>{abbr}</div>" for abbr, name in DQA_CRITERIA)
    html = [
        "<div style='background:#FFFFFF;border:1px solid #E2E8F0;border-radius:10px;padding:14px 16px;'>",
        "<div style='font-size:17px;font-weight:700;color:#1A202C;'>Data quality assessment matrix</div>",
        "<div style='font-size:14px;color:#4A5568;margin:4px 0 12px 0;'>"
        "Lower scores indicate higher assessed data quality</div>",
        f"<div style='{grid}'><div></div>{head}<div style='{hdr_cell}'>Avg.</div></div>",
    ]
    prev_cat = None
    for ckey, iname, vals, avg in rows:
        if prev_cat is not None and ckey != prev_cat:
            html.append("<div style='border-top:1px solid #E2E8F0;margin:6px 0;'></div>")
        prev_cat = ckey
        cells = "".join(
            f"<div style='{pill}background:{dqa_color(v)};'>{v if v is not None else '–'}</div>"
            for v in vals)
        avg_txt = f"{avg:.1f}" if avg is not None else "–"
        html.append(
            f"<div style='{grid}margin:4px 0;'>"
            f"<div style='font-size:14px;color:#1A202C;padding-right:8px;'>{_esc(iname)}</div>{cells}"
            f"<div style='{pill}background:{dqa_color(avg)};'>{avg_txt}</div></div>")
    swatches = "".join(
        f"<span style='display:inline-block;width:20px;height:20px;border-radius:5px;"
        f"background:{DQA_COLORS[s]};margin:0 3px;vertical-align:middle;' title='{s}'></span>"
        for s in DQA_SCORES)
    html.append(
        "<div style='text-align:center;font-size:14px;color:#4A5568;margin-top:12px;'>"
        f"Higher quality&nbsp;&nbsp;{swatches}&nbsp;&nbsp;Lower quality</div></div>")
    return "".join(html)


def _indicator_ids(ckey):
    """Stable ids of the indicators in get_full_indicators order (position j -> id)."""
    disabled = st.session_state.get("disabled_indicators", set())
    ids = [("p", j) for j in range(len(CATS[ckey]["indicators"])) if (ckey, j) not in disabled]
    ids += [("c", ci) for ci in range(st.session_state.custom_indicator_counts.get(ckey, 0))]
    return ids


def _remap_indicator_values():
    """indicator_values is keyed by position; when indicators are switched on/off or custom
    ones added/removed, move each stored value to its indicator's new position."""
    ss = st.session_state
    layouts = ss.setdefault("_value_layout", {})
    values = ss.indicator_values
    for ckey, old_ids in list(layouts.items()):
        new_ids = _indicator_ids(ckey)
        if new_ids == old_ids:
            continue
        old = {k: v for k, v in values.items() if k[0] == ckey}
        for k in old:
            del values[k]
        for new_j, ind_id in enumerate(new_ids):
            if ind_id in old_ids:
                old_j = old_ids.index(ind_id)
                for (_, j, pi), v in old.items():
                    if j == old_j:
                        values[(ckey, new_j, pi)] = v
        layouts[ckey] = new_ids


OUTLIER_SD_THRESHOLD = 2.0
MIN_ALTS_FOR_OUTLIER = 3


def _indicator_values_fingerprint(cats=None):
    cats = cats or ordered_sel_cats()
    items = []
    for ckey in cats:
        ind_names, _, _ = get_full_indicators(ckey)
        for j in range(len(ind_names)):
            for pi in range(st.session_state.n_proc):
                val = st.session_state.indicator_values.get((ckey, j, pi), 0.0)
                items.append((ckey, j, pi, round(float(val), 6)))
    return tuple(sorted(items))


_DERIVED_RESULT_KEYS = (
    "validation_dashboard_results", "bs_results", "ind_unc_results", "sh_results",
    "mc_rank_counts", "mc_psi_rank_counts", "mc_n_iter", "mc_methods_used", "mc_k_value", "mc_sig",
)


def _results_signature():
    """Every input the Step 13 results depend on."""
    ss = st.session_state
    return (
        _indicator_values_fingerprint(),
        tuple(ss.proc_names),
        tuple(ordered_l3_cats()),
        tuple(sorted(ss.get("disabled_indicators", ()))),
        repr(ss.get("custom_indicators", {})),
        repr(ss.get("sel_units", {})),
        tuple(sorted(ss.sel_weight_methods)),
        tuple(sorted(ss.sel_mcdm_methods)),
        ss.get("gpm_forward_p"),
    )


def _invalidate_derived_results():
    """Drop verification/analytics results and exports computed from different inputs."""
    sig = _results_signature()
    if st.session_state.get("_results_sig") == sig:
        return
    for k in list(st.session_state.keys()):
        if k in _DERIVED_RESULT_KEYS or k.startswith(("export_", "_excel_report_buf_")):
            del st.session_state[k]
    st.session_state["_results_sig"] = sig


def detect_indicator_outliers(cats=None, threshold=OUTLIER_SD_THRESHOLD):
    """Flag indicator values more than threshold SD from the row mean across alternatives."""
    cats = cats or ordered_sel_cats()
    names = st.session_state.proc_names
    n_proc = len(names)
    if n_proc < MIN_ALTS_FOR_OUTLIER:
        return []

    outliers = []
    for ckey in cats:
        ind_names, _, _ = get_full_indicators(ckey)
        for j, ind_name in enumerate(ind_names):
            vals = np.array([
                st.session_state.indicator_values.get((ckey, j, pi), 0.0)
                for pi in range(n_proc)
            ], dtype=float)
            mean = float(vals.mean())
            std = float(vals.std(ddof=1)) if n_proc > 1 else 0.0
            if std == 0.0:
                continue
            for pi, val in enumerate(vals):
                z = abs(val - mean) / std
                if z > threshold:
                    outliers.append({
                        "Category": CATS[ckey]["label"],
                        "Indicator": ind_name,
                        "Alternative": names[pi],
                        "Value": round(float(val), 4),
                        "Mean": round(mean, 4),
                        "Std dev": round(std, 4),
                        "Z-score": round(z, 2),
                    })
    return outliers


def compute_category_score_from_raw(ckey, raw_override=None):
    names, units, benefits = get_full_indicators(ckey)
    n_ind = len(names)
    if raw_override is not None:
        raw = raw_override
    else:
        raw, _ = get_raw_matrix(ckey)
    nm = np.zeros_like(raw)
    n2 = np.zeros_like(raw)
    for j in range(n_ind):
        nm[j] = merec_norm(raw[j], benefits[j])
        n2[j] = n2_norm(raw[j], benefits[j])
    w = merec_weights(nm)
    score = (n2 * w[:, None]).sum(axis=0)
    return score


STEP_LABELS = [
    "1. Alternatives", "2. Categories", "3. Custom indicators", "4. Units",
    "5. Indicators", "6. Data quality", "7. Correlation check", "8. MEREC weights",
    "9. Category scores", "10. Level 3 categories", "11. Category weights",
    "12. MCDM methods", "13. Results", "14. Verification (optional)",
    "15. Analytics (optional)", "16. Decision support",
]

HOW_TO_USE_STEPS = [
    ("1–5", "Problem definition", "Name alternatives, select sustainability categories, configure indicators and units, then enter raw values in the decision matrix."),
    ("6", "Data quality assessment", "Score every indicator from 1 (best) to 5 (worst) on reliability, completeness, and temporal, geographical and technological correlation (pedigree matrix)."),
    ("7", "Correlation check", "Review within-category indicator correlations and acknowledge before proceeding."),
    ("8–9", "Indicator processing", "Review MEREC weights, then inspect category scores (radar chart when multiple categories are selected)."),
    ("10–12", "Decision aggregation", "Choose Level 3 categories, select inter-category weighting methods, then pick MCDM methods for ranking."),
    ("13", "Results", "Compare MCDM rankings, PSI compromise scores, and category-combination sensitivity."),
    ("14", "Verification (optional)", "Run robustness checks — weight sensitivity, normalisation, Monte Carlo, bootstrap, and more."),
    ("15", "Analytics (optional)", "Contribution analysis, leave-one-out tests, and stakeholder preference simulation."),
    ("16", "Decision support", "Review the recommended winner with structured strengths and weaknesses tables, then download the full Excel report (Steps 1–16)."),
]

METHOD_DESCRIPTIONS = [
    {
        "Method": "Data quality assessment (pedigree matrix)",
        "Stage": "Indicator processing",
        "Plain-language description": "Scores the data behind each indicator from 1 (highest quality) to 5 (lowest) on reliability, completeness, and temporal, geographical and technological correlation, and averages the five scores.",
        "Role in PRISM": "Documents the quality of the input data in Step 6; it does not change weights or rankings.",
    },
    {
        "Method": "MEREC",
        "Stage": "Indicator processing",
        "Plain-language description": "Assigns importance to indicators within each category based on how much each indicator influences the ranking when it changes.",
        "Role in PRISM": "Intra-category weighting — combines normalised indicators into a single category score.",
    },
    {
        "Method": "Linear sum-based (N2) normalisation",
        "Stage": "Indicator processing",
        "Plain-language description": "Scales each indicator by the sum of its values across alternatives (cost indicators use reciprocals), so benefit and cost indicators can be compared fairly. This is the fixed baseline; other normalisations appear only in the sensitivity check.",
        "Role in PRISM": "Prepares the decision matrix before MEREC weighting and category scoring.",
    },
    {
        "Method": "Entropy weights",
        "Stage": "Inter-category weighting",
        "Plain-language description": "Gives more weight to categories where alternatives differ most — higher variation means higher influence.",
        "Role in PRISM": "Objective weighting based on data dispersion across alternatives.",
    },
    {
        "Method": "CRITIC",
        "Stage": "Inter-category weighting",
        "Plain-language description": "Balances contrast between alternatives with correlation structure — categories that are both distinct and non-redundant receive higher weight.",
        "Role in PRISM": "Objective weighting that accounts for both contrast and inter-category correlation.",
    },
    {
        "Method": "CILOS",
        "Stage": "Inter-category weighting",
        "Plain-language description": "Criteria Impact LOSs — measures how much every category loses when an alternative is chosen for its best performance in one category, and weights categories by this impact loss.",
        "Role in PRISM": "Objective weighting based on the trade-off losses between categories.",
    },
    {
        "Method": "GPM",
        "Stage": "Inter-category weighting",
        "Plain-language description": "Generalised Power Mean Consolidation — consolidates the selected objective weights (Entropy, CRITIC, CILOS) with a power mean. The reference configuration p* is selected as the power parameter whose consolidated weights have the smallest mean Hellinger distance to the individual weight vectors; it is carried forward by default. The five conventional cases (p = −∞ min, −1 harmonic, 0 geometric, 1 arithmetic, +∞ max) are reported alongside for comparison and can be chosen instead in Step 11.",
        "Role in PRISM": "Inter-category weighting and consolidation before MCDM aggregation.",
    },
    {
        "Method": "TOPSIS",
        "Stage": "MCDM aggregation",
        "Plain-language description": "Ranks alternatives by their distance to an ideal best solution and an ideal worst solution.",
        "Role in PRISM": "One of five MCDM methods whose ranks feed the PSI compromise index.",
    },
    {
        "Method": "VIKOR",
        "Stage": "MCDM aggregation",
        "Plain-language description": "Seeks a compromise solution closest to the group utility while minimising regret from not choosing the best individual criterion.",
        "Role in PRISM": "Provides a compromise-oriented ranking perspective for PSI.",
    },
    {
        "Method": "ELECTRE II",
        "Stage": "MCDM aggregation",
        "Plain-language description": "Compares alternatives in pairs. Concordance is the total weight of categories where one alternative is at least as good as the other; discordance is its largest disadvantage in any category. Thresholds turn these into strong and weak outranking relations, which are distilled into descending and ascending rankings and averaged. A large weakness in one category is not offset by strengths elsewhere (non-compensatory).",
        "Role in PRISM": "Adds a non-compensatory outranking view to the multi-method ensemble.",
    },
    {
        "Method": "MULTIMOORA",
        "Stage": "MCDM aggregation",
        "Plain-language description": "Combines three reference-point approaches (ratio, reference, and full multiplicative forms) for a balanced ranking.",
        "Role in PRISM": "Reference-point method contributing to rank diversity in PSI.",
    },
    {
        "Method": "WASPAS",
        "Stage": "MCDM aggregation",
        "Plain-language description": "Weighted Aggregated Sum Product Assessment — blends weighted sum and weighted product models.",
        "Role in PRISM": "Aggregated weighted model complementing the other MCDM techniques.",
    },
    {
        "Method": "PSI",
        "Stage": "Compromise ranking",
        "Plain-language description": "Performance Stability Index — balances average rank (performance) with rank consistency (stability) across MCDM methods.",
        "Role in PRISM": "Produces the final compromise ranking at p = 0.50 in Step 13.",
    },
    {
        "Method": "PSI-combo",
        "Stage": "Tie-breaker",
        "Plain-language description": "Applies PSI a second time using ranks across all category combinations when the headline PSI ranking is tied at rank 1.",
        "Role in PRISM": "Breaks ties when multiple alternatives share the top PSI rank.",
    },
]


def _render_method_descriptions_panel():
    """Render method descriptions with selectbox and structured detail lines."""
    st.markdown(
        "<p class='prism-about-body' style='font-family:Inter,sans-serif;"
        "font-size:11pt;line-height:1.75;color:#1A202C;margin-bottom:16px;'>"
        "Summary of each method used in PRISM (what it does and where it fits "
        "in the assessment workflow)."
        "</p>",
        unsafe_allow_html=True,
    )
    method_names = [m["Method"] for m in METHOD_DESCRIPTIONS]
    pick = st.selectbox("Select method", method_names, key="method_desc_pick")
    method = next(m for m in METHOD_DESCRIPTIONS if m["Method"] == pick)
    st.markdown(
        f"<p class='prism-about-body' style='font-family:Inter,sans-serif;"
        f"font-size:11pt;line-height:1.75;color:#1A202C;margin-top:12px;'>"
        f"<strong>Stage:</strong> {method['Stage']}<br>"
        f"<strong>What it does:</strong> {method['Plain-language description']}<br>"
        f"<strong>Role in PRISM:</strong> {method['Role in PRISM']}"
        f"</p>",
        unsafe_allow_html=True,
    )


def method_descriptions_page():
    st.header("Method descriptions")
    _render_method_descriptions_panel()

    if st.button("Back to home", type="primary", key="md_back_home"):
        st.session_state.step = 0
        st.rerun()


def how_to_use_page():
    st.header("How to use PRISM")

    st.markdown(
        "<p class='prism-about-body' style='font-family:Inter,sans-serif;"
        "font-size:11pt;line-height:1.75;color:#1A202C;margin-bottom:16px;'>"
        "Follow the guided workflow from Step 1 through Step 16. "
        "Steps 1–13 cover the core assessment; Steps 14–15 are optional verification "
        "and analytics; Step 16 provides decision support and the full Excel report."
        "</p>",
        unsafe_allow_html=True,
    )

    for s, phase, action in HOW_TO_USE_STEPS:
        step_label = f"Steps {s}" if "–" in s or "-" in s else f"Step {s}"
        st.markdown(f"#### {step_label} — {phase}")
        st.markdown(
            f"<p class='prism-about-body' style='font-family:Inter,sans-serif;"
            f"font-size:11pt;line-height:1.75;color:#1A202C;margin-bottom:12px;'>"
            f"In the <strong>{phase}</strong> phase ({step_label}), {action}"
            f"</p>",
            unsafe_allow_html=True,
        )

    st.markdown(
        "<div class='prism-about-panel' style='margin-top:16px;'>"
        "<h3 class='prism-about-title'>Tips</h3>"
        "<p class='prism-about-body'>"
        "Save indicator drafts in Step 5 if you need to navigate away. "
        "Negative values and statistical outliers (&gt;2 SD) are flagged for review before proceeding. "
        "Run at least one verification check before finalising a recommendation. "
        "Use Step 16 Decision support for a structured winner summary."
        "</p></div>",
        unsafe_allow_html=True,
    )

    if st.button("Back to home", type="primary", key="htu_back_home"):
        st.session_state.step = 0
        st.rerun()


def _write_df_to_sheet(ws, df, start_row, hdr_font, hdr_fill, hdr_align, body_font, body_align, border):
    """Write a pandas DataFrame to a worksheet with header styling."""
    headers = list(df.columns)
    for ci, h in enumerate(headers, 1):
        cell = ws.cell(start_row, ci, h)
        cell.font = hdr_font
        cell.fill = hdr_fill
        cell.alignment = hdr_align
        cell.border = border
    for ri, row in enumerate(df.itertuples(index=False), start=start_row + 1):
        for ci, val in enumerate(row, 1):
            cell = ws.cell(ri, ci, val if val is not None else "")
            cell.font = body_font
            cell.alignment = body_align
            cell.border = border
    return start_row + len(df)


def _render_excel_download_button(key_suffix=""):
    """Render Step 16 full-workbook download button."""
    key = f"excel_download_{key_suffix}" if key_suffix else "excel_download"
    cache_key = f"_excel_report_buf_{key_suffix or 'default'}"
    if not OPENPYXL_OK:
        st.caption("Install openpyxl to enable Excel export.")
        return
    if not st.session_state.get("last_method_ranks"):
        st.info("Complete Step 13 first to generate the full Excel report.")
        return
    ss = st.session_state
    fingerprint = (
        ss.get("_results_sig"),
        id(ss.get("validation_dashboard_results")),
        tuple(sorted((k, id(ss[k])) for k in ss.keys() if k.startswith("export_"))),
    )
    try:
        cached = ss.get(cache_key)
        if not cached or cached["fp"] != fingerprint:
            with st.spinner("Building full workbook…"):
                ss[cache_key] = {"fp": fingerprint, "buf": build_excel_report()}
        excel_buf = ss[cache_key]["buf"]
        fname = f"PRISM_Report_{datetime.now().strftime('%Y%m%d_%H%M')}.xlsx"
        st.download_button(
            label="Download full Excel report (Steps 1–16)",
            data=excel_buf,
            file_name=fname,
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            type="primary",
            width="stretch",
            key=key,
            help="Export inputs, processing, rankings, verification, analytics, and decision support.",
        )
    except Exception as e:
        st.error(f"Report error: {e}")


def build_excel_report():
    """Build a full Excel report from current session state."""
    wb = openpyxl.Workbook()
    wb.remove(wb.active)

    HDR_FONT   = Font(name="Times New Roman", bold=True, color="FFFFFF", size=11)
    HDR_FILL   = PatternFill("solid", fgColor="0D2B5E")
    HDR_ALIGN  = Alignment(horizontal="center", vertical="center", wrap_text=True)
    BODY_FONT  = Font(name="Times New Roman", size=10)
    BODY_ALIGN = Alignment(horizontal="center", vertical="center")
    TITLE_FONT = Font(name="Times New Roman", bold=True, size=12, color="0D2B5E")
    thin = Side(style="thin", color="D0D0D0")
    BORDER = Border(left=thin, right=thin, top=thin, bottom=thin)

    def style_header(ws, row, cols):
        for c in range(1, cols + 1):
            cell = ws.cell(row=row, column=c)
            cell.font = HDR_FONT
            cell.fill = HDR_FILL
            cell.alignment = HDR_ALIGN
            cell.border = BORDER

    def style_body(ws, row, cols):
        for c in range(1, cols + 1):
            cell = ws.cell(row=row, column=c)
            cell.font = BODY_FONT
            cell.alignment = BODY_ALIGN
            cell.border = BORDER

    def auto_width(ws):
        for col in ws.columns:
            max_len = 0
            col_letter = get_column_letter(col[0].column)
            for cell in col:
                try:
                    max_len = max(max_len, len(str(cell.value or "")))
                except:
                    pass
            ws.column_dimensions[col_letter].width = min(max(max_len + 2, 10), 40)

    def add_title(ws, title):
        ws.cell(1, 1, title).font = TITLE_FONT
        ws.row_dimensions[1].height = 20

    ss = st.session_state
    names    = ss.proc_names
    n_proc   = len(names)
    l3_cats  = ordered_l3_cats()

    # ── Sheet 1: Session Summary ──────────────────────────────────────────────
    ws1 = wb.create_sheet("1. Session Summary")
    add_title(ws1, "PRISM — Session Summary")
    rows_s = [
        ("Generated", datetime.now().strftime("%Y-%m-%d %H:%M")),
        ("Tool", "PRISM — Performance Ranking via Integrated Sustainability Metrics"),
        ("Institution", "Cranfield University"),
        ("Number of alternatives", n_proc),
        ("Alternatives", ", ".join(names)),
        ("Categories selected", ", ".join(CATS[c]["label"] for c in l3_cats)),
        ("MCDM methods", ", ".join(METHOD_LABELS[m] for m in (list(ss.sel_mcdm_methods) or ALL_MCDM_KEYS))),
        ("Weighting methods", ", ".join(ss.sel_weight_methods)),
    ]
    for ri, (k, v) in enumerate(rows_s, start=3):
        ws1.cell(ri, 1, k).font = Font(name="Times New Roman", bold=True, size=10)
        ws1.cell(ri, 2, str(v)).font = BODY_FONT
    auto_width(ws1)

    # ── Sheet 2: Decision Matrix ──────────────────────────────────────────────
    ws2 = wb.create_sheet("2. Decision Matrix")
    add_title(ws2, "Raw Indicator Values (Decision Matrix)")
    ws2.cell(3, 1, "Category").font = HDR_FONT
    ws2.cell(3, 1).fill = HDR_FILL
    ws2.cell(3, 1).alignment = HDR_ALIGN
    ws2.cell(3, 2, "Indicator").font = HDR_FONT
    ws2.cell(3, 2).fill = HDR_FILL
    ws2.cell(3, 2).alignment = HDR_ALIGN
    ws2.cell(3, 3, "Unit").font = HDR_FONT
    ws2.cell(3, 3).fill = HDR_FILL
    ws2.cell(3, 3).alignment = HDR_ALIGN
    ws2.cell(3, 4, "Type").font = HDR_FONT
    ws2.cell(3, 4).fill = HDR_FILL
    ws2.cell(3, 4).alignment = HDR_ALIGN
    for pi, name in enumerate(names):
        ws2.cell(3, 5 + pi, name).font = HDR_FONT
        ws2.cell(3, 5 + pi).fill = HDR_FILL
        ws2.cell(3, 5 + pi).alignment = HDR_ALIGN
    style_header(ws2, 3, 4 + n_proc)
    row = 4
    for ckey in l3_cats:
        ind_names, ind_units, benefits = get_full_indicators(ckey)
        for j in range(len(ind_names)):
            ws2.cell(row, 1, CATS[ckey]["label"]).font = BODY_FONT
            ws2.cell(row, 2, ind_names[j]).font = BODY_FONT
            ws2.cell(row, 3, ind_units[j]).font = BODY_FONT
            ws2.cell(row, 4, "Benefit" if benefits[j] else "Cost").font = BODY_FONT
            for pi in range(n_proc):
                val = ss.indicator_values.get((ckey, j, pi), 0.0)
                ws2.cell(row, 5 + pi, round(float(val), 4)).font = BODY_FONT
            style_body(ws2, row, 4 + n_proc)
            row += 1
    auto_width(ws2)

    # ── Sheet: Step 6 Data quality assessment ─────────────────────────────────
    dqa = dqa_rows()
    if any(v is not None for _, _, vals, _ in dqa for v in vals):
        ws_dq = wb.create_sheet("6. Data Quality")
        add_title(ws_dq, "Step 6 — Data quality assessment (pedigree matrix; 1 = highest quality, 5 = lowest)")
        hdr = ["Category", "Indicator"] + [f"{name} ({abbr})" for abbr, name in DQA_CRITERIA] + ["Average"]
        for ci, h in enumerate(hdr, 1):
            ws_dq.cell(3, ci, h)
        style_header(ws_dq, 3, len(hdr))
        for ri, (ckey, iname, vals, avg) in enumerate(dqa, start=4):
            ws_dq.cell(ri, 1, CATS[ckey]["label"])
            ws_dq.cell(ri, 2, iname)
            cells = vals + [round(avg, 1) if avg is not None else None]
            for k, v in enumerate(cells):
                ws_dq.cell(ri, 3 + k, v if v is not None else "–")
            style_body(ws_dq, ri, len(hdr))
            for k, v in enumerate(cells):
                ws_dq.cell(ri, 3 + k).fill = PatternFill(
                    "solid", fgColor=dqa_color(v).lstrip("#"))
        r_key = 4 + len(dqa) + 1
        ws_dq.cell(r_key, 1, "Colour key").font = BODY_FONT
        for k, s in enumerate(DQA_SCORES):
            c = ws_dq.cell(r_key, 3 + k, s)
            c.font = BODY_FONT
            c.alignment = BODY_ALIGN
            c.fill = PatternFill("solid", fgColor=DQA_COLORS[s].lstrip("#"))
        auto_width(ws_dq)

    # ── Sheet: Step 7 Correlation ─────────────────────────────────────────────
    ws_corr = wb.create_sheet("7. Correlation")
    add_title(ws_corr, "Step 7 — Within-category Spearman correlation")
    corr_row = 3
    flagged_rows = []
    for ckey in ordered_sel_cats():
        ind_names, _, _ = get_full_indicators(ckey)
        n_ind = len(ind_names)
        if n_ind < 2 or n_proc < 3:
            continue
        raw = np.zeros((n_ind, n_proc))
        for j in range(n_ind):
            for pi in range(n_proc):
                raw[j, pi] = ss.indicator_values.get((ckey, j, pi), 0.0)
        corr_mat = np.eye(n_ind)
        for a in range(n_ind):
            for b in range(n_ind):
                if a == b:
                    continue
                rho, _ = spearmanr(raw[a], raw[b])
                corr_mat[a, b] = rho if not np.isnan(rho) else 0.0
        df_corr = pd.DataFrame(corr_mat, index=ind_names, columns=ind_names).round(3)
        ws_corr.cell(corr_row, 1, CATS[ckey]["label"]).font = Font(
            name="Times New Roman", bold=True, size=11, color="0D2B5E",
        )
        corr_row += 1
        corr_row = _write_df_to_sheet(
            ws_corr, df_corr.reset_index().rename(columns={"index": "Indicator"}),
            corr_row, HDR_FONT, HDR_FILL, HDR_ALIGN, BODY_FONT, BODY_ALIGN, BORDER,
        ) + 2
        for a in range(n_ind):
            for b in range(a + 1, n_ind):
                if abs(corr_mat[a, b]) > 0.8:
                    flagged_rows.append({
                        "Category": CATS[ckey]["label"],
                        "Indicator A": ind_names[a],
                        "Indicator B": ind_names[b],
                        "Spearman rho": round(float(corr_mat[a, b]), 3),
                    })
    if flagged_rows:
        ws_corr.cell(corr_row, 1, "Highly correlated pairs (|rho| > 0.8)").font = Font(
            name="Times New Roman", bold=True, size=11, color="0D2B5E",
        )
        corr_row += 1
        _write_df_to_sheet(
            ws_corr, pd.DataFrame(flagged_rows), corr_row,
            HDR_FONT, HDR_FILL, HDR_ALIGN, BODY_FONT, BODY_ALIGN, BORDER,
        )
    elif corr_row == 3:
        ws_corr.cell(3, 1, "No correlation analysis (insufficient indicators or alternatives).").font = BODY_FONT
    auto_width(ws_corr)

    # ── Sheet 3: MEREC Weights ────────────────────────────────────────────────
    if hasattr(ss, "merec_w") and ss.merec_w:
        ws3 = wb.create_sheet("3. MEREC Weights")
        add_title(ws3, "MEREC Indicator Weights")
        headers = ["Category", "Indicator", "Unit", "MEREC Weight"]
        for ci, h in enumerate(headers, 1):
            ws3.cell(3, ci, h).font = HDR_FONT
            ws3.cell(3, ci).fill = HDR_FILL
            ws3.cell(3, ci).alignment = HDR_ALIGN
        style_header(ws3, 3, 4)
        row = 4
        for ckey in l3_cats:
            ind_names, ind_units, _ = get_full_indicators(ckey)
            w_ind = ss.merec_w.get(ckey, np.zeros(len(ind_names)))
            for j in range(len(ind_names)):
                ws3.cell(row, 1, CATS[ckey]["label"]).font = BODY_FONT
                ws3.cell(row, 2, ind_names[j]).font = BODY_FONT
                ws3.cell(row, 3, ind_units[j]).font = BODY_FONT
                ws3.cell(row, 4, round(float(w_ind[j]), 4)).font = BODY_FONT
                style_body(ws3, row, 4)
                row += 1
        auto_width(ws3)

    # ── Sheet 4: Category Scores ──────────────────────────────────────────────
    if hasattr(ss, "cat_scores") and ss.cat_scores:
        ws4 = wb.create_sheet("4. Category Scores")
        add_title(ws4, "Category Scores (MEREC Weights × Linear-sum (N2) Normalisation)")
        headers = ["Category"] + names
        for ci, h in enumerate(headers, 1):
            ws4.cell(3, ci, h).font = HDR_FONT
            ws4.cell(3, ci).fill = HDR_FILL
            ws4.cell(3, ci).alignment = HDR_ALIGN
        style_header(ws4, 3, 1 + n_proc)
        for ri, ckey in enumerate(l3_cats, start=4):
            ws4.cell(ri, 1, CATS[ckey]["label"]).font = BODY_FONT
            scores = ss.cat_scores.get(ckey, np.zeros(n_proc))
            for pi in range(n_proc):
                ws4.cell(ri, 2 + pi, round(float(scores[pi]), 4)).font = BODY_FONT
            style_body(ws4, ri, 1 + n_proc)
        auto_width(ws4)

    # ── Sheet 5: Category Weights ─────────────────────────────────────────────
    if hasattr(ss, "final_cat_weights") and ss.final_cat_weights is not None:
        ws5 = wb.create_sheet("5. Category Weights")
        add_title(ws5, "Category Weights (GPM Consolidation)")
        headers = ["Category", "GPM Weight", "GPM Weight (%)"]
        for ci, h in enumerate(headers, 1):
            ws5.cell(3, ci, h).font = HDR_FONT
            ws5.cell(3, ci).fill = HDR_FILL
            ws5.cell(3, ci).alignment = HDR_ALIGN
        style_header(ws5, 3, 3)
        for ri, ckey in enumerate(l3_cats, start=4):
            w = float(ss.final_cat_weights[ri - 4])
            ws5.cell(ri, 1, CATS[ckey]["label"]).font = BODY_FONT
            ws5.cell(ri, 2, round(w, 4)).font = BODY_FONT
            ws5.cell(ri, 3, round(w * 100, 1)).font = BODY_FONT
            style_body(ws5, ri, 3)
        _lab = ss.get("gpm_forward_label")
        if _lab:
            _r0 = 4 + len(l3_cats) + 1
            ws5.cell(_r0, 1, "Consolidation").font = BODY_FONT
            ws5.cell(_r0, 2, _lab).font = BODY_FONT
            _ref5 = select_gpmc_p(current_weight_sets())
            if _ref5:
                ws5.cell(_r0 + 1, 1, "Power parameter p used").font = BODY_FONT
                ws5.cell(_r0 + 1, 2, fmt_p(float(ss.get("gpm_forward_p", 1.0)))).font = BODY_FONT
                ws5.cell(_r0 + 2, 1, "Reference p* (min. mean Hellinger)").font = BODY_FONT
                ws5.cell(_r0 + 2, 2, fmt_p(_ref5["p_star"])).font = BODY_FONT
                ws5.cell(_r0 + 3, 1, "D(p*)").font = BODY_FONT
                ws5.cell(_r0 + 3, 2, round(_ref5["D_star"], 6)).font = BODY_FONT
        auto_width(ws5)

    # ── Sheet: GPMC configuration selection ──────────────────────────────────
    _gsets = current_weight_sets()
    _gref = select_gpmc_p(_gsets)
    if _gref:
        ws_g = wb.create_sheet("13. GPMC Selection")
        add_title(ws_g, "GPMC configuration selection — reference p* by minimum mean Hellinger distance")
        _cmp, _wdf, _stab = gpmc_selection_tables(
            _gref, gpmc_method_names(ss.sel_weight_methods), _gsets, l3_cats)
        row_g = 3
        for _title, _df in (("Mean Hellinger distance of each configuration", _cmp),
                            ("Reference consolidated category weights W*", _wdf),
                            ("Numerical stability of p*", _stab)):
            ws_g.cell(row_g, 1, _title).font = Font(
                name="Times New Roman", bold=True, size=11, color="0D2B5E")
            row_g = _write_df_to_sheet(ws_g, _df, row_g + 1, HDR_FONT, HDR_FILL, HDR_ALIGN,
                                       BODY_FONT, BODY_ALIGN, BORDER) + 2
        auto_width(ws_g)

    # ── Sheet 6: MCDM Results ─────────────────────────────────────────────────
    methods = list(ss.sel_mcdm_methods) or ALL_MCDM_KEYS
    mr = ss.get("last_method_ranks", {})
    if mr:
        ws6 = wb.create_sheet("13. MCDM Results")
        add_title(ws6, "MCDM Rankings and PSI Compromise Rank")
        headers = ["Alternative"] + [METHOD_LABELS[m] for m in methods]
        if len(methods) > 1:
            psi = calc_psi(mr, methods, 0.5)
            psi_ranks = rank_with_ties(psi, ascending=False)
            headers += ["PSI Score (p=0.5)", "PSI Rank"]
        psi_combo_scores = ss.get("last_psi_combo_scores")
        psi_combo_ranks = ss.get("last_psi_combo_ranks")
        has_combo = bool(psi_combo_scores) and len(psi_combo_scores) == n_proc
        if has_combo:
            headers += ["PSI-combo Score (combo tie-breaker)", "PSI-combo Rank"]
        for ci, h in enumerate(headers, 1):
            ws6.cell(3, ci, h).font = HDR_FONT
            ws6.cell(3, ci).fill = HDR_FILL
            ws6.cell(3, ci).alignment = HDR_ALIGN
        style_header(ws6, 3, len(headers))
        for pi, name in enumerate(names):
            row_data = [name] + [int(mr[m][pi]) for m in methods if m in mr]
            if len(methods) > 1:
                row_data += [round(float(psi[pi]), 4), int(psi_ranks[pi])]
            if has_combo:
                row_data += [round(float(psi_combo_scores[pi]), 4), int(psi_combo_ranks[pi])]
            for ci, val in enumerate(row_data, 1):
                ws6.cell(4 + pi, ci, val).font = BODY_FONT
            style_body(ws6, 4 + pi, len(headers))
        auto_width(ws6)

    # ── Sheet 6b: ELECTRE II intermediate results ─────────────────────────────
    if mr and "electre" in methods and getattr(ss, "final_cat_weights", None) is not None:
        fw = np.asarray(ss.final_cat_weights, dtype=float)
        wm_e = np.array([ss.cat_scores[c] * fw[i] for i, c in enumerate(l3_cats)])
        det_e = electre_ii(wm_e, fw, return_details=True)
        ws6b = wb.create_sheet("13. ELECTRE II Details")
        add_title(ws6b, "ELECTRE II — intermediate results (row = a_i, column = a_j)")
        r = 3
        for title, df in electre_ii_detail_tables(
                det_e, names, [CATS[c]["label"] for c in l3_cats]):
            ws6b.cell(r, 1, title).font = TITLE_FONT
            r += 1
            show_idx = not isinstance(df.index, pd.RangeIndex)
            hdr = ([df.index.name or ""] if show_idx else []) + [str(c) for c in df.columns]
            for ci, h in enumerate(hdr, 1):
                ws6b.cell(r, ci, h)
            style_header(ws6b, r, len(hdr))
            r += 1
            for idx, rec in zip(df.index, df.itertuples(index=False)):
                vals = ([str(idx)] if show_idx else []) + list(rec)
                for ci, val in enumerate(vals, 1):
                    if pd.isna(val):
                        val = "–"
                    elif isinstance(val, (np.integer, np.floating)):
                        val = val.item()
                    ws6b.cell(r, ci, val)
                style_body(ws6b, r, len(hdr))
                r += 1
            r += 1
        auto_width(ws6b)

    # ── Sheet 7: PSI Curve Data ───────────────────────────────────────────────
    if mr and len(methods) > 1:
        ws7 = wb.create_sheet("13. PSI Curve Data")
        add_title(ws7, "PSI Score vs p Value")
        headers = ["p value"] + names
        for ci, h in enumerate(headers, 1):
            ws7.cell(3, ci, h).font = HDR_FONT
            ws7.cell(3, ci).fill = HDR_FILL
            ws7.cell(3, ci).alignment = HDR_ALIGN
        style_header(ws7, 3, len(headers))
        p_range = np.linspace(0, 1, 21)
        for ri, p in enumerate(p_range, start=4):
            psi_p = calc_psi(mr, methods, float(p))
            ws7.cell(ri, 1, round(float(p), 2)).font = BODY_FONT
            for pi in range(n_proc):
                ws7.cell(ri, 2 + pi, round(float(psi_p[pi]), 4)).font = BODY_FONT
            style_body(ws7, ri, len(headers))
        auto_width(ws7)

    # ── Sheet: Step 14 Verification ─────────────────────────────────────────────
    if mr:
        if not ss.get("validation_dashboard_results"):
            compute_sensitivity_dashboard(force=False)
        dashboard = ss.get("validation_dashboard_results")
        ws13 = wb.create_sheet("14. Verification")
        add_title(ws13, "Step 14 — Sensitivity verification dashboard")
        row_v = 3
        if dashboard:
            summary_rows = [
                ("Recommended winner", dashboard.get("winner_name", "")),
                ("Winner basis", dashboard.get("winner_basis", "")),
                ("Robust checks passed", f"{dashboard.get('robust_count', 0)} of {dashboard.get('scored_count', 0)}"),
                ("Overall status", dashboard.get("overall_label", "")),
            ]
            for k, v in summary_rows:
                ws13.cell(row_v, 1, k).font = Font(name="Times New Roman", bold=True, size=10)
                ws13.cell(row_v, 2, str(v)).font = BODY_FONT
                row_v += 1
            row_v += 1
            check_rows = []
            for check in dashboard.get("checks", []):
                metric = check.get("metric_pct")
                check_rows.append({
                    "Check": check.get("name", ""),
                    "Status": check.get("status_label", check.get("status", "")),
                    "Detail": check.get("detail", ""),
                    "Metric (%)": round(float(metric), 1) if metric is not None else "",
                })
            if check_rows:
                row_v = _write_df_to_sheet(
                    ws13, pd.DataFrame(check_rows), row_v,
                    HDR_FONT, HDR_FILL, HDR_ALIGN, BODY_FONT, BODY_ALIGN, BORDER,
                ) + 1
            if dashboard.get("summary"):
                ws13.cell(row_v, 1, "Summary").font = Font(name="Times New Roman", bold=True, size=10)
                ws13.cell(row_v + 1, 1, dashboard["summary"]).font = BODY_FONT
        else:
            ws13.cell(3, 1, "Verification dashboard not available.").font = BODY_FONT
        auto_width(ws13)

    # ── Sheet: Step 15 Analytics ──────────────────────────────────────────────
    analytics_parts = []
    cat_contrib = ss.get("export_cat_contrib")
    if cat_contrib is not None and not getattr(cat_contrib, "empty", True):
        analytics_parts.append(("Contribution analysis", cat_contrib))
    stakeholder = ss.get("export_stakeholder")
    if stakeholder is not None and not getattr(stakeholder, "empty", True):
        analytics_parts.append(("Stakeholder preference simulation", stakeholder))
    if analytics_parts or mr:
        ws14 = wb.create_sheet("15. Analytics")
        add_title(ws14, "Step 15 — Analytics (optional)")
        row_a = 3
        if analytics_parts:
            for title, df in analytics_parts:
                ws14.cell(row_a, 1, title).font = Font(
                    name="Times New Roman", bold=True, size=11, color="0D2B5E",
                )
                row_a += 1
                row_a = _write_df_to_sheet(
                    ws14, df, row_a,
                    HDR_FONT, HDR_FILL, HDR_ALIGN, BODY_FONT, BODY_ALIGN, BORDER,
                ) + 2
        else:
            ws14.cell(3, 1, "No analytics tools were run in this session.").font = BODY_FONT
        auto_width(ws14)

    # ── Sheet: Step 16 Decision Support ───────────────────────────────────────
    if mr:
        methods_ds = list(ss.sel_mcdm_methods) or list(mr.keys())
        winner_info = _resolve_overall_winner(names, mr, methods_ds)
        summary, strengths, weaknesses, profile = _build_decision_support_tables(winner_info)
        ws15 = wb.create_sheet("16. Decision Support")
        add_title(ws15, "Step 16 — Decision support")
        row_d = 3
        sections = [
            ("Overall recommendation", pd.DataFrame(summary)),
            ("Strengths", pd.DataFrame(strengths)),
            ("Weaknesses", pd.DataFrame(weaknesses)),
            ("Category score profile", pd.DataFrame(profile)),
        ]
        for title, df in sections:
            if df.empty:
                continue
            ws15.cell(row_d, 1, title).font = Font(
                name="Times New Roman", bold=True, size=11, color="0D2B5E",
            )
            row_d += 1
            row_d = _write_df_to_sheet(
                ws15, df, row_d,
                HDR_FONT, HDR_FILL, HDR_ALIGN, BODY_FONT, BODY_ALIGN, BORDER,
            ) + 2
        auto_width(ws15)

    # Finalise
    buf = io.BytesIO()
    wb.save(buf)
    buf.seek(0)
    return buf


with st.sidebar:
    st.markdown(
        f"<div style='margin-bottom:4px;'>"
        f"<span style='font-size:20px;font-weight:700;color:{_BRAND_NAVY};"
        f"font-family:{_FONT_CSS};letter-spacing:-0.02em;'>PRISM</span></div>"
        f"<p style='font-size:10pt;color:{_BRAND_MUTED};margin:0;line-height:1.4;"
        f"font-family:{_FONT_CSS};'>Performance Ranking via Integrated "
        f"Sustainability Metrics</p>"
        f"<span class='prism-sidebar-badge'>MCDM Assessment Tool</span>",
        unsafe_allow_html=True,
    )
    st.divider()

    step = st.session_state.step

    SECTIONS = {
        "Problem Definition": [1, 2, 3, 4, 5],
        "Indicator Processing": [6, 7, 8, 9],
        "Decision Aggregation": [10, 11, 12, 13],
        "Verification": [14],
        "Analytics": [15],
        "Decision Support": [16],
    }

    total_steps = len(STEP_LABELS)
    if step < 0:
        st.caption("Documentation")
        st.markdown(
            "<div class='prism-progress-wrap'>"
            "<div class='prism-progress-label'>"
            "<span>Assessment progress</span>"
            "<span class='prism-progress-pct'>—</span></div>"
            "<div class='prism-progress-track'>"
            "<div class='prism-progress-fill' style='width:0%'></div>"
            "</div>"
            "<p class='prism-progress-caption'>Reference material</p>"
            "</div>",
            unsafe_allow_html=True,
        )
    elif step == 0:
        st.caption("Landing page")
        st.markdown(
            "<div class='prism-progress-wrap'>"
            "<div class='prism-progress-label'>"
            "<span>Assessment progress</span>"
            "<span class='prism-progress-pct'>0%</span></div>"
            "<div class='prism-progress-track'>"
            "<div class='prism-progress-fill' style='width:0%'></div>"
            "</div>"
            "<p class='prism-progress-caption'>Ready to begin</p>"
            "</div>",
            unsafe_allow_html=True,
        )
    else:
        pct = min(step, total_steps) / total_steps if total_steps else 0
        pct_int = int(round(pct * 100))
        st.markdown(
            f"<div class='prism-progress-wrap'>"
            f"<div class='prism-progress-label'>"
            f"<span>Assessment progress</span>"
            f"<span class='prism-progress-pct'>{pct_int}%</span></div>"
            f"<div class='prism-progress-track'>"
            f"<div class='prism-progress-fill' style='width:{pct_int}%'></div>"
            f"</div>"
            f"<p class='prism-progress-caption'>"
            f"Step {min(step, total_steps)} of {total_steps}</p>"
            f"</div>",
            unsafe_allow_html=True,
        )

    for section, steps in SECTIONS.items():
        st.markdown(
            f"<p class='prism-section-head' style='font-size:10pt;font-weight:600;"
            f"color:{_BRAND_NAVY};text-transform:uppercase;letter-spacing:0.06em;"
            f"font-family:{_FONT_CSS};margin:10px 0 4px 0;'>{section}</p>",
            unsafe_allow_html=True,
        )
        for s in steps:
            if s >= len(STEP_LABELS) + 1:
                continue
            label = STEP_LABELS[s - 1]
            short = label.split(". ", 1)[1] if ". " in label else label
            if s < step:
                row_cls = "prism-step-row"
                check_cls = "prism-step-check done"
                check_mark = "&#10003;"
                label_cls = "prism-step-label done"
            elif s == step:
                row_cls = "prism-step-row current"
                check_cls = "prism-step-check current"
                check_mark = ""
                label_cls = "prism-step-label current"
            else:
                row_cls = "prism-step-row"
                check_cls = "prism-step-check pending"
                check_mark = ""
                label_cls = "prism-step-label pending"
            st.markdown(
                f"<div class='{row_cls}'>"
                f"<span class='{check_cls}'>{check_mark}</span>"
                f"<span class='{label_cls}'>{short}</span></div>",
                unsafe_allow_html=True,
            )

    st.divider()

    _reset_with_confirmation("sidebar", label="Reset")


# ============================================================================
# STEP 1 - PROCESSES (FIX 1: no example names pre-filled)
# ============================================================================

def landing_page():
    st.markdown(
        "<div class='prism-hero'>"
        "<h1>PRISM</h1>"
        "<p>Performance Ranking via Integrated Sustainability Metrics</p></div>",
        unsafe_allow_html=True,
    )

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(
            "<div class='prism-card'>"
            "<span class='prism-step-pill'>Ranking</span>"
            "<h4>Multi-method MCDM aggregation</h4>"
            "<p>TOPSIS, VIKOR, ELECTRE II, MULTIMOORA, and WASPAS "
            "combined through the Performance Stability Index (PSI) "
            "for robust compromise ranking.</p></div>",
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            "<div class='prism-card'>"
            "<span class='prism-step-pill'>Verification</span>"
            "<h4>Integrated robustness checks</h4>"
            "<p>Eight verification modules covering weight sensitivity, power-mean spectrum, "
            "normalisation, Monte Carlo uncertainty, bootstrap stability, "
            "and indicator-level propagation.</p></div>",
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            "<div class='prism-card'>"
            "<span class='prism-step-pill'>Reporting</span>"
            "<h4>Audit-ready outputs</h4>"
            "<p>Download a full Excel workbook at Step 16 covering inputs, "
            "weights, rankings, verification, and decision support for "
            "stakeholder communication.</p></div>",
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)

    st.markdown(
        "<div class='prism-framework'>"
        "<p class='prism-framework-heading'>PRISM framework architecture</p>"
        "<div class='prism-framework-level level-01'>"
        "<div class='prism-framework-level-title'>Level 01 — System definition</div>"
        "<div class='prism-framework-row'>"
        "<div class='prism-framework-box wide'>"
        "<strong>Define goal and scope</strong>"
        "<span class='sub'>Manufacturing routes, materials, end-use applications, "
        "system boundaries, functional units</span></div>"
        "<div class='prism-framework-arrow'>&#8596;</div>"
        "<div class='prism-framework-box wide'>"
        "<strong>Define indicators</strong>"
        "<span class='sub'>Alternatives, categories, and sustainability criteria</span>"
        "</div></div></div>"
        "<div class='prism-framework-level level-02'>"
        "<div class='prism-framework-level-title'>Level 02 — Indicator processing</div>"
        "<div class='prism-framework-flow'>"
        "<div class='prism-framework-box'>"
        "<strong>Decision matrix</strong>"
        "<span class='sub'>Environmental, economic, social, quality, productivity</span>"
        "</div><div class='prism-framework-arrow'>&#8594;</div>"
        "<div class='prism-framework-box'>"
        "<strong>Normalisation</strong>"
        "<span class='sub'>Linear sum-based (N2)</span></div>"
        "<div class='prism-framework-arrow'>&#8594;</div>"
        "<div class='prism-framework-box'>"
        "<strong>Intra-category weighting</strong>"
        "<span class='sub'>MEREC weights</span></div>"
        "<div class='prism-framework-arrow'>&#8594;</div>"
        "<div class='prism-framework-box'>"
        "<strong>Category scores</strong>"
        "<span class='sub'>&Sigma; MEREC weights &times; normalisation</span>"
        "</div></div>"
        "<div class='prism-framework-side'>"
        "<div class='prism-framework-box dashed'>"
        "<strong>Data quality assessment</strong></div>"
        "<div class='prism-framework-box dashed'>"
        "<strong>Correlation analysis</strong></div>"
        "<div class='prism-framework-box dashed'>"
        "<strong>Category selection for Level 03</strong></div>"
        "</div></div>"
        "<div class='prism-framework-level level-03'>"
        "<div class='prism-framework-level-title'>Level 03 — Decision aggregation</div>"
        "<div class='prism-framework-flow'>"
        "<div class='prism-framework-box'>"
        "<strong>Inter-category weighting</strong>"
        "<span class='sub'>Entropy, CRITIC, CILOS</span></div>"
        "<div class='prism-framework-arrow'>&#8594;</div>"
        "<div class='prism-framework-box'>"
        "<strong>Weight consolidation</strong>"
        "<span class='sub'>Generalised power mean consolidation (GPMC)</span></div>"
        "<div class='prism-framework-arrow'>&#8594;</div>"
        "<div class='prism-framework-box'>"
        "<strong>GPMC configuration selection</strong>"
        "<span class='sub'>Reference p* by minimum mean Hellinger distance</span></div>"
        "<div class='prism-framework-arrow'>&#8594;</div>"
        "<div class='prism-framework-box'>"
        "<strong>MCDM aggregation</strong>"
        "<span class='sub'>TOPSIS, VIKOR, ELECTRE II, MULTIMOORA, WASPAS</span>"
        "</div><div class='prism-framework-arrow'>&#8594;</div>"
        "<div class='prism-framework-box'>"
        "<strong>Compromise ranking</strong>"
        "<span class='sub'>Performance stability index (PSI)</span></div>"
        "</div>"
        "<div class='prism-framework-side'>"
        "<div class='prism-framework-box dashed'>"
        "<strong>Sensitivity and uncertainty analysis</strong>"
        "<span class='sub'>Weighting, normalisation, bootstrap, MCDM, rank reversal</span>"
        "</div>"
        "<div class='prism-framework-box dashed'>"
        "<strong>Category combination generation</strong>"
        "<span class='sub'>2<sup>n</sup>&nbsp;&minus;&nbsp;1 stakeholder combinations</span>"
        "</div>"
        "<div class='prism-framework-box dashed'>"
        "<strong>Decision support analytics</strong>"
        "<span class='sub'>Contribution, leave-one-out, simulation</span>"
        "</div></div></div></div>",
        unsafe_allow_html=True,
    )

    st.markdown(
        f"<p style='font-size:11pt;font-weight:600;color:{_BRAND_NAVY};"
        f"text-transform:uppercase;letter-spacing:0.05em;"
        f"font-family:{_FONT_CSS};margin-bottom:12px;'>Assessment workflow</p>",
        unsafe_allow_html=True,
    )
    w1, w2, w3, w4, w5 = st.columns(5)
    workflow = [
        ("1", "Define", "Alternatives, categories, indicators"),
        ("2", "Process", "MEREC, N2, category scores"),
        ("3", "Aggregate", "GPMC weights, p* selection, MCDM, PSI ranking"),
        ("4", "Verify", "Sensitivity and uncertainty analysis"),
        ("5", "Report & decide", "Decision support and Excel export"),
    ]
    for col, (num, lbl, sub) in zip([w1, w2, w3, w4, w5], workflow):
        with col:
            st.markdown(
                f"<div class='prism-workflow-step'>"
                f"<div class='num'>{num}</div>"
                f"<div class='lbl'>{lbl}</div>"
                f"<div class='sub'>{sub}</div></div>",
                unsafe_allow_html=True,
            )

    st.markdown("<div style='height:20px'></div>", unsafe_allow_html=True)

    st.markdown(
        "<div class='prism-about-panel'>"
        "<h3 class='prism-about-title'>About PRISM</h3>"
        "<p class='prism-about-body'>"
        "PRISM is an integrated multi-criteria decision-making framework "
        "for the comparative sustainability assessment of manufacturing "
        "alternatives. It combines intra-category weighting through MEREC, "
        "inter-category weighting and consolidation via Generalised Power Mean "
        "Consolidation (GPMC) with configuration selection of the reference power "
        "parameter p*, and multi-method MCDM aggregation producing a final "
        "compromise ranking through the Performance Stability Index (PSI)."
        "</p>"
        "<p class='prism-about-body'>"
        "The framework evaluates alternatives across five sustainability "
        "dimensions:"
        "</p>"
        "<div class='prism-dimension-row'>"
        "<span class='prism-dimension-pill'>Environmental</span>"
        "<span class='prism-dimension-pill'>Economic</span>"
        "<span class='prism-dimension-pill'>Social</span>"
        "<span class='prism-dimension-pill'>Quality</span>"
        "<span class='prism-dimension-pill'>Productivity</span>"
        "</div>"
        "<p class='prism-about-body'>"
        "An integrated verification and analytics layer provides robustness "
        "evidence to support rigorous, evidence-based decision-making."
        "</p>"
        "</div>",
        unsafe_allow_html=True,
    )

    st.markdown("<div style='height:20px'></div>", unsafe_allow_html=True)

    st.markdown("<div style='height:16px'></div>", unsafe_allow_html=True)
    col1, col2, col3 = st.columns([1, 1, 1])
    with col2:
        if st.button("Begin assessment", type="primary",
                     width="stretch", key="start_btn"):
            st.session_state.step = 1
            st.rerun()
    doc1, doc2 = st.columns(2)
    with doc1:
        if st.button("How to use", width="stretch", key="landing_how_to_use"):
            st.session_state.step = -1
            st.rerun()
    with doc2:
        if st.button("Method descriptions", width="stretch", key="landing_method_desc"):
            st.session_state.step = -2
            st.rerun()



def _sync_alternative_name_widgets(n, names):
    """Keep pname_* widget keys aligned when alternative count changes."""
    for i in range(n):
        key = f"pname_{i}"
        if key not in st.session_state:
            st.session_state[key] = names[i] if i < len(names) else ""
    for key in list(st.session_state.keys()):
        if key.startswith("pname_"):
            suffix = key[6:]
            if suffix.isdigit() and int(suffix) >= n:
                del st.session_state[key]


def step1():
    st.header("Step 1 - Define alternatives")

    n = st.slider("Number of alternatives", min_value=2, max_value=10,
                   value=st.session_state.n_proc, key="n_proc_slider",
                   help=FIELD_HELP["n_alternatives"])
    st.session_state.n_proc = n

    names = st.session_state.proc_names
    if len(names) < n:
        names = names + [""] * (n - len(names))
    elif len(names) > n:
        names = names[:n]
    st.session_state.proc_names = names
    _sync_alternative_name_widgets(n, names)

    st.subheader("Name each alternative")
    new_names = []
    for i in range(n):
        val = st.text_input(
            f"Alternative {i+1}",
            key=f"pname_{i}",
            placeholder="enter name",
            help=FIELD_HELP["alternative_name"],
        )
        new_names.append(val.strip())
    st.session_state.proc_names = new_names

    st.divider()
    if st.button("Next ->", type="primary"):
        final_names = [n.strip() if n.strip() else f"P{i+1}" for i, n in enumerate(new_names)]
        seen, dupes = set(), []
        for nm in final_names:
            if nm.casefold() in seen and nm not in dupes:
                dupes.append(nm)
            seen.add(nm.casefold())
        if dupes:
            st.error(f"Alternative names must be unique. Rename: {', '.join(dupes)}.")
        else:
            st.session_state.proc_names = final_names
            st.session_state.step = 2
            st.rerun()


def step2():
    st.header("Step 2 - Select assessment categories")

    cols = st.columns(len(CATEGORY_ORDER))
    for i, key in enumerate(CATEGORY_ORDER):
        cat = CATS[key]
        with cols[i]:
            checked = key in st.session_state.sel_cats
            new_val = st.checkbox(cat["label"], value=checked, key=f"catchk_{key}",
                                  help=FIELD_HELP["category"])
            if new_val:
                st.session_state.sel_cats.add(key)
            else:
                st.session_state.sel_cats.discard(key)

    st.divider()
    c1, c2 = st.columns(2)
    with c1:
        if st.button("<- Back"):
            st.session_state.step = 1
            st.rerun()
    with c2:
        if st.button("Next ->", type="primary"):
            if not st.session_state.sel_cats:
                st.error("Select at least one category.")
            else:
                st.session_state.step = 3
                st.rerun()


def step3():
    st.header("Step 3 - Add custom indicators (optional)")

    use_custom = st.radio(
        "Do you want to add any indicators beyond the predefined list?",
        ["No, use the predefined indicators only", "Yes, I want to add custom indicators"],
        index=0 if st.session_state.use_custom_indicators in (None, False) else 1,
        key="use_custom_radio",
        help=FIELD_HELP["use_custom"],
    )
    st.session_state.use_custom_indicators = use_custom.startswith("Yes")

    if st.session_state.use_custom_indicators:
        st.divider()
        st.subheader("How many custom indicators per category?")
        cats = ordered_sel_cats()
        cols = st.columns(len(cats))
        for i, ckey in enumerate(cats):
            cat = CATS[ckey]
            with cols[i]:
                cnt = st.number_input(
                    cat["label"], min_value=0, max_value=5,
                    value=st.session_state.custom_indicator_counts.get(ckey, 0),
                    key=f"customcnt_{ckey}",
                    help=FIELD_HELP["custom_count"],
                )
                st.session_state.custom_indicator_counts[ckey] = int(cnt)

        any_custom = any(v > 0 for v in st.session_state.custom_indicator_counts.values())
        if any_custom:
            st.divider()
            st.subheader("Define each custom indicator")
            for ckey in cats:
                n_custom = st.session_state.custom_indicator_counts.get(ckey, 0)
                if n_custom == 0:
                    continue
                cat = CATS[ckey]
                st.markdown(f"**{cat['label']}**")
                for ci in range(n_custom):
                    info = st.session_state.custom_indicators.get((ckey, ci), {})
                    c1, c2, c3 = st.columns([2, 1, 1])
                    with c1:
                        name = st.text_input(
                            f"Indicator name #{ci+1}", value=info.get("name", ""),
                            key=f"custname_{ckey}_{ci}", placeholder="e.g. Noise level",
                            help=FIELD_HELP["indicator_name"],
                        )
                    with c2:
                        unit = st.text_input(
                            "Unit", value=info.get("unit", ""),
                            key=f"custunit_{ckey}_{ci}", placeholder="e.g. dB",
                            help=FIELD_HELP["indicator_unit"],
                        )
                    with c3:
                        benefit = st.selectbox(
                            "Direction", ["Cost (lower better)", "Benefit (higher better)"],
                            index=1 if info.get("benefit", False) else 0,
                            key=f"custben_{ckey}_{ci}",
                            help=FIELD_HELP["indicator_direction"],
                        )
                    st.session_state.custom_indicators[(ckey, ci)] = {
                        "name": name.strip(), "unit": unit.strip() or "unit",
                        "benefit": benefit.startswith("Benefit"),
                    }
                st.write("")

    st.divider()
    c1, c2 = st.columns(2)
    with c1:
        if st.button("<- Back"):
            st.session_state.step = 2
            st.rerun()
    with c2:
        if st.button("Next ->", type="primary"):
            st.session_state.step = 4
            st.rerun()


def step4():
    st.header("Step 4 - Select units and enable indicators")

    disabled = st.session_state.get("disabled_indicators", set())

    for ckey in ordered_sel_cats():
        cat = CATS[ckey]
        st.markdown(
            f"<span style='background:{cat['bg']};color:{cat['color']};"
            f"padding:2px 10px;border-radius:12px;font-size:13px;font-weight:600;"
            f"font-family:Times New Roman,Tinos,Times,serif;'>"
            f"{cat['label']}</span>", unsafe_allow_html=True,
        )
        st.write("")

        # Column headers
        hc1, hc2, hc3, hc4 = st.columns([0.4, 2, 1.5, 1.5])
        with hc1: st.markdown("**Use**")
        with hc2: st.markdown("**Indicator**")
        with hc3: st.markdown("**Unit**")
        with hc4: st.markdown("**Custom unit**")

        for j, ind in enumerate(cat["indicators"]):
            key = f"{ckey}_{j}"
            is_enabled = (ckey, j) not in disabled
            current = st.session_state.sel_units.get(key, cat["default_units"][j])
            options = list(cat["unit_options"][j])
            is_preset = current in options
            display_options = options + [CUSTOM_SENTINEL]
            default_index = options.index(current) if is_preset else len(options)

            c1, c2, c3, c4 = st.columns([0.4, 2, 1.5, 1.5])
            with c1:
                enabled = st.checkbox(
                    "use", value=is_enabled,
                    key=f"ind_enabled_{ckey}_{j}",
                    label_visibility="collapsed",
                    help=FIELD_HELP["indicator_enable"],
                )
                if enabled:
                    disabled.discard((ckey, j))
                else:
                    disabled.add((ckey, j))
            with c2:
                if not enabled:
                    tnr_label(ind, color="#aaaaaa", strike=True)
                else:
                    tnr_label(ind)
            with c3:
                chosen = st.selectbox(
                    "unit", display_options, index=default_index,
                    key=f"unitsel_{key}", label_visibility="collapsed",
                    disabled=not enabled,
                    help=FIELD_HELP["unit_select"],
                )
            with c4:
                if chosen == CUSTOM_SENTINEL and enabled:
                    custom_val = st.text_input(
                        "custom unit", value=current if not is_preset else "",
                        key=f"unitcustom_{key}", label_visibility="collapsed",
                        placeholder="type unit",
                        help=FIELD_HELP["custom_unit"],
                    )
                    final_unit = custom_val.strip() or "unit"
                else:
                    final_unit = chosen if chosen != CUSTOM_SENTINEL else current
                    st.caption(" ")
            st.session_state.sel_units[key] = final_unit

        st.session_state.disabled_indicators = disabled
        st.divider()

    c1, c2 = st.columns(2)
    with c1:
        if st.button("<- Back"):
            st.session_state.step = 3
            st.rerun()
    with c2:
        if st.button("Next ->", type="primary"):
            # Validate at least 1 indicator per selected category
            errors = []
            disabled = st.session_state.get("disabled_indicators", set())
            for ckey in ordered_sel_cats():
                cat = CATS[ckey]
                enabled_count = sum(
                    1 for j in range(len(cat["indicators"]))
                    if (ckey, j) not in disabled
                ) + st.session_state.custom_indicator_counts.get(ckey, 0)
                if enabled_count < 1:
                    errors.append(f"{cat['label']}: at least one indicator must be enabled.")
            if errors:
                for e in errors:
                    st.error(e)
            else:
                _remap_indicator_values()
                # Clear any stale seed keys for step5 so editor rebuilds
                for k in [k for k in st.session_state if k.startswith("editor_seed_")]:
                    del st.session_state[k]
                st.session_state.step = 5
                st.rerun()


# ============================================================================
# STEP 5 - INDICATOR VALUES
# FIX 2: values no longer reset to zero. The data_editor's own widget state
# (keyed per category, in st.session_state[editor_key]) is the single
# source of truth across reruns. We only build a seed DataFrame the FIRST
# time the key appears in session_state; on every subsequent rerun
# Streamlit reuses the live widget state instead of overwriting it.
# ============================================================================

def step5():
    st.header("Step 5 - Enter indicator values")

    names = st.session_state.proc_names
    edit_cats = ordered_sel_cats()

    for ckey in edit_cats:
        cat = CATS[ckey]
        ind_names, ind_units, _ = get_full_indicators(ckey)

        st.markdown(
            f"<span style='background:{cat['bg']};color:{cat['color']};"
            f"padding:2px 10px;border-radius:12px;font-size:13px;font-weight:600;"
            f"font-family:Times New Roman,Tinos,Times,serif;'>"
            f"{cat['label']}</span>", unsafe_allow_html=True,
        )

        rows = [f"{ind_names[j]} ({ind_units[j]})" for j in range(len(ind_names))]
        editor_key = f"editor_{ckey}"
        seed_key = f"editor_seed_{ckey}"

        if seed_key not in st.session_state:
            seed = [[st.session_state.indicator_values.get((ckey, j, pi), 0.0)
                      for pi in range(len(names))] for j in range(len(ind_names))]
            st.session_state[seed_key] = pd.DataFrame(seed, index=rows, columns=names)
        st.session_state.setdefault("_value_layout", {})[ckey] = _indicator_ids(ckey)

        # column_config disables sort arrows on process name columns
        col_cfg = {name: st.column_config.NumberColumn(
            name, help=FIELD_HELP["indicator_value"],
        ) for name in names}
        edited = st.data_editor(
            st.session_state[seed_key],
            key=editor_key,
            width="stretch",
            column_config=col_cfg,
        )

        for j in range(len(ind_names)):
            for pi in range(len(names)):
                st.session_state.indicator_values[(ckey, j, pi)] = float(edited.iloc[j, pi])

        negatives = []
        for j in range(len(ind_names)):
            for pi in range(len(names)):
                val = float(edited.iloc[j, pi])
                if val < 0:
                    negatives.append({
                        "Indicator": ind_names[j],
                        "Alternative": names[pi],
                        "Value": val,
                    })
        if negatives:
            st.warning(
                f"Negative values detected in **{cat['label']}** — "
                "verify entries are correct before proceeding."
            )
            st.dataframe(
                pd.DataFrame(negatives),
                width="stretch",
                hide_index=True,
            )

        st.write("")

    value_fp = _indicator_values_fingerprint(edit_cats)
    if st.session_state.get("_outlier_ack_fp") != value_fp:
        st.session_state.outliers_acknowledged = False

    outliers = detect_indicator_outliers(edit_cats)
    if outliers:
        st.warning(
            "**Statistical outliers detected** — one or more values fall more than "
            f"{OUTLIER_SD_THRESHOLD:.0f} standard deviations from the indicator mean "
            "across alternatives. Review before proceeding."
        )
        st.dataframe(
            pd.DataFrame(outliers),
            width="stretch",
            hide_index=True,
        )
        ack = st.checkbox(
            "I have reviewed the flagged outliers and confirm they are correct",
            value=st.session_state.get("outliers_acknowledged", False),
            key="outlier_ack_cb",
        )
        st.session_state.outliers_acknowledged = ack
        if ack:
            st.session_state._outlier_ack_fp = value_fp

    # ── Save / Load Draft ────────────────────────────────────────────────────
    st.divider()
    dc1, dc2 = st.columns(2)
    with dc1:
        if st.button("💾 Save draft", key="save_draft_btn",
                     help="Saves all entered values in memory. Restores them if you navigate away."):
            # The editors' current values are copied into indicator_values on every
            # rerun; st.session_state["editor_<cat>"] only holds the widget's edit
            # record (a dict), not the table, so it can't be saved directly.
            draft = {}
            n_alt = len(names)
            for ckey in ordered_sel_cats():
                ind_names, _, _ = get_full_indicators(ckey)
                values = [[float(st.session_state.indicator_values.get((ckey, j, pi), 0.0))
                           for pi in range(n_alt)] for j in range(len(ind_names))]
                draft[ckey] = {"ids": _indicator_ids(ckey), "values": values}
            st.session_state["_step5_draft"] = draft
            st.success("Draft saved — values preserved across navigation.")
    with dc2:
        has_draft = "_step5_draft" in st.session_state
        if st.button("📂 Load draft", key="load_draft_btn",
                     disabled=not has_draft,
                     help="Restore previously saved values."):
            draft = st.session_state["_step5_draft"]
            n_alt = len(st.session_state.proc_names)
            for ckey, saved in draft.items():
                if ckey not in edit_cats:
                    continue
                ind_names, ind_units, _ = get_full_indicators(ckey)
                rows = [f"{ind_names[j]} ({ind_units[j]})"
                        for j in range(len(ind_names))]
                values = []
                for ind_id in _indicator_ids(ckey):
                    row = (saved["values"][saved["ids"].index(ind_id)]
                           if ind_id in saved["ids"] else [])
                    row = [float(v) for v in row[:n_alt]]
                    values.append(row + [0.0] * (n_alt - len(row)))
                df = pd.DataFrame(values, index=rows,
                                  columns=st.session_state.proc_names)
                st.session_state[f"editor_seed_{ckey}"] = df
                # Drop the old edit record so earlier cell edits are not
                # re-applied on top of the loaded values.
                st.session_state.pop(f"editor_{ckey}", None)
                for j in range(len(ind_names)):
                    for pi in range(n_alt):
                        st.session_state.indicator_values[(ckey, j, pi)] = values[j][pi]
            st.success("Draft loaded.")
            st.rerun()
        if not has_draft:
            st.caption("No draft saved yet.")
    st.divider()
    c1, c2 = st.columns(2)
    with c1:
        if st.button("<- Back"):
            st.session_state.step = 4
            st.rerun()
    with c2:
        if st.button("Next ->", type="primary"):
            non_positive = []
            for ckey in edit_cats:
                ind_names, _, _ = get_full_indicators(ckey)
                for j, iname in enumerate(ind_names):
                    for pi, pname in enumerate(names):
                        if st.session_state.indicator_values.get((ckey, j, pi), 0.0) <= 0:
                            non_positive.append(f"{iname} / {pname}")
            if non_positive:
                shown = ", ".join(non_positive[:6]) + (" …" if len(non_positive) > 6 else "")
                st.error(
                    f"{len(non_positive)} value(s) are 0 or negative ({shown}). MEREC weighting "
                    "and N2 normalisation need values greater than 0. Enter a small positive "
                    "number (e.g. 0.001) for a true zero."
                )
            elif outliers and not st.session_state.get("outliers_acknowledged"):
                st.error("Review flagged outliers before proceeding.")
            else:
                st.session_state.corr_acknowledged = False
                st.session_state.step = 6
                st.rerun()


def step_dqa():
    st.header("Step 6 - Data quality assessment")
    ss = st.session_state
    ss.setdefault("dqa_scores", {})

    st.markdown(
        "Score the data behind each indicator on the five pedigree-matrix criteria, from "
        "**1 (highest quality)** to **5 (lowest quality)**. The average is calculated for each "
        "indicator. The scores document data quality; they do not change the weights or rankings."
    )
    with st.expander("Scoring guide (pedigree matrix)", expanded=False):
        guide = pd.DataFrame(
            {f"{name} ({abbr})": DQA_GUIDE[name] for abbr, name in DQA_CRITERIA},
            index=pd.Index(DQA_SCORES, name="Score"),
        )
        st.dataframe(guide, width="stretch")

    # Editable scores: the base table is rebuilt only when the indicator list changes,
    # so entered values are not reset on each rerun.
    keys = []
    for ckey in ordered_sel_cats():
        ind_names, _, _ = get_full_indicators(ckey)
        keys += [(ckey, iname) for iname in ind_names]
    sig = tuple(keys)
    if ss.get("_dqa_sig") != sig:
        base = pd.DataFrame({
            "Category": [CATS[ck]["label"] for ck, _ in keys],
            "Indicator": [iname for _, iname in keys],
        })
        for ci, (abbr, _) in enumerate(DQA_CRITERIA):
            base[abbr] = pd.Series(
                [(ss.dqa_scores.get(k) or [None] * len(DQA_CRITERIA))[ci] for k in keys],
                dtype="float")  # missing scores (NaN) show as blank cells
        ss["_dqa_base"] = base
        ss["_dqa_sig"] = sig
        ss.pop("dqa_editor", None)

    col_cfg = {
        "Category": st.column_config.TextColumn("Category", disabled=True),
        "Indicator": st.column_config.TextColumn("Indicator", disabled=True),
    }
    for abbr, name in DQA_CRITERIA:
        col_cfg[abbr] = st.column_config.NumberColumn(
            abbr, help=f"{name}: whole number from 1 (highest quality) to 5 (lowest)",
            min_value=1, max_value=5, step=1, format="%d", required=False, width="small")
    st.markdown("**Enter scores**")
    edited = st.data_editor(
        ss["_dqa_base"], key="dqa_editor", column_config=col_cfg,
        hide_index=True, num_rows="fixed", width="stretch",
        height=min(33 * len(keys) + 42, 900))

    def _as_score(v):
        try:
            v = int(float(v))
        except (TypeError, ValueError):
            return None
        return v if v in DQA_SCORES else None

    for ri, k in enumerate(keys):
        ss.dqa_scores[k] = [_as_score(edited.iloc[ri][abbr]) for abbr, _ in DQA_CRITERIA]

    rows = dqa_rows()
    st.markdown(dqa_matrix_html(rows), unsafe_allow_html=True)

    st.divider()
    c1, c2 = st.columns(2)
    with c1:
        if st.button("<- Back", key="dqa_back"):
            ss.step = 5
            st.rerun()
    with c2:
        if st.button("Next ->", type="primary", key="dqa_next"):
            incomplete = [iname for _, iname, vals, _ in rows if any(v is None for v in vals)]
            if incomplete:
                n_missing = sum(v is None for _, _, vals, _ in rows for v in vals)
                shown = ", ".join(incomplete[:5]) + (" …" if len(incomplete) > 5 else "")
                st.error(f"{n_missing} score(s) still missing for {len(incomplete)} indicator(s): "
                         f"{shown}. Every indicator needs all five scores before continuing.")
            else:
                ss.step = 7
                st.rerun()


def step6():
    st.header("Step 7 - Within-category correlation analysis")

    names = st.session_state.proc_names
    n_proc = len(names)
    flagged_any = False

    for ckey in ordered_sel_cats():
        cat = CATS[ckey]
        ind_names, _, _ = get_full_indicators(ckey)
        n_ind = len(ind_names)

        st.markdown(
            f"<span style='background:{cat['bg']};color:{cat['color']};"
            f"padding:2px 10px;border-radius:12px;font-size:13px;font-weight:600;"
            f"font-family:Times New Roman,Tinos,Times,serif;'>"
            f"{cat['label']}</span>", unsafe_allow_html=True,
        )

        if n_ind < 2:
            st.info(
                "Correlation requires at least 2 indicators in this category — skipped."
            )
            continue
        if n_proc < 3:
            st.info(
                "Correlation requires at least 3 alternatives — skipped for this category."
            )
            continue

        raw = np.zeros((n_ind, n_proc))
        for j in range(n_ind):
            for pi in range(n_proc):
                raw[j, pi] = st.session_state.indicator_values.get((ckey, j, pi), 0.0)

        corr_mat = np.eye(n_ind)
        for a in range(n_ind):
            for b in range(n_ind):
                if a == b:
                    continue
                rho, _ = spearmanr(raw[a], raw[b])
                corr_mat[a, b] = rho if not np.isnan(rho) else 0.0

        df_corr = pd.DataFrame(corr_mat, index=ind_names, columns=ind_names).round(3)

        st.dataframe(df_corr, width="stretch")

        pairs_flagged = []
        for a in range(n_ind):
            for b in range(a + 1, n_ind):
                if abs(corr_mat[a, b]) > 0.8:
                    pairs_flagged.append((ind_names[a], ind_names[b], corr_mat[a, b]))

        if pairs_flagged:
            flagged_any = True
            for a, b, r in pairs_flagged:
                st.warning(f"**{a}** and **{b}** are highly correlated (rho = {r:.3f}).")

        st.write("")

    if flagged_any:
        st.info(
            "Highly correlated indicator pairs were found. This is shown for your "
            "awareness - both indicators remain in the analysis."
        )

    st.divider()
    c1, c2 = st.columns(2)
    with c1:
        if st.button("<- Back"):
            st.session_state.step = 6
            st.rerun()
    with c2:
        if st.button("Accept and proceed ->", type="primary"):
            st.session_state.corr_acknowledged = True
            compute_level2()
            st.session_state.step = 8
            st.rerun()


def compute_level2():
    n_proc = st.session_state.n_proc
    nm_data, n2_data, merec_w, cat_scores = {}, {}, {}, {}

    for ckey in ordered_sel_cats():
        ind_names, ind_units, benefits = get_full_indicators(ckey)
        n_ind = len(ind_names)

        raw = np.zeros((n_ind, n_proc))
        for j in range(n_ind):
            for pi in range(n_proc):
                raw[j, pi] = st.session_state.indicator_values.get((ckey, j, pi), 0.0)

        nm = np.zeros((n_ind, n_proc))
        n2 = np.zeros((n_ind, n_proc))
        for j in range(n_ind):
            nm[j] = merec_norm(raw[j], benefits[j])
            n2[j] = n2_norm(raw[j], benefits[j])

        w = merec_weights(nm)
        scores = (n2 * w[:, None]).sum(axis=0)

        nm_data[ckey] = nm
        n2_data[ckey] = n2
        merec_w[ckey] = w
        cat_scores[ckey] = scores

    st.session_state.nm_data = nm_data
    st.session_state.n2_data = n2_data
    st.session_state.merec_w = merec_w
    st.session_state.cat_scores = cat_scores
    st.session_state.computed = True


# ============================================================================
# STEP 8 - MEREC WEIGHTS
# FIX 4: only the single, final MEREC weight column is shown; per-process
# intermediate normalisation columns are no longer displayed.
# ============================================================================

def merec_weights_figure(cat_keys):
    """100% horizontal stacked bars of the within-category MEREC weights, one bar per
    category; each segment labelled with the indicator abbreviation and weight (%)."""
    ramp = ["#1F4E79", "#4A7FB5", "#8DB8DA", "#CFE2F0"]

    def _shades(n):
        if n <= len(ramp):
            return ramp[:n]
        cmap = mcolors.LinearSegmentedColormap.from_list("merec_blues", ramp)
        return [mcolors.to_hex(cmap(k / (n - 1))) for k in range(n)]

    def _text_on(hex_c):
        r, g, b = mcolors.to_rgb(hex_c)
        return "white" if 0.299 * r + 0.587 * g + 0.114 * b < 0.6 else "#1A202C"

    apply_mpl_style()
    n_cat = len(cat_keys)
    fig, ax = plt.subplots(figsize=(11, 0.9 * n_cat + 0.8))
    bar_h = 0.55
    for row, ckey in enumerate(cat_keys):
        y = n_cat - 1 - row
        ind_names, _, _ = get_full_indicators(ckey)
        pct = np.asarray(st.session_state.merec_w[ckey], dtype=float) * 100.0
        colours = _shades(len(ind_names))
        left = 0.0
        for j, ind in enumerate(ind_names):
            wdt = float(pct[j])
            ax.barh(y, wdt, left=left, height=bar_h, color=colours[j],
                    edgecolor="white", linewidth=1.0)
            cx, tc = left + wdt / 2, _text_on(colours[j])
            ab = ind_abbr(ind)
            if wdt >= 8:
                ax.text(cx, y + 0.08, ab, ha="center", va="center", fontsize=11, color=tc)
                ax.text(cx, y - 0.13, f"{wdt:.2f}%", ha="center", va="center",
                        fontsize=8.5, color=tc)
            elif wdt >= 3:
                ax.text(cx, y, ab, ha="center", va="center", fontsize=8, color=tc)
            left += wdt
        ax.text(0, y + bar_h / 2 + 0.06, CATS[ckey]["label"], ha="left", va="bottom",
                fontsize=13, fontweight="bold", color="#1A202C")

    ax.set_xlim(0, 100)
    ax.set_ylim(-0.5, n_cat - 0.5 + 0.35)
    ax.set_xticks(range(0, 101, 20))
    ax.set_xticklabels([f"{t}%" for t in range(0, 101, 20)], fontsize=12, color="#1A202C")
    ax.set_xlabel("Intra-category weight", fontsize=14, fontweight="bold", color="#1A202C")
    ax.set_yticks([])
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#1A202C")
    ax.tick_params(axis="x", colors="#1A202C")
    fig.tight_layout()
    return fig


def step7():
    st.header("Step 8 - MEREC weights")

    st.caption("Category scores use linear sum-based (N2) normalisation as the baseline. "
               "Its sensitivity to other normalisation methods is tested in Step 14, check 5.")

    cat_keys = ordered_sel_cats()
    mpl_show(merec_weights_figure(cat_keys), alt="Within-category MEREC weights")

    abbr_seen, table_rows = {}, []
    for ckey in cat_keys:
        ind_names, _, _ = get_full_indicators(ckey)
        w = st.session_state.merec_w[ckey]
        for j, ind in enumerate(ind_names):
            ab = ind_abbr(ind)
            abbr_seen.setdefault(ab, ind)
            table_rows.append([CATS[ckey]["label"], ind, ab, round(float(w[j]), 4)])
    st.caption("; ".join(f"{ab} = {ind}" for ab, ind in abbr_seen.items()))
    with st.expander("MEREC weights table", expanded=False):
        st.dataframe(pd.DataFrame(table_rows, columns=["Category", "Indicator", "Abbreviation",
                                                       "MEREC weight"]),
                     width="stretch", hide_index=True)

    st.divider()
    c1, c2 = st.columns(2)
    with c1:
        if st.button("<- Back"):
            st.session_state.step = 7
            st.rerun()
    with c2:
        if st.button("View category scores ->", type="primary"):
            st.session_state.step = 9
            st.rerun()


def _step8_category_radar_figure(names, cat_keys, cat_scores):
    """Build a Plotly radar chart: categories as axes, alternatives as traces."""
    theta = [CATS[c]["label"] for c in cat_keys]
    theta_closed = theta + [theta[0]]
    max_r = max(
        float(cat_scores[c][pi])
        for c in cat_keys
        for pi in range(len(names))
    ) or 1.0

    fig = go.Figure()
    for pi, name in enumerate(names):
        r = [float(cat_scores[c][pi]) for c in cat_keys]
        r_closed = r + [r[0]]
        color = PROC_COLORS[pi % len(PROC_COLORS)]
        hex_c = color.lstrip("#")
        rv, gv, bv = (int(hex_c[i:i + 2], 16) for i in (0, 2, 4))
        fig.add_trace(go.Scatterpolar(
            r=r_closed,
            theta=theta_closed,
            fill="toself",
            name=name,
            line=dict(color=color, width=2),
            fillcolor=f"rgba({rv},{gv},{bv},0.15)",
        ))
    fig.update_layout(
        polar=dict(
            radialaxis=dict(
                visible=True,
                range=[0, max_r * 1.05],
                tickfont=dict(size=9, family="Times New Roman"),
                gridcolor="rgba(0,0,0,0.1)",
            ),
            angularaxis=dict(tickfont=dict(size=10, family="Times New Roman")),
        ),
        legend=dict(
            orientation="h", yanchor="bottom", y=1.05,
            font=dict(family="Times New Roman"),
        ),
        height=480,
        margin=dict(l=60, r=60, t=60, b=40),
        paper_bgcolor="white",
        font=dict(family="Times New Roman", color="#0D2B5E"),
        hoverlabel=dict(font_family="Times New Roman"),
    )
    return fig


def step8():
    st.header("Step 9 - Category scores")

    names = st.session_state.proc_names
    cat_keys = ordered_sel_cats()
    cat_scores = st.session_state.cat_scores

    if len(cat_keys) == 1:
        ckey = cat_keys[0]
        cat = CATS[ckey]
        scores = cat_scores[ckey]
        apply_mpl_style()
        shorts = proc_short_labels(names)
        fig, ax = plt.subplots(figsize=(6, max(1.2, 0.45 * len(names))))
        ax.barh(shorts, scores, color=cat["color"], edgecolor="white")
        ax.set_xlim(0, max(scores) * 1.05)
        ax.tick_params(axis="both", labelsize=9)
        plt.tight_layout()
        mpl_show(fig)
    else:
        st.plotly_chart(
            _step8_category_radar_figure(names, cat_keys, cat_scores),
            width="stretch",
        )

    score_rows = []
    for pi, name in enumerate(names):
        row = {"Alternative": name}
        for ckey in cat_keys:
            row[CATS[ckey]["label"]] = round(float(cat_scores[ckey][pi]), 4)
        score_rows.append(row)
    st.dataframe(pd.DataFrame(score_rows), width="stretch",
                 hide_index=True)

    st.divider()
    c1, c2 = st.columns(2)
    with c1:
        if st.button("<- Back"):
            st.session_state.step = 8
            st.rerun()
    with c2:
        if st.button("Select for Level 3 ->", type="primary"):
            st.session_state.step = 10
            st.rerun()


def step9():
    st.header("Step 10 - Select categories for Level 3")

    cats = ordered_sel_cats()
    cols = st.columns(len(cats))
    for i, ckey in enumerate(cats):
        cat = CATS[ckey]
        with cols[i]:
            checked = ckey in st.session_state.l3_cats
            new_val = st.checkbox(cat["label"], value=checked, key=f"l3chk_{ckey}",
                                  help=FIELD_HELP["l3_category"])
            if new_val:
                st.session_state.l3_cats.add(ckey)
            else:
                st.session_state.l3_cats.discard(ckey)

    st.divider()
    c1, c2 = st.columns(2)
    with c1:
        if st.button("<- Back"):
            st.session_state.step = 9
            st.rerun()
    with c2:
        if st.button("Level 3 ->", type="primary"):
            if not st.session_state.l3_cats:
                st.error("Select at least one category.")
            else:
                st.session_state.step = 11
                st.rerun()


def step10():
    st.header("Step 11 - Category weighting methods")

    st.session_state.sel_weight_methods.discard("equal")
    options = {"entropy": "Entropy weights", "critic": "CRITIC weights", "cilos": "CILOS weights"}
    weight_help = {
        "entropy": FIELD_HELP["weight_entropy"],
        "critic": FIELD_HELP["weight_critic"],
        "cilos": FIELD_HELP["weight_cilos"],
    }
    for key, label in options.items():
        checked = key in st.session_state.sel_weight_methods
        new_val = st.checkbox(label, value=checked, key=f"wmchk_{key}",
                              help=weight_help[key])
        if new_val:
            st.session_state.sel_weight_methods.add(key)
        else:
            st.session_state.sel_weight_methods.discard(key)

    if st.session_state.sel_weight_methods:
        l3_cats = ordered_l3_cats()
        mat = np.array([st.session_state.cat_scores[c] for c in l3_cats])

        sets, labels = [], []
        if "entropy" in st.session_state.sel_weight_methods:
            sets.append(entropy_weights(mat)); labels.append("Entropy")
        if "critic" in st.session_state.sel_weight_methods:
            sets.append(critic_weights(mat)); labels.append("CRITIC")
        if "cilos" in st.session_state.sel_weight_methods:
            sets.append(cilos_weights(mat)); labels.append("CILOS")

        st.subheader("Generalised Power Mean Consolidation")
        if len(sets) > 1:
            ref = select_gpmc_p(sets)
            st.caption(
                "P_j(p) = ((1/m) · Σ_r w_rj^p)^(1/p), normalised so the weights sum to 1. "
                "The reference configuration p* is the power parameter whose consolidated weights "
                "have the smallest mean Hellinger distance to the individual weight vectors "
                f"(here p* = {fmt_p(ref['p_star'])}, D(p*) = {ref['D_star']:.4f}). "
                "The conventional cases p = −∞ (min), −1 (harmonic), 0 (geometric), 1 (arithmetic) "
                "and +∞ (max) are also tabulated and compared in Step 13, where the selection is "
                "shown in detail."
            )
            case_options = gpm_cases_for(sets)
            case_list = gpm_case_weights(sets)
            case_labels = [lab for lab, _ in case_list]
            prev = st.session_state.get("gpm_forward_label")
            idx0 = (case_labels.index(prev) if prev in case_labels
                    else case_labels.index(default_gpm_label(case_options)))
            rows = []
            for i, ckey in enumerate(l3_cats):
                row = [CATS[ckey]["label"]]
                row += [round(float(s_[i]), 4) for s_ in sets]
                row += [round(float(w_case[i]), 4) for _, w_case in case_list]
                rows.append(row)
            st.dataframe(pd.DataFrame(rows, columns=["Category"] + labels + case_labels),
                         width="stretch", hide_index=True)
            choice = st.selectbox(
                "Consolidation carried forward to Step 13 and the verification checks",
                case_labels, index=idx0, key="gpm_forward_select",
                help="The default is the reference configuration p*. Step 13 compares it with the "
                     "five conventional cases. The case chosen here supplies the single weight "
                     "vector used by the main results table, the PSI ranking and the verification checks.")
            sel_i = case_labels.index(choice)
            final_w = case_list[sel_i][1]
            st.session_state.gpm_forward_label = choice
            st.session_state.gpm_forward_p = float(case_options[sel_i][0])
        else:
            final_w = sets[0]
            st.session_state.gpm_forward_label = "Single method"
            st.session_state.gpm_forward_p = 1.0
            rows = []
            for i, ckey in enumerate(l3_cats):
                rows.append([CATS[ckey]["label"], round(float(sets[0][i]), 4), round(float(final_w[i]), 4)])
            st.dataframe(pd.DataFrame(rows, columns=["Category"] + labels + ["Final"]),
                         width="stretch", hide_index=True)
            st.caption("Only one weighting method selected - no consolidation applied.")
        st.session_state.final_cat_weights = final_w

    st.divider()
    c1, c2 = st.columns(2)
    with c1:
        if st.button("<- Back"):
            st.session_state.step = 10
            st.rerun()
    with c2:
        if st.button("Select MCDM ->", type="primary"):
            if not st.session_state.sel_weight_methods:
                st.error("Select at least one weighting method.")
            else:
                st.session_state.step = 12
                st.rerun()


def step11():
    st.header("Step 12 - Select MCDM methods")


    MCDM_FAMILIES = {
        "Distance-based": {
            "description": "Evaluate alternatives by distance from ideal or reference solutions.",
            "methods": {
                "topsis": ("TOPSIS", "Technique for Order of Preference by Similarity to Ideal Solution"),
            },
        },
        "Compromise-based": {
            "description": "Seek a compromise balancing group utility and individual regret.",
            "methods": {
                "vikor": ("VIKOR", "VIšekriterijumsko KOmpromisno Rangiranje"),
            },
        },
        "Outranking": {
            "description": "Compare alternatives pairwise using concordance and discordance.",
            "methods": {
                "electre": ("ELECTRE II", "ELimination Et Choix Traduisant la REalité II"),
            },
        },
        "Aggregation": {
            "description": "Combine weighted scores through mathematical aggregation functions.",
            "methods": {
                "waspas": ("WASPAS", "Weighted Aggregated Sum Product ASsessment"),
            },
        },
        "Multi-subordinate": {
            "description": "Aggregate multiple subordinate ranking models into one.",
            "methods": {
                "multimoora": ("MULTIMOORA", "Multi-Objective Optimisation by Ratio Analysis"),
            },
        },
    }

    families_selected = set()
    for family_name, family_data in MCDM_FAMILIES.items():
        with st.expander(family_name, expanded=True):
            st.caption(family_data["description"])
            for key, (short, full) in family_data["methods"].items():
                checked = key in st.session_state.sel_mcdm_methods
                new_val = st.checkbox(
                    f"{short} — {full}",
                    value=checked,
                    key=f"mmchk_{key}",
                    help=FIELD_HELP["mcdm_method"],
                )
                if new_val:
                    st.session_state.sel_mcdm_methods.add(key)
                    families_selected.add(family_name)
                else:
                    st.session_state.sel_mcdm_methods.discard(key)

    # Recount families after loop
    families_selected = set()
    for family_name, family_data in MCDM_FAMILIES.items():
        for key in family_data["methods"]:
            if key in st.session_state.sel_mcdm_methods:
                families_selected.add(family_name)

    n_selected = len(st.session_state.sel_mcdm_methods)



    st.divider()
    c1, c2 = st.columns(2)
    with c1:
        if st.button("<- Back"):
            st.session_state.step = 11
            st.rerun()
    with c2:
        if st.button("Calculate results ->", type="primary"):
            if n_selected == 0:
                st.error("Select at least one MCDM method.")
            else:
                st.session_state.step = 13
                st.rerun()



def _gpmc_D_figure(ref, labels):
    """D(p) over the whole p-axis (arctan scale) with the conventional cases and p*."""
    cp = np.asarray(ref["curve_p"], dtype=float)
    cD = np.asarray(ref["curve_D"], dtype=float)
    xs = [-1.0] + [_p_to_x(p) for p in cp] + [1.0]
    ys = [ref["D_minus_inf"]] + cD.tolist() + [ref["D_plus_inf"]]
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=xs, y=ys, mode="lines", line=dict(color="#0D2B5E", width=2), name="D(p)",
        customdata=[fmt_p(-1e6)] + [f"{p:g}" for p in cp] + [fmt_p(1e6)],
        hovertemplate="p = %{customdata}<br>D(p) = %{y:.4f}<extra></extra>"))
    case_x = [_p_to_x(p) for p, _ in GPM_CASES]
    fig.add_trace(go.Scatter(
        x=case_x, y=ref["case_D"], mode="markers", name="Conventional configurations",
        marker=dict(size=10, color="#8DB8DA", line=dict(color="#1F4E79", width=1.5)),
        text=[lab for _, lab in GPM_CASES],
        hovertemplate="%{text}<br>D(p) = %{y:.4f}<extra></extra>"))
    fig.add_trace(go.Scatter(
        x=[_p_to_x(ref["p_star"])], y=[ref["D_star"]], mode="markers", name="Reference p*",
        marker=dict(size=18, symbol="star", color="#E85C1A", line=dict(color="white", width=1)),
        hovertemplate=f"p* = {fmt_p(ref['p_star'])}<br>D(p*) = %{{y:.4f}}<extra></extra>"))
    ticks = [-1e6, -5, -2, -1, 0, 1, 2, 5, 1e6]
    fig.update_xaxes(tickvals=[_p_to_x(t) for t in ticks],
                     ticktext=["−∞", "−5", "−2", "−1", "0", "1", "2", "5", "+∞"],
                     title="Power parameter p (arctan scale)", showgrid=True, gridcolor="#E5E7EB",
                     zeroline=False)
    fig.update_yaxes(title="Mean Hellinger distance D(p)", showgrid=True, gridcolor="#E5E7EB",
                     zeroline=False)
    fig.update_layout(height=380, margin=dict(l=20, r=20, t=40, b=50), plot_bgcolor="white",
                      paper_bgcolor="white", font=dict(family="Times New Roman, Tinos, serif", size=13),
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5))
    return fig


def render_gpmc_selection(l3_cats, cat_scores):
    """Step 13: GPMC configuration selection (reference p*, Eqs 5.50–5.57)."""
    st.subheader("GPMC configuration selection")
    mat_cat = np.array([cat_scores[c] for c in l3_cats])
    wm = st.session_state.sel_weight_methods
    sets = selected_weight_sets(mat_cat, wm)
    if len(sets) < 2:
        st.info("Only one weighting method is selected in Step 11, so its weights are used "
                "directly and no consolidation configuration needs to be selected.")
        return
    method_names = gpmc_method_names(wm)
    ref = select_gpmc_p(sets)

    st.markdown(
        "The reference configuration of the generalised power mean consolidation (GPMC) is the power "
        "parameter *p\\** whose consolidated weight vector has the smallest mean Hellinger distance "
        f"to the {len(sets)} individual weight vectors ({', '.join(method_names)}). It supplies the "
        "single consolidated weight vector used for the PSI compromise ranking, while the five "
        "conventional configurations remain available for comparison.")
    with st.expander("Equations", expanded=False):
        st.latex(r"H_k(p)=\sqrt{\tfrac{1}{2}\sum_{c=1}^{C}\left(\sqrt{W_c(p)}-\sqrt{w_{kc}}\right)^2}"
                 r"\qquad 0\le H_k(p)\le 1")
        st.latex(r"D(p)=\frac{1}{K}\sum_{k=1}^{K}H_k(p)")
        st.latex(r"p^{*}=\underset{p\in[-\infty,+\infty]}{\arg\min}\;\left[\frac{1}{K}\sum_{k=1}^{K}"
                 r"\sqrt{\tfrac{1}{2}\sum_{c=1}^{C}\left(\sqrt{W_c(p)}-\sqrt{w_{kc}}\right)^2}\right]")
        st.latex(r"W_c^{*}=\frac{\left[\frac{1}{K}\sum_{k=1}^{K}w_{kc}^{\,p^{*}}\right]^{1/p^{*}}}"
                 r"{\sum_{d=1}^{C}\left[\frac{1}{K}\sum_{k=1}^{K}w_{kd}^{\,p^{*}}\right]^{1/p^{*}}}"
                 r"\qquad W_c^{*}\ge 0,\;\sum_{c=1}^{C}W_c^{*}=1")
        st.caption(
            "For p* = 0, −∞ and +∞ the geometric mean, minimum and maximum are used, followed by "
            f"normalisation. Zero-valued weights are raised to {GPMC_FLOOR:g} inside the power mean; "
            "the original weight vectors, zeros included, are the references in H_k(p). p* is found by "
            "a grid search refined with bounded Brent optimisation over progressively wider intervals, "
            "and the limits p = ±∞ are evaluated as well. This is a numerical approximation, not a "
            "guarantee of the global minimum.")

    fwd_label = st.session_state.get("gpm_forward_label", "")
    m1, m2, m3 = st.columns(3)
    m1.metric("Selected power parameter p*", fmt_p(ref["p_star"]))
    m2.metric("Mean Hellinger distance D(p*)", f"{ref['D_star']:.4f}")
    m3.metric("Carried forward to the rankings",
              "Reference p*" if fwd_label == REF_LABEL else fwd_label.split(" (")[0])
    if ref["degenerate"]:
        st.caption("All weighting methods give the same weights, so every configuration coincides "
                   "(p* is reported as 1).")
    if fwd_label and fwd_label != REF_LABEL:
        st.warning(f"Step 11 carries forward **{fwd_label}** instead of the reference p*, so the "
                   "rankings below use that configuration. Choose the reference in Step 11 to rank "
                   "with W*.")

    st.plotly_chart(_gpmc_D_figure(ref, method_names), width="stretch")

    cmp_df, w_df, stab_df = gpmc_selection_tables(ref, method_names, sets, l3_cats)
    st.markdown("**Mean Hellinger distance of each configuration**")
    st.dataframe(
        cmp_df.style.format(precision=4).apply(
            lambda r: ["background-color:#E8EEF7;font-weight:700" if r.name == 0 else "" for _ in r],
            axis=1),
        width="stretch", hide_index=True)
    st.markdown("**Reference consolidated category weights W\\***")
    st.dataframe(w_df, width="stretch", hide_index=True)
    with st.expander("Numerical stability of p*", expanded=False):
        st.dataframe(stab_df, width="stretch", hide_index=True)
        st.caption("The selected p* is the lowest D among the widest grid search and the two limits. "
                   "The lower-bound rows repeat the search with a different numerical floor for "
                   "zero-valued weights to show its influence on p*.")


def gpmc_selection_tables(ref, method_names, sets, l3_cats):
    """Tables for the GPMC configuration selection: configuration comparison (reference first),
    W* category weights, and numerical-stability rows."""
    rows = [{"Configuration": "Reference p*", "p": fmt_p(ref["p_star"]),
             **{f"H ({n})": round(float(h), 4) for n, h in zip(method_names, ref["H_star"])},
             "D(p)": ref["D_star"]}]
    for (p, lab), D, H in zip(GPM_CASES, ref["case_D"], ref["case_H"]):
        rows.append({"Configuration": lab, "p": fmt_p(p),
                     **{f"H ({n})": round(float(h), 4) for n, h in zip(method_names, H)},
                     "D(p)": float(D)})
    cmp_df = pd.DataFrame(rows)
    cmp_df["Rank by D"] = cmp_df["D(p)"].round(10).rank(method="min").astype(int)
    cmp_df["D(p)"] = cmp_df["D(p)"].round(4)

    w_rows = []
    for i, c in enumerate(l3_cats):
        row = {"Category": CATS[c]["label"]}
        row.update({n: round(float(s[i]), 4) for n, s in zip(method_names, sets)})
        row["W* (reference)"] = round(float(ref["W_star"][i]), 4)
        w_rows.append(row)

    stab = [{"Search": f"Grid {r['interval']}, step {r['step']:g}",
             "Lower bound": f"{r['floor']:g}", "p*": fmt_p(r["p"]), "D(p*)": f"{r['D']:.6f}",
             "At interval edge": "yes" if r.get("boundary") else ""} for r in ref["levels"]]
    stab += [{"Search": "Limit p = −∞ (min)", "Lower bound": f"{GPMC_FLOOR:g}", "p*": "−∞",
              "D(p*)": f"{ref['D_minus_inf']:.6f}", "At interval edge": ""},
             {"Search": "Limit p = +∞ (max)", "Lower bound": f"{GPMC_FLOOR:g}", "p*": "+∞",
              "D(p*)": f"{ref['D_plus_inf']:.6f}", "At interval edge": ""},
             {"Search": "Selected reference", "Lower bound": f"{GPMC_FLOOR:g}",
              "p*": fmt_p(ref["p_star"]), "D(p*)": f"{ref['D_star']:.6f}", "At interval edge": ""}]
    stab += [{"Search": f"Grid {r['interval']}, step {r['step']:g} + limits",
              "Lower bound": f"{r['floor']:g}", "p*": fmt_p(r["p"]), "D(p*)": f"{r['D']:.6f}",
              "At interval edge": ""} for r in ref["floor_rows"]]
    return cmp_df, pd.DataFrame(w_rows), pd.DataFrame(stab)


def gpmc_method_names(weight_methods):
    return [n for k, n in (("entropy", "Entropy"), ("critic", "CRITIC"), ("cilos", "CILOS"))
            if k in weight_methods]


def step12():
    st.header("Step 13 - Results")
    _invalidate_derived_results()

    names = st.session_state.proc_names
    n_proc = len(names)
    l3_cats = ordered_l3_cats()
    final_w = st.session_state.final_cat_weights
    cat_scores = st.session_state.cat_scores
    methods = list(st.session_state.sel_mcdm_methods)
    multi = len(methods) > 1

    weighted_mat = np.array([cat_scores[c] * final_w[i] for i, c in enumerate(l3_cats)])

    method_ranks = run_mcdm_suite(weighted_mat, final_w, methods)
    st.session_state.last_method_ranks = method_ranks

    # Store PSI scores for use in Check 7
    if multi:
        psi_stored = calc_psi(method_ranks, methods, 0.5)
        st.session_state["last_psi_scores"] = psi_stored.tolist()

    render_gpmc_selection(l3_cats, cat_scores)
    st.divider()

    st.subheader("MCDM rankings")
    st.caption(f"Category weights: {st.session_state.get('gpm_forward_label', '')}"
               + (f" (p* = {fmt_p(st.session_state.get('gpm_forward_p', 1.0))})"
                  if st.session_state.get("gpm_forward_label") == REF_LABEL else ""))

    cols = ["Alternative"] + [METHOD_LABELS[m] for m in methods]
    if multi:
        cols.append("PSI Rank (p=0.50)")
        psi_05 = calc_psi(method_ranks, methods, 0.5)
        psi_rank_05 = rank_with_ties(psi_05, ascending=False)

    rows = []
    for pi, name in enumerate(names):
        row = [name] + [int(method_ranks[m][pi]) for m in methods]
        if multi:
            row.append(int(psi_rank_05[pi]))
        rows.append(row)

    st.dataframe(pd.DataFrame(rows, columns=cols), width="stretch", hide_index=True)

    if not multi:
        st.info("The PSI dot plot needs at least two MCDM methods. Select more in Step 12.")
    if multi:
        st.divider()
        st.subheader("PSI dot plot across power-mean consolidations")
        st.markdown(
            "<p style='font-family:Times New Roman,serif;font-size:13px;"
            "color:#0D2B5E;margin:4px 0;text-align:center;'>"
            "<b>PSI</b><sub>i</sub> = "
            "<i>M</i><sub>i</sub><sup>p</sup> × "
            "<i>A</i><sub>i</sub><sup>(1−p)</sup> &nbsp;|&nbsp; "
            "<i>M</i><sub>i</sub> = 1 / <i>R̄</i><sub>i</sub> &nbsp;|&nbsp; "
            "<i>A</i><sub>i</sub> = 1 / (1 + <i>CV</i><sub>i</sub>) &nbsp;|&nbsp; "
            "<i>p</i> ∈ (0, 1)"
            "</p>",
            unsafe_allow_html=True,
        )

        p_val = st.slider("p (stability <-> performance)", min_value=0.01, max_value=0.99,
                           value=0.5, step=0.01, key="psi_p_slider",
                           help=FIELD_HELP["psi_p"])

        psi_vals = calc_psi(method_ranks, methods, p_val)
        psi_ranks = rank_with_ties(psi_vals, ascending=False)

        st.caption(f"PSI at the carried-forward weights ({st.session_state.get('gpm_forward_label', '')}) used in the table above.")
        bar_cols = st.columns(len(names))
        for i, name in enumerate(names):
            with bar_cols[i]:
                st.metric(name, f"{psi_vals[i]:.4f}", f"rank {psi_ranks[i]}")


        mat_cat = np.array([cat_scores[c] for c in l3_cats])
        gsets = selected_weight_sets(mat_cat, st.session_state.sel_weight_methods)
        if len(gsets) < 2:
            gsets = selected_weight_sets(mat_cat, {"entropy", "critic", "cilos"})
            st.info("Fewer than two weighting methods are selected in Step 11, so this comparison "
                    "uses Entropy, CRITIC and CILOS together.")
        if len(gsets) >= 2:
            case_list = gpm_case_weights(gsets)
            case_psi, case_rank, case_mr = [], [], []
            for hdr, w_case in case_list:
                wm = np.array([cat_scores[c] * w_case[i] for i, c in enumerate(l3_cats)])
                mr = run_mcdm_suite(wm, w_case, methods)
                psi_c = calc_psi(mr, methods, p_val)
                case_mr.append(mr)
                case_psi.append(np.asarray(psi_c, dtype=float))
                case_rank.append(rank_with_ties(psi_c, ascending=False))

            n_case = len(case_list)
            hdrs = [h for h, _ in case_list]
            fwd_label = st.session_state.get("gpm_forward_label")
            dot_colors = ["#2563EB", "#16A34A", "#EA580C", "#9333EA", "#0891B2",
                          "#DC2626", "#CA8A04", "#DB2777", "#4B5563", "#0D9488"]
            all_psi = np.concatenate(case_psi)
            pad = (all_psi.max() - all_psi.min() or 0.1) * 0.08
            fig = go.Figure()
            for ci, h in enumerate(hdrs):
                fig.add_trace(go.Scatter(
                    x=[case_psi[ci].min(), case_psi[ci].max()], y=[h, h], mode="lines",
                    line=dict(color="#D1D5DB", width=3), hoverinfo="skip", showlegend=False))
            for i, name in enumerate(names):
                fig.add_trace(go.Scatter(
                    x=[float(case_psi[ci][i]) for ci in range(n_case)], y=hdrs,
                    mode="markers+text", name=name,
                    text=[str(int(case_rank[ci][i])) for ci in range(n_case)],
                    textposition="middle center", textfont=dict(color="white", size=12),
                    marker=dict(size=26, color=dot_colors[i % len(dot_colors)],
                                line=dict(color="white", width=1.5)),
                    customdata=[[int(case_rank[ci][i])] for ci in range(n_case)],
                    hovertemplate=(f"<b>{name}</b><br>%{{y}}<br>PSI %{{x:.4f}}"
                                   "<br>PSI rank %{customdata[0]}<extra></extra>")))
            fig.update_yaxes(categoryorder="array", categoryarray=hdrs[::-1], tickvals=hdrs,
                             ticktext=[f"<b>{h}</b>" if h == fwd_label else h for h in hdrs],
                             showgrid=False, automargin=True)
            fig.update_xaxes(range=[all_psi.min() - pad, all_psi.max() + pad],
                             title=f"PSI score at p = {p_val:.2f}  (number in dot = PSI rank)",
                             showgrid=True, gridcolor="#E5E7EB", zeroline=False)
            fig.update_layout(
                height=150 + 62 * n_case, margin=dict(l=20, r=20, t=50, b=50),
                plot_bgcolor="white", paper_bgcolor="white",
                font=dict(family="Times New Roman, Tinos, serif", size=13),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5))
            st.plotly_chart(fig, width="stretch")
            st.caption("Bold row = consolidation carried forward from Step 11 (used in the table above).")

            hdrs = [h for h, _ in case_list]
            rank_df = pd.DataFrame(
                {"Alternative": names, **{h: [int(r) for r in case_rank[ci]]
                                         for ci, h in enumerate(hdrs)}})
            st.markdown("**PSI rank under each consolidation case**")
            st.dataframe(rank_df, width="stretch", hide_index=True)
            with st.expander("PSI scores and MCDM ranks under each case"):
                psi_df = pd.DataFrame(
                    {"Alternative": names, **{h: [round(float(v), 4) for v in case_psi[ci]]
                                             for ci, h in enumerate(hdrs)}})
                st.markdown("PSI scores")
                st.dataframe(psi_df, width="stretch", hide_index=True)
                mr_rows = []
                for ci, h in enumerate(hdrs):
                    for m in methods:
                        row = {"Case": h, "Method": METHOD_LABELS[m]}
                        for pi, name in enumerate(names):
                            row[name] = int(case_mr[ci][m][pi])
                        mr_rows.append(row)
                st.markdown("MCDM ranks")
                st.dataframe(pd.DataFrame(mr_rows), width="stretch", hide_index=True)

        st.divider()
        st.subheader("Ranking across category combinations")

        _cs_mat = np.array([cat_scores[c] for c in l3_cats])
        _multi_w = len(selected_weight_sets(_cs_mat, st.session_state.sel_weight_methods)) > 1
        combo_power = None
        ccol1, ccol2 = st.columns(2)
        with ccol1:
            combo_p = st.slider("p for combination view", min_value=0.0, max_value=1.0,
                                 value=0.5, step=0.01, key="combo_p_slider",
                                 help=FIELD_HELP["combo_p"])
        with ccol2:
            if _multi_w:
                _case_opts = gpm_cases_for(selected_weight_sets(_cs_mat, st.session_state.sel_weight_methods))
                _case_labels = [lab for _, lab in _case_opts]
                _fwd = st.session_state.get("gpm_forward_label")
                _idx = (_case_labels.index(_fwd) if _fwd in _case_labels
                        else _case_labels.index(default_gpm_label(_case_opts)))
                _choice = st.selectbox(
                    "Power mean for weight consolidation", _case_labels, index=_idx,
                    key="combo_gpm_select",
                    help="The selected weights (Entropy, CRITIC, CILOS) are re-derived inside every category "
                         "combination and consolidated with this power mean before the MCDM "
                         "methods and PSI are applied.")
                combo_power = dict((lab, pp) for pp, lab in _case_opts)[_choice]
        if combo_power is not None:
            st.caption(f"Weights inside each combination: the selected weighting methods consolidated with {_choice}.")

        combos = get_combinations(l3_cats)
        cat_initial = {c: CAT_SHORT.get(c, CATS[c]["label"][:1]) for c in l3_cats}
        combo_labels = ["+".join(cat_initial[c] for c in combo) for combo in combos]

        rank_grid = np.zeros((n_proc, len(combos)), dtype=int)
        for ci, combo in enumerate(combos):
            if len(combo) == 1:
                rank_grid[:, ci] = rank_with_ties(cat_scores[combo[0]], ascending=False)
            else:
                sub_mat = np.array([cat_scores[c] for c in combo])
                if combo_power is None:
                    sub_w = get_category_weights(sub_mat, st.session_state.sel_weight_methods)
                else:
                    sub_w = gpm_consolidate(
                        selected_weight_sets(sub_mat, st.session_state.sel_weight_methods),
                        combo_power)
                sub_weighted = sub_mat * sub_w[:, None]
                sub_ranks = run_mcdm_suite(sub_weighted, sub_w, methods)
                psi_combo = calc_psi(sub_ranks, methods, combo_p)
                rank_grid[:, ci] = rank_with_ties(psi_combo, ascending=False)

        apply_mpl_style()
        n_combos_b = len(combos)
        # Jitter overlapping points slightly so all are visible
        jitter_step = 0.12
        fig_combo = go.Figure()
        for pi, name in enumerate(names):
            offset = (pi - (len(names)-1)/2) * jitter_step
            x_jit = [ci + offset for ci in range(n_combos_b)]
            hover = [
                f"<b>{name}</b><br>Combination: {combo_labels[ci]}<br>Rank: {rank_grid[pi, ci]}"
                for ci in range(n_combos_b)
            ]
            fig_combo.add_trace(go.Scatter(
                x=x_jit,
                y=rank_grid[pi, :],
                mode="markers",
                name=name,
                marker=dict(size=9, symbol="square",
                            color=PROC_COLORS[pi % len(PROC_COLORS)]),
                hovertemplate="%{customdata}<extra></extra>",
                customdata=hover,
            ))
        fig_combo.update_layout(
            xaxis=dict(
                tickmode="array",
                tickvals=list(range(n_combos_b)),
                ticktext=combo_labels,
                tickangle=-90,
                tickfont=dict(size=9, family="Times New Roman"),
                title="Category combination",
                title_font=dict(family="Times New Roman", color="#0D2B5E"),
            ),
            yaxis=dict(
                title="Rank",
                autorange="reversed",
                dtick=1, tick0=1,
                range=[0.5, n_proc + 0.5],
                gridcolor="rgba(0,0,0,0.1)",
                gridwidth=1,
                griddash="dash",
                title_font=dict(family="Times New Roman", color="#0D2B5E"),
                tickfont=dict(family="Times New Roman"),
            ),
            legend=dict(orientation="h", yanchor="bottom", y=1.02,
                        font=dict(family="Times New Roman")),
            height=420,
            margin=dict(l=10, r=10, t=40, b=120),
            plot_bgcolor="white",
            paper_bgcolor="white",
            font=dict(family="Times New Roman", color="#0D2B5E"),
            hoverlabel=dict(font_family="Times New Roman"),
        )
        st.plotly_chart(fig_combo, width="stretch")

        n_combos_total = len(combos)

        # Only offer the PSI-combo tie-breaker if the headline PSI ranking
        # (p = 0.50, shown in the MCDM rankings table at the top of this step)
        # actually has more than one alternative sharing rank 1.
        top_tie_count = int(np.sum(psi_rank_05 == psi_rank_05.min()))
        if top_tie_count > 1:
            st.divider()
            st.subheader("Tie-breaker: PSI-combo (recursive PSI across category combinations)")
            tied_top_names = ", ".join(names[i] for i in range(n_proc) if psi_rank_05[i] == psi_rank_05.min())
            st.markdown(
                "<p style='font-family:Times New Roman,serif;font-size:13px;"
                "color:#0D2B5E;margin:4px 0;text-align:center;'>"
                f"The headline PSI ranking (p = 0.50) is tied for rank 1 between "
                f"<b>{tied_top_names}</b>. The PSI equation can be applied a second "
                "time — using each alternative's rank across the "
                f"{n_combos_total} category combinations above as the input set, "
                "in place of the ranks from the individual MCDM methods — to break the tie."
                "</p>",
                unsafe_allow_html=True,
            )
            st.markdown(
                "<p style='font-family:Times New Roman,serif;font-size:13px;"
                "color:#0D2B5E;margin:4px 0;text-align:center;'>"
                "<b>PSI</b><sup>combo</sup><sub>i</sub> = "
                "<i>M</i><sub>i</sub><sup>p</sup> × "
                "<i>A</i><sub>i</sub><sup>(1−p)</sup> &nbsp;|&nbsp; "
                "<i>M</i><sub>i</sub> = 1 / <i>R̄</i><sup>combo</sup><sub>i</sub> &nbsp;|&nbsp; "
                "<i>A</i><sub>i</sub> = 1 / (1 + <i>CV</i><sup>combo</sup><sub>i</sub>) &nbsp;|&nbsp; "
                f"ranks drawn from all {n_combos_total} category combinations"
                "</p>",
                unsafe_allow_html=True,
            )

            psi_combo_p = st.slider("p for PSI-combo tie-breaker", min_value=0.01, max_value=0.99,
                                     value=0.5, step=0.01, key="psi_combo_p_slider",
                                     help=FIELD_HELP["psi_combo_p"])

            combo_rank_dict = {ci: rank_grid[:, ci] for ci in range(n_combos_total)}
            combo_keys_list = list(range(n_combos_total))
            psi_combo_scores = calc_psi(combo_rank_dict, combo_keys_list, psi_combo_p)
            psi_combo_ranks = rank_with_ties(psi_combo_scores, ascending=False)
            st.session_state["last_psi_combo_scores"] = psi_combo_scores.tolist()
            st.session_state["last_psi_combo_ranks"] = psi_combo_ranks.tolist()
            st.session_state["last_psi_combo_p"] = float(psi_combo_p)

            combo_bar_cols = st.columns(len(names))
            for i, name in enumerate(names):
                with combo_bar_cols[i]:
                    st.metric(name, f"{psi_combo_scores[i]:.4f}", f"rank {psi_combo_ranks[i]}")

            winner_idx = int(np.argmin(psi_combo_ranks))
            n_leaders = int(np.sum(psi_combo_ranks == psi_combo_ranks.min()))
            if n_leaders == 1:
                st.success(f"**Overall winner (PSI-combo tie-breaker):** {names[winner_idx]}")
            else:
                tied_names = ", ".join(names[i] for i in range(n_proc) if psi_combo_ranks[i] == psi_combo_ranks.min())
                st.warning(f"PSI-combo tie-breaker still balanced between: {tied_names}")
        else:
            st.session_state.pop("last_psi_combo_scores", None)
            st.session_state.pop("last_psi_combo_ranks", None)
            st.session_state.pop("last_psi_combo_p", None)

    st.divider()
    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        if st.button("<- Back"):
            st.session_state.step = 12
            st.rerun()
    with c2:
        if st.button("Verification (optional) ->"):
            st.session_state.step = 14
            st.rerun()
    with c3:
        if st.button("Analytics ->"):
            st.session_state.step = 15
            st.rerun()
    with c4:
        if st.button("Decision support ->", type="primary"):
            st.session_state.step = 16
            st.rerun()
    with c5:
        _reset_with_confirmation("step12")


# ============================================================================
# STEP 14 - VERIFICATION (optional)
# ============================================================================

@with_gpm_picker("rr")
def validation_rank_reversal():
    st.subheader("4. Rank-reversal test")
    
    names = st.session_state.proc_names
    n_proc = len(names)
    l3_cats = ordered_l3_cats()
    sel_weight_methods = st.session_state.sel_weight_methods
    sel_mcdm_methods = list(st.session_state.sel_mcdm_methods) or ALL_MCDM_KEYS
    method_ranks = baseline_method_ranks(sel_mcdm_methods)

    if n_proc < 3:
        st.warning("Rank-reversal test requires at least 3 alternatives (you currently have 2).")
        return

    p_val = st.slider("p value (PSI)", min_value=0.0, max_value=1.0,
                       value=0.5, step=0.01, key="rr_p_slider",
                       help=FIELD_HELP["psi_p"])

    excluded = st.multiselect(
        "Select alternative(s) to temporarily exclude",
        options=names,
        default=[],
        key="rr_exclude",
        help=FIELD_HELP["rr_exclude"],
    )

    if not excluded:
        return

    keep_idx = [i for i, n in enumerate(names) if n not in excluded]
    keep_names = [names[i] for i in keep_idx]

    if len(keep_idx) < 2:
        st.warning("At least 2 alternatives must remain after exclusion.")
        return

    # --- Baseline ranks for the kept alternatives ---
    multi = len(sel_mcdm_methods) > 1
    base_method_ranks_kept = {}
    for m in sel_mcdm_methods:
        if m in method_ranks:
            # Re-rank among kept subset only (to get correct relative positions)
            scores_kept = np.array([method_ranks[m][i] for i in keep_idx], dtype=float)
            base_method_ranks_kept[m] = rank_with_ties(scores_kept, ascending=True)

    if multi and base_method_ranks_kept:
        base_psi_kept = calc_psi(base_method_ranks_kept, sel_mcdm_methods, p_val)
        base_psi_rank_kept = rank_with_ties(base_psi_kept, ascending=False)

    # --- Perturbed pipeline: re-run full PRISM on kept alternatives only ---
    # Rebuild category scores from raw indicator values, restricted to kept_idx
    cat_scores_pert = {}
    for ckey in l3_cats:
        ind_names, ind_units, benefits = get_full_indicators(ckey)
        n_ind = len(ind_names)
        raw_full = np.zeros((n_ind, n_proc))
        for j in range(n_ind):
            for pi in range(n_proc):
                raw_full[j, pi] = st.session_state.indicator_values.get((ckey, j, pi), 0.0)
        raw_kept = raw_full[:, keep_idx]
        # MEREC norm + weights on reduced set
        nm = np.zeros_like(raw_kept)
        n2 = np.zeros_like(raw_kept)
        for j in range(n_ind):
            nm[j] = merec_norm(raw_kept[j], benefits[j])
            n2[j] = n2_norm(raw_kept[j], benefits[j])
        w_ind = merec_weights(nm)
        cat_scores_pert[ckey] = (n2 * w_ind[:, None]).sum(axis=0)

    mat_pert = np.array([cat_scores_pert[c] for c in l3_cats])
    w_cat_pert = get_category_weights(mat_pert, sel_weight_methods)
    weighted_mat_pert = mat_pert * w_cat_pert[:, None]
    ranks_pert = run_mcdm_suite(weighted_mat_pert, w_cat_pert, sel_mcdm_methods)

    if multi:
        psi_pert = calc_psi(ranks_pert, sel_mcdm_methods, p_val)
        psi_rank_pert = rank_with_ties(psi_pert, ascending=False)

    # --- Build comparison table ---
    cols_table = ["Alternative"]
    for m in sel_mcdm_methods:
        cols_table += [f"{METHOD_LABELS[m]} (baseline)", f"{METHOD_LABELS[m]} (reduced)"]
    if multi:
        cols_table += [f"PSI Rank (baseline, p={p_val:.2f})", f"PSI Rank (reduced, p={p_val:.2f})"]

    rows_table = []
    reversal_found = False
    for idx_out, i in enumerate(keep_idx):
        row = [keep_names[idx_out]]
        method_reversal = False
        for m in sel_mcdm_methods:
            base_r = int(base_method_ranks_kept[m][idx_out]) if m in base_method_ranks_kept else "—"
            pert_r = int(ranks_pert[m][idx_out])
            row += [base_r, pert_r]
            if base_r != pert_r:
                method_reversal = True
        if multi:
            base_psi_r = int(base_psi_rank_kept[idx_out]) if base_method_ranks_kept else "—"
            pert_psi_r = int(psi_rank_pert[idx_out])
            row += [base_psi_r, pert_psi_r]
            if base_psi_r != pert_psi_r:
                method_reversal = True
        if method_reversal:
            reversal_found = True
        rows_table.append(row)

    df_compare = pd.DataFrame(rows_table, columns=cols_table)
    st.session_state["export_rank_reversal"] = {
        "excluded": excluded, "df": df_compare
    }

    st.markdown(
        f"**Excluded:** {', '.join(excluded)}  |  "
        f"**Remaining:** {', '.join(keep_names)}  |  p = {p_val:.2f}"
    )
    st.dataframe(df_compare, width="stretch", hide_index=True)

    if reversal_found:
        st.markdown(
            '<div style="background:#FFF8E1;border-left:3px solid #D97706;'
            'padding:8px 12px;border-radius:4px;margin:6px 0;'
            'font-family:Times New Roman,Tinos,Times,serif;color:#7B5800;font-size:13px;">'
            '⚠️ Rank-reversal detected: one or more alternatives changed position after exclusion.'
            '</div>', unsafe_allow_html=True)

        st.markdown("**Why did this happen? — GPM weight changes upon exclusion**")
        st.markdown(
            "<p style='font-family:Times New Roman,Tinos,serif;font-size:12px;color:#555;'>"
            "PRISM computes MEREC and GPM weights from the performance data of "
            "<b>all alternatives simultaneously</b>. When an alternative is removed, "
            "the normalised indicator values change → MEREC weights change → "
            "category scores change → Entropy and CRITIC weights change → "
            "GPM consolidated weights change → rankings change. "
            "This is an inherent property of data-driven objective weighting — "
            "not a framework deficiency.</p>",
            unsafe_allow_html=True,
        )

        # Show GPM weight change table
        w_full = current_final_weights()
        l3_cats_rr = ordered_l3_cats()
        rows_w = []
        for ci, ckey in enumerate(l3_cats_rr):
            rows_w.append({
                "Category": CATS[ckey]["label"],
                "GPM weight (all alternatives)": round(float(w_full[ci]), 4),
                "GPM weight (after exclusion)":  round(float(w_cat_pert[ci]), 4),
                "Δ Change": f"{float(w_cat_pert[ci]-w_full[ci]):+.4f}",
            })
        st.dataframe(pd.DataFrame(rows_w), width="stretch", hide_index=True)
        st.caption(
            "Categories with the largest Δ Change drove the rank reversal. "
            "This is expected behaviour of objective weighting — weights are "
            "recalculated from the remaining alternatives' data."
        )
    else:
        st.success(
            "✅ No rank-reversal detected: the relative ranking of the remaining alternatives "
            "is identical to their baseline positions. The result is robust to the exclusion "
            f"of {', '.join(excluded)}."
        )

    



@with_gpm_picker("norm")
def validation_normalisation_sensitivity():
    st.subheader("5. Normalisation sensitivity")
    
    names = st.session_state.proc_names
    l3_cats = ordered_l3_cats()
    sel_weight_methods = st.session_state.sel_weight_methods
    sel_mcdm_methods = list(st.session_state.sel_mcdm_methods) or ALL_MCDM_KEYS
    method_ranks = baseline_method_ranks(sel_mcdm_methods)
    multi = len(sel_mcdm_methods) > 1

    # --- Alternative normalisation functions ---
    def minmax_norm(vals, benefit):
        vals = np.asarray(vals, dtype=float)
        mn, mx = vals.min(), vals.max()
        rng = (mx - mn) or 1.0
        if benefit:
            return (vals - mn) / rng
        else:
            return (mx - vals) / rng

    def vector_norm(vals, benefit):
        vals = np.asarray(vals, dtype=float)
        denom = np.sqrt(np.sum(vals ** 2)) or 1.0
        normed = vals / denom
        if benefit:
            return normed
        else:
            mx = normed.max() or 1.0
            return mx - normed

    NORM_OPTIONS = {
        "Min-max": minmax_norm,
        "Vector": vector_norm,
        "Linear sum (baseline)": n2_norm,
    }

    alt_norm_label = st.selectbox(
        "Alternative normalisation method",
        [k for k in NORM_OPTIONS if k != "Linear sum (baseline)"],
        key="norm_sens_select",
        help=FIELD_HELP["alt_norm"],
    )
    p_val = st.slider("p value (PSI)", min_value=0.0, max_value=1.0,
                       value=0.5, step=0.01, key="norm_sens_p_slider",
                       help=FIELD_HELP["psi_p"])

    alt_norm_func = NORM_OPTIONS[alt_norm_label]

    # --- Baseline ranks (from session state) ---
    base_psi_rank = None
    if multi and method_ranks:
        base_psi = calc_psi(method_ranks, sel_mcdm_methods, p_val)
        base_psi_rank = rank_with_ties(base_psi, ascending=False)

    # --- Alternative pipeline ---
    cat_scores_alt = {}
    for ckey in l3_cats:
        ind_names, ind_units, benefits = get_full_indicators(ckey)
        n_ind = len(ind_names)
        raw, _ = get_raw_matrix(ckey)
        # MEREC-norm + weights unchanged
        nm = np.zeros_like(raw)
        for j in range(n_ind):
            nm[j] = merec_norm(raw[j], benefits[j])
        w_ind = merec_weights(nm)
        # Swap N2 for chosen normalisation
        alt_n = np.zeros_like(raw)
        for j in range(n_ind):
            alt_n[j] = alt_norm_func(raw[j], benefits[j])
        cat_scores_alt[ckey] = (alt_n * w_ind[:, None]).sum(axis=0)

    mat_alt = np.array([cat_scores_alt[c] for c in l3_cats])
    w_cat_alt = get_category_weights(mat_alt, sel_weight_methods)
    weighted_mat_alt = mat_alt * w_cat_alt[:, None]
    ranks_alt = run_mcdm_suite(weighted_mat_alt, w_cat_alt, sel_mcdm_methods)

    alt_psi_rank = None
    if multi:
        psi_alt = calc_psi(ranks_alt, sel_mcdm_methods, p_val)
        alt_psi_rank = rank_with_ties(psi_alt, ascending=False)

    # --- Comparison table ---
    cols_table = ["Alternative"]
    for m in sel_mcdm_methods:
        cols_table += [f"{METHOD_LABELS[m]} (linear-sum baseline)", f"{METHOD_LABELS[m]} ({alt_norm_label})"]
    if multi:
        cols_table += [f"PSI Rank (linear sum, p={p_val:.2f})", f"PSI Rank ({alt_norm_label}, p={p_val:.2f})"]

    rows_table = []
    reversal_found = False
    for pi, name in enumerate(names):
        row = [name]
        for m in sel_mcdm_methods:
            base_r = int(method_ranks[m][pi]) if m in method_ranks else "—"
            alt_r  = int(ranks_alt[m][pi])
            row += [base_r, alt_r]
            if base_r != "—" and base_r != alt_r:
                reversal_found = True
        if multi:
            base_psi_r = int(base_psi_rank[pi]) if base_psi_rank is not None else "—"
            alt_psi_r  = int(alt_psi_rank[pi]) if alt_psi_rank is not None else "—"
            row += [base_psi_r, alt_psi_r]
            if base_psi_r != "—" and base_psi_r != alt_psi_r:
                reversal_found = True
        rows_table.append(row)

    st.markdown(
        f"**Baseline normalisation:** Linear sum (N2)  |  "
        f"**Alternative:** {alt_norm_label}  |  p = {p_val:.2f}"
    )
    df_norm_export = pd.DataFrame(rows_table, columns=cols_table)
    st.session_state["export_norm_sens"] = {"alt_norm": alt_norm_label, "df": df_norm_export}
    st.dataframe(df_norm_export, width="stretch", hide_index=True)

    if reversal_found:
        st.warning(
            f"⚠️ Rank change detected: switching from linear-sum (N2) to {alt_norm_label} normalisation "
            "changes one or more rankings. The result has some sensitivity to normalisation choice."
        )
    else:
        st.markdown(f'<div style="background:#E8F5E9;border-left:3px solid #16A34A;padding:8px 12px;border-radius:4px;margin:6px 0;font-family:Times New Roman,Tinos,Times,serif;color:#1B5E20;font-size:13px;">No rank change under {alt_norm_label} normalisation. The result is robust to normalisation method choice.</div>', unsafe_allow_html=True)

    


def _verification_signature(*extra):
    """Snapshot of every input a stored verification result depends on."""
    ss = st.session_state
    return (
        _indicator_values_fingerprint(),
        tuple(ss.proc_names),
        tuple(ordered_l3_cats()),
        tuple(sorted(ss.get("disabled_indicators", ()))),
        repr(ss.get("custom_indicators", {})),
        tuple(sorted(ss.sel_weight_methods)),
        tuple(sorted(ss.sel_mcdm_methods)),
        ss.get("gpm_override_p"),
    ) + extra


def _ci_chart(labels, lo, hi, obs, mean, *, value_label, ci_color, obs_color,
              obs_name="Observed", obs_symbol="diamond", mean_symbol="circle",
              horizontal=False, height=340):
    """Plotly 95% CI chart: CI bar plus bootstrap-mean and observed markers."""
    labels = list(labels)
    lo = np.asarray(lo, dtype=float)
    hi = np.asarray(hi, dtype=float)
    cat_ax, val_ax = ("y", "x") if horizontal else ("x", "y")

    def xy(vals):
        return {cat_ax: labels, val_ax: list(vals)}

    fig = go.Figure()
    fig.add_trace(go.Bar(
        **xy(hi - lo), base=lo, orientation="h" if horizontal else "v", width=0.5,
        name="95% CI", marker=dict(color=ci_color, opacity=0.3, line=dict(width=0)),
        customdata=np.column_stack([lo, hi]),
        hovertemplate=f"%{{{cat_ax}}}<br>95% CI %{{customdata[0]:.4f}} – %{{customdata[1]:.4f}}"
                      "<extra></extra>"))
    for vals, name, color, symbol, size in ((mean, "Bootstrap mean", "#0D2B5E", mean_symbol, 9),
                                            (obs, obs_name, obs_color, obs_symbol, 12)):
        fig.add_trace(go.Scatter(
            **xy(vals), mode="markers", name=name,
            marker=dict(color=color, symbol=symbol, size=size, line=dict(color="white", width=1)),
            hovertemplate=f"%{{{cat_ax}}}<br>{name} %{{{val_ax}:.4f}}<extra></extra>"))
    val_axis = dict(title=value_label, showgrid=True, gridcolor="#E5E7EB", zeroline=False)
    if horizontal:
        fig.update_xaxes(**val_axis)
        fig.update_yaxes(showgrid=False, automargin=True,
                         categoryorder="array", categoryarray=labels[::-1])
    else:
        fig.update_yaxes(**val_axis)
        fig.update_xaxes(showgrid=False, automargin=True, tickangle=-20)
    fig.update_layout(
        height=height, margin=dict(l=20, r=20, t=50, b=40),
        plot_bgcolor="white", paper_bgcolor="white",
        font=dict(family="Times New Roman, Tinos, serif", size=13),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5))
    return fig


@with_gpm_picker("boot")
def validation_bootstrap_merec_rcw():
    st.subheader("6. Bootstrap stability analysis — MEREC and GPM")

    l3_cats  = ordered_l3_cats()

    c1, c2 = st.columns(2)
    with c1:
        unc_pct = st.slider(
            "Indicator value uncertainty (±%)",
            min_value=1, max_value=50, value=10, step=1,
            key="bs_unc_pct",
            help=FIELD_HELP["unc_pct"],
        )
    with c2:
        n_iter = st.slider(
            "Number of bootstrap iterations",
            min_value=100, max_value=2000, value=500, step=100,
            key="bs_n_iter",
            help=FIELD_HELP["n_iter"],
        )

    sig = _verification_signature()
    if st.button("Run bootstrap", type="primary", key="bs_run"):
        # Dashboard sliders own these keys and are already drawn this run; apply on next rerun.
        st.session_state["_dash_pending"] = {**st.session_state.get("_dash_pending", {}),
                                             "dash_bs_n_iter": int(n_iter),
                                             "dash_bs_unc_pct": int(unc_pct)}
        st.session_state.pop("validation_dashboard_results", None)
        st.session_state["bs_results"] = {"sig": sig,
                                          **_compute_bootstrap(l3_cats, int(unc_pct), int(n_iter))}

    res = st.session_state.get("bs_results")
    if res is None:
        st.info("Set parameters above and click Run bootstrap.")
        return
    if res["sig"] != sig:
        st.info("Inputs have changed since the last bootstrap run. "
                "Click Run bootstrap to update the results.")
        return
    st.caption(f"Results from the last run: ±{res['unc_pct']}% uncertainty, "
               f"{res['n_iter']} iterations. Change the settings and click Run bootstrap to update.")
    _render_bootstrap_results(res)


def _compute_bootstrap(l3_cats, unc_pct, n_iter):
    sel_wm = st.session_state.sel_weight_methods
    rng = np.random.default_rng(42)
    progress = st.progress(0, text="Running bootstrap...")

    # Storage
    # MEREC: per category → list of weight arrays (n_iter, n_ind)
    merec_boot = {ckey: [] for ckey in l3_cats}
    # GPM: list of weight arrays (n_iter, n_cats)
    rcw_boot = []

    for b in range(n_iter):
        # ── Perturb indicator values ──────────────────────────────────────────
        cat_scores_b = {}
        merec_w_b = {}

        for ckey in l3_cats:
            raw, benefits = get_raw_matrix(ckey)
            n_ind, n_proc = raw.shape
            # Sample each indicator value within ±unc_pct%
            noise = rng.uniform(
                1 - unc_pct/100,
                1 + unc_pct/100,
                size=raw.shape
            )
            raw_b = np.maximum(raw * noise, 1e-9)

            # Recompute MEREC and N2
            nm_b = np.zeros_like(raw_b)
            n2_b = np.zeros_like(raw_b)
            for j in range(n_ind):
                nm_b[j] = merec_norm(raw_b[j], benefits[j])
                n2_b[j] = n2_norm(raw_b[j], benefits[j])

            w_ind_b = merec_weights(nm_b)
            merec_w_b[ckey] = w_ind_b
            merec_boot[ckey].append(w_ind_b.copy())

            cat_scores_b[ckey] = (n2_b * w_ind_b[:, None]).sum(axis=0)

        # ── Recompute GPM ─────────────────────────────────────────────────────
        mat_b = np.array([cat_scores_b[c] for c in l3_cats])
        w_rcw_b = get_category_weights(mat_b, sel_wm)
        rcw_boot.append(w_rcw_b.copy())

        if (b + 1) % 50 == 0:
            progress.progress((b+1)/n_iter,
                               text=f"Bootstrap iteration {b+1}/{n_iter}...")

    progress.empty()

    rcw_arr = np.array(rcw_boot)  # (n_iter, n_cats)
    final_w = np.asarray(current_final_weights(), dtype=float)
    cat_labels = [CATS[c]["label"] for c in l3_cats]
    obs_order = [cat_labels[i] for i in np.argsort(-final_w)]
    order_stable = sum([cat_labels[i] for i in np.argsort(-w)] == obs_order for w in rcw_arr)
    pct_stable = order_stable / n_iter * 100

    st.session_state["export_bootstrap"] = {
        "unc_pct": unc_pct, "n_iter": n_iter,
        "merec_boot": merec_boot, "rcw_boot": rcw_arr,
        "pct_stable": pct_stable,
    }
    return {
        "l3_cats": list(l3_cats), "unc_pct": unc_pct, "n_iter": n_iter,
        "merec_boot": {c: np.array(v) for c, v in merec_boot.items()},
        "merec_obs": {c: np.array(st.session_state.merec_w[c], dtype=float) for c in l3_cats},
        "rcw_arr": rcw_arr, "final_w": final_w,
        "obs_order": obs_order, "pct_stable": pct_stable,
    }


def _render_bootstrap_results(res):
    l3_cats, unc_pct, n_iter = res["l3_cats"], res["unc_pct"], res["n_iter"]
    rcw_arr, final_w = res["rcw_arr"], res["final_w"]

    # ── MEREC results ─────────────────────────────────────────────────────────
    st.markdown("### MEREC Weight Stability")
    st.markdown(
        f"<p style='font-family:Times New Roman,Tinos,serif;font-size:12px;"
        f"color:#555;'>±{unc_pct}% indicator uncertainty | "
        f"{n_iter} iterations | 95% CI shown</p>",
        unsafe_allow_html=True,
    )

    for ckey in l3_cats:
        cat = CATS[ckey]
        ind_names, ind_units, _ = get_full_indicators(ckey)
        boot_arr = res["merec_boot"][ckey]  # (n_iter, n_ind)
        observed = res["merec_obs"][ckey]

        st.markdown(
            f"<span style='background:{cat['bg']};color:{cat['color']};"
            f"padding:2px 10px;border-radius:12px;font-size:13px;"
            f"font-weight:600;font-family:Times New Roman,Tinos,serif;'>"
            f"{cat['label']}</span>",
            unsafe_allow_html=True,
        )

        rows_m = []
        all_stable = True
        for j, (iname, iunit) in enumerate(zip(ind_names, ind_units)):
            obs  = float(observed[j])
            lo   = float(np.percentile(boot_arr[:, j], 2.5))
            hi   = float(np.percentile(boot_arr[:, j], 97.5))
            mean = float(boot_arr[:, j].mean())
            cv   = float(boot_arr[:, j].std(ddof=0) / mean * 100) if mean > 0 else 0.0
            # Stable if observed rank matches bootstrap mean rank
            stable = lo <= obs <= hi
            if not stable:
                all_stable = False
            rows_m.append({
                "Indicator": f"{iname} ({iunit})",
                "Observed weight": round(obs, 4),
                "Bootstrap mean": round(mean, 4),
                "95% CI lower": round(lo, 4),
                "95% CI upper": round(hi, 4),
                "CV (%)": round(cv, 1),
                "Stable?": "✅ Yes" if stable else "⚠️ No",
            })

        st.dataframe(pd.DataFrame(rows_m), width="stretch",
                     hide_index=True)

        st.plotly_chart(_ci_chart(
            ind_names,
            np.percentile(boot_arr, 2.5, axis=0), np.percentile(boot_arr, 97.5, axis=0),
            observed, boot_arr.mean(axis=0),
            value_label="MEREC weight", ci_color=cat["color"], obs_color=cat["color"],
        ), width="stretch", key=f"bs_merec_chart_{ckey}")

        if all_stable:
            st.markdown(
                f'<div style="background:#E8F5E9;border-left:3px solid #16A34A;'
                f'padding:8px 12px;border-radius:4px;margin:4px 0;'
                f'font-family:Times New Roman,Tinos,serif;font-size:13px;color:#1B5E20;">'
                f'✅ All MEREC weights for {cat["label"]} are stable within ±{unc_pct}% '
                f'indicator uncertainty — observed weights lie within the 95% CI.</div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f'<div style="background:#FFF8E1;border-left:3px solid #D97706;'
                f'padding:8px 12px;border-radius:4px;margin:4px 0;'
                f'font-family:Times New Roman,Tinos,serif;font-size:13px;color:#7B5800;">'
                f'⚠️ Some MEREC weights for {cat["label"]} fall outside the 95% CI '
                f'under ±{unc_pct}% uncertainty — consider reviewing indicator data quality.</div>',
                unsafe_allow_html=True,
            )

    # ── GPM results ───────────────────────────────────────────────────────────
    st.markdown("### GPM Weight Stability")

    rows_r = []
    all_stable_rcw = True
    for ci, ckey in enumerate(l3_cats):
        obs  = float(final_w[ci])
        lo   = float(np.percentile(rcw_arr[:, ci], 2.5))
        hi   = float(np.percentile(rcw_arr[:, ci], 97.5))
        mean = float(rcw_arr[:, ci].mean())
        cv   = float(rcw_arr[:, ci].std(ddof=0) / mean * 100) if mean > 0 else 0.0
        stable = lo <= obs <= hi
        if not stable:
            all_stable_rcw = False
        rows_r.append({
            "Category": CATS[ckey]["label"],
            "Observed GPM weight": round(obs, 4),
            "Bootstrap mean": round(mean, 4),
            "95% CI lower": round(lo, 4),
            "95% CI upper": round(hi, 4),
            "CV (%)": round(cv, 1),
            "Stable?": "✅ Yes" if stable else "⚠️ No",
        })

    st.dataframe(pd.DataFrame(rows_r), width="stretch",
                 hide_index=True)

    colors = [CATS[c]["color"] for c in l3_cats]
    st.plotly_chart(_ci_chart(
        [CATS[c]["label"] for c in l3_cats],
        np.percentile(rcw_arr, 2.5, axis=0), np.percentile(rcw_arr, 97.5, axis=0),
        final_w, rcw_arr.mean(axis=0),
        value_label="GPM weight", ci_color=colors, obs_color=colors,
    ), width="stretch", key="bs_gpm_chart")

    st.markdown("**Weight ordering stability**")
    obs_order, pct_stable = res["obs_order"], res["pct_stable"]

    if all_stable_rcw:
        st.markdown(
            f'<div style="background:#E8F5E9;border-left:3px solid #16A34A;'
            f'padding:8px 12px;border-radius:4px;margin:4px 0;'
            f'font-family:Times New Roman,Tinos,serif;font-size:13px;color:#1B5E20;">'
            f'✅ All GPM weights are stable within ±{unc_pct}% indicator uncertainty. '
            f'The observed weight ordering ({" > ".join(obs_order)}) is preserved in '
            f'{pct_stable:.1f}% of bootstrap iterations.</div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f'<div style="background:#FFF8E1;border-left:3px solid #D97706;'
            f'padding:8px 12px;border-radius:4px;margin:4px 0;'
            f'font-family:Times New Roman,Tinos,serif;font-size:13px;color:#7B5800;">'
            f'⚠️ Some GPM weights fall outside the 95% CI. '
            f'The observed weight ordering is preserved in '
            f'{pct_stable:.1f}% of bootstrap iterations.</div>',
            unsafe_allow_html=True,
        )


def _indicator_uncertainty_psi(l3_cats, sel_wm, sel_mcdm, multi, p_psi, rng=None,
                               unc_pct=0, perturb=False):
    """Run one PRISM pipeline pass and return PSI vector."""
    cat_scores_b = {}
    for ckey in l3_cats:
        raw, benefits = get_raw_matrix(ckey)
        if perturb and unc_pct > 0:
            noise = rng.uniform(
                1 - unc_pct / 100, 1 + unc_pct / 100, size=raw.shape,
            )
            raw_b = np.maximum(raw * noise, 1e-9)
        else:
            raw_b = np.maximum(raw, 1e-9)

        nm = np.zeros_like(raw_b)
        n2 = np.zeros_like(raw_b)
        for j in range(raw_b.shape[0]):
            nm[j] = merec_norm(raw_b[j], benefits[j])
            n2[j] = n2_norm(raw_b[j], benefits[j])
        w_ind = merec_weights(nm)
        cat_scores_b[ckey] = (n2 * w_ind[:, None]).sum(axis=0)

    mat_b = np.array([cat_scores_b[c] for c in l3_cats])
    w_cat_b = get_category_weights(mat_b, sel_wm)
    wm_b = mat_b * w_cat_b[:, None]
    ranks_b = run_mcdm_suite(wm_b, w_cat_b, sel_mcdm)

    if multi:
        psi_b = calc_psi(ranks_b, sel_mcdm, p_psi)
    else:
        psi_b = 1.0 / ranks_b[sel_mcdm[0]].astype(float)

    return np.clip(psi_b, 0.0, 1.0), ranks_b


def _psi_percentile_ci(samples):
    """Return (lo, hi, mean) from finite bootstrap PSI samples."""
    valid = samples[np.isfinite(samples)]
    if valid.size == 0:
        return 0.0, 0.0, 0.0
    lo = float(np.percentile(valid, 2.5))
    hi = float(np.percentile(valid, 97.5))
    mn = float(valid.mean())
    return lo, hi, mn


@with_gpm_picker("indunc")
def validation_indicator_uncertainty():
    """
    Verification Check 7 — Indicator-level uncertainty propagation.

    Propagates ±% uncertainty in raw indicator values through the full
    PRISM pipeline (MEREC → N2 → CategoryScores → GPM → MCDM → PSI)
    using Monte Carlo sampling.

    Addresses Limitation L3: uncertainty in raw indicator values is not
    captured by weight-level Monte Carlo (Check 3) alone.
    """
    st.subheader("7. Indicator-level uncertainty propagation")

    names    = st.session_state.proc_names
    n_proc   = len(names)
    l3_cats  = ordered_l3_cats()
    sel_wm   = st.session_state.sel_weight_methods
    sel_mcdm = list(st.session_state.sel_mcdm_methods) or ALL_MCDM_KEYS
    multi    = len(sel_mcdm) > 1

    c1, c2 = st.columns(2)
    with c1:
        unc_pct = st.slider(
            "Indicator value uncertainty (±%)",
            min_value=1, max_value=50, value=10, step=1,
            key="ind_unc_pct",
            help=FIELD_HELP["unc_pct"],
        )
    with c2:
        n_iter = st.slider(
            "Monte Carlo iterations",
            min_value=100, max_value=10000, value=500, step=100,
            key="ind_unc_iter",
            help=FIELD_HELP["n_iter"],
        )

    p_psi = st.slider(
        "p value (PSI)", min_value=0.0, max_value=1.0,
        value=0.5, step=0.01, key="ind_unc_p",
        help=FIELD_HELP["psi_p"],
    )

    sig = _verification_signature()
    if st.button("Run uncertainty propagation", type="primary", key="ind_unc_run"):
        st.session_state["_dash_pending"] = {**st.session_state.get("_dash_pending", {}),
                                             "dash_ind_unc_iter": int(n_iter),
                                             "dash_ind_unc_pct": int(unc_pct)}
        st.session_state.pop("validation_dashboard_results", None)
        st.session_state["ind_unc_results"] = {
            "sig": sig,
            **_compute_indicator_uncertainty(l3_cats, sel_wm, sel_mcdm, multi, float(p_psi),
                                             int(unc_pct), int(n_iter), n_proc),
        }

    res = st.session_state.get("ind_unc_results")
    if res is None:
        st.info(
            "This check propagates measurement uncertainty in indicator values "
            "through the full PRISM pipeline. Set ±% uncertainty and click Run."
        )
        return
    if res["sig"] != sig:
        st.info("Inputs have changed since the last uncertainty run. "
                "Click Run uncertainty propagation to update the results.")
        return
    st.caption(f"Results from the last run: ±{res['unc_pct']}% uncertainty, {res['n_iter']} "
               f"iterations, p = {res['p_psi']:.2f}. Change the settings and click "
               "Run uncertainty propagation to update.")
    _render_indicator_uncertainty(res, names)


def _compute_indicator_uncertainty(l3_cats, sel_wm, sel_mcdm, multi, p_psi,
                                   unc_pct, n_iter, n_proc):
    rng      = np.random.default_rng(42)
    progress = st.progress(0, text="Running indicator uncertainty propagation...")

    obs_psi, _ = _indicator_uncertainty_psi(
        l3_cats, sel_wm, sel_mcdm, multi, p_psi, perturb=False,
    )

    psi_boot     = np.full((n_iter, n_proc), np.nan)
    rank_counts  = np.zeros((n_proc, n_proc), dtype=int)
    invalid_iters = 0

    for b in range(n_iter):
        psi_b, ranks_b = _indicator_uncertainty_psi(
            l3_cats, sel_wm, sel_mcdm, multi, p_psi,
            rng=rng, unc_pct=unc_pct, perturb=True,
        )
        if not np.all(np.isfinite(psi_b)):
            invalid_iters += 1
            continue

        psi_boot[b] = psi_b
        psi_ranks_b = rank_with_ties(psi_b, ascending=False)
        for pi in range(n_proc):
            r = int(psi_ranks_b[pi]) - 1
            if 0 <= r < n_proc:
                rank_counts[pi, r] += 1

        if (b + 1) % 50 == 0:
            progress.progress(
                (b + 1) / n_iter,
                text=f"Iteration {b + 1}/{n_iter}...",
            )

    progress.empty()
    return {"unc_pct": unc_pct, "n_iter": n_iter, "p_psi": p_psi, "obs_psi": obs_psi,
            "psi_boot": psi_boot, "rank_counts": rank_counts, "invalid_iters": invalid_iters}


def _render_indicator_uncertainty(res, names):
    n_proc = len(names)
    unc_pct = res["unc_pct"]
    obs_psi, psi_boot = res["obs_psi"], res["psi_boot"]
    rank_counts, invalid_iters = res["rank_counts"], res["invalid_iters"]

    valid_iters = int(np.isfinite(psi_boot).all(axis=1).sum())
    if invalid_iters:
        st.caption(
            f"Note: {invalid_iters} iteration(s) excluded due to non-finite PSI."
        )
    if valid_iters == 0:
        st.error("Uncertainty propagation failed — no valid iterations.")
        return

    invariant_alts = []

    # ── PSI CI table ─────────────────────────────────────────────────────────
    st.markdown("**PSI score confidence intervals under ±" + str(unc_pct) + "% indicator uncertainty**")
    rows_ci = []
    ci_stats = []
    x_vals = []
    for pi, name in enumerate(names):
        col = psi_boot[:, pi]
        col = col[np.isfinite(col)]
        lo, hi, mn = _psi_percentile_ci(col)
        obs = float(obs_psi[pi])
        if col.size > 1 and float(col.std(ddof=0)) < 1e-9:
            invariant_alts.append(name)
        rows_ci.append({
            "Alternative":    name,
            "Observed PSI":   round(obs, 4),
            "Bootstrap mean": round(mn, 4),
            "95% CI lower":   round(lo, 4),
            "95% CI upper":   round(hi, 4),
            "CI width":       round(hi - lo, 4),
        })
        ci_stats.append((lo, hi, mn, obs))
        x_vals.extend([lo, hi, mn, obs])
    st.dataframe(pd.DataFrame(rows_ci),
                 width="stretch", hide_index=True)
    if invariant_alts:
        st.caption(
            "Zero-width CI for "
            + ", ".join(invariant_alts)
            + ": MCDM ranks (hence PSI) did not change across any valid iteration "
            f"under ±{unc_pct}% indicator uncertainty."
        )

    # ── Rank probability table ────────────────────────────────────────────────
    st.markdown("**Rank probability (% of iterations each alternative held each rank)**")
    rows_rp = []
    for pi, name in enumerate(names):
        row = {"Alternative": name}
        for r in range(n_proc):
            row[f"Rank {r+1} (%)"] = round(rank_counts[pi, r] / valid_iters * 100, 1)
        rows_rp.append(row)
    st.dataframe(pd.DataFrame(rows_rp),
                 width="stretch", hide_index=True)

    # ── PSI distribution chart ────────────────────────────────────────────────
    st.markdown("**PSI score distributions — 95% CI across iterations**")
    lo_c, hi_c, mn_c, obs_c = (list(v) for v in zip(*ci_stats))
    fig = _ci_chart(
        names, lo_c, hi_c, obs_c, mn_c,
        value_label="PSI score", ci_color="#0D2B5E", obs_color="#E85C1A",
        obs_name="Observed PSI", obs_symbol="circle", mean_symbol="diamond",
        horizontal=True, height=max(300, 150 + 60 * n_proc),
    )
    xmin = max(0.0, min(x_vals) - 0.05)
    xmax = min(1.05, max(x_vals) + 0.05)
    if xmax - xmin < 0.05:
        xmax = xmin + 0.05
    fig.update_xaxes(range=[xmin, xmax])
    st.plotly_chart(fig, width="stretch", key="ind_unc_psi_chart")

    # ── Summary message ───────────────────────────────────────────────────────
    top_pi  = int(np.argmax([rank_counts[p, 0] for p in range(n_proc)]))
    pct_top = rank_counts[top_pi, 0] / valid_iters * 100

    if pct_top >= 90:
        st.markdown(
            f'<div style="background:#E8F5E9;border-left:3px solid #16A34A;'
            f'padding:8px 12px;border-radius:4px;margin:6px 0;'
            f'font-family:Times New Roman,Tinos,serif;font-size:13px;color:#1B5E20;">'
            f'✅ <b>{names[top_pi]}</b> holds Rank 1 in <b>{pct_top:.1f}%</b> of '
            f'{valid_iters} valid iterations under ±{unc_pct}% indicator uncertainty. '
            f'The ranking is robust to realistic data uncertainty.</div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f'<div style="background:#FFF8E1;border-left:3px solid #D97706;'
            f'padding:8px 12px;border-radius:4px;margin:6px 0;'
            f'font-family:Times New Roman,Tinos,serif;font-size:13px;color:#7B5800;">'
            f'⚠️ <b>{names[top_pi]}</b> holds Rank 1 in only <b>{pct_top:.1f}%</b> of '
            f'{valid_iters} valid iterations under ±{unc_pct}% indicator uncertainty. '
            f'The ranking is sensitive to data uncertainty — improve data quality '
            f'for indicators with the widest CI ranges.</div>',
            unsafe_allow_html=True,
        )



TRAFFIC_LABELS = {
    "green": "Robust",
    "amber": "Partially sensitive",
    "red": "Sensitive",
    "na": "Not applicable",
}


def _status_from_rank1_pct(pct):
    if pct >= 70:
        return "green"
    if pct >= 40:
        return "amber"
    return "red"


def _winner_headline_rank(method_ranks, methods, winner_idx, p=0.5):
    if len(methods) > 1:
        psi = calc_psi(method_ranks, methods, p)
        return int(rank_with_ties(psi, ascending=False)[winner_idx])
    return int(method_ranks[methods[0]][winner_idx])


def _assess_weight_sensitivity(winner_idx, l3_cats, cat_scores, methods):
    mat = np.array([cat_scores[c] for c in l3_cats])
    winner_ranks = []
    for combo_methods, _ in WEIGHT_COMBO_SETS:
        w = get_category_weights(mat, set(combo_methods))
        weighted_mat = mat * w[:, None]
        ranks = run_mcdm_suite(weighted_mat, w, methods)
        if len(methods) > 1:
            psi = calc_psi(ranks, methods, 0.5)
            winner_ranks.append(int(rank_with_ties(psi, ascending=False)[winner_idx]))
        else:
            winner_ranks.append(int(ranks[methods[0]][winner_idx]))
    if all(r == 1 for r in winner_ranks):
        status, detail = "green", "Winner Rank 1 across all category weighting schemes"
    elif max(winner_ranks) <= 2:
        status = "amber"
        detail = f"Winner rank varies (ranks {min(winner_ranks)}–{max(winner_ranks)}) but remains competitive"
    else:
        status = "red"
        detail = f"Winner loses top rank under some weighting schemes (worst rank {max(winner_ranks)})"
    return {
        "id": "weighting", "name": "Weighting-method sensitivity",
        "status": status, "detail": detail, "status_label": TRAFFIC_LABELS[status],
    }


# ---------------------------------------------------------------------------
# Power-mean spectrum sensitivity (p from -inf to +inf)
# ---------------------------------------------------------------------------
_P_INF = 1e6   # sentinel understood by power_mean_weights (<= -1e6 -> min, >= 1e6 -> max)
POWER_P_GRID = [-_P_INF, -20, -10, -5, -3, -2, -1.5, -1, -0.5, 0, 0.5, 1, 1.5, 2, 3, 5, 10, 20, _P_INF]
POWER_P_KEY = (-1.0, 0.0, 1.0)   # harmonic, geometric, arithmetic


def _p_label(p):
    if p <= -_P_INF:
        return "-inf (min)"
    if p >= _P_INF:
        return "+inf (max)"
    tag = {-1.0: " (harmonic)", 0.0: " (geometric)", 1.0: " (arithmetic)"}.get(float(p), "")
    return f"{p:g}{tag}"


def _p_to_x(p):
    """Map p in [-inf, +inf] to [-1, 1] so the whole spectrum fits on one axis."""
    if p <= -_P_INF:
        return -1.0
    if p >= _P_INF:
        return 1.0
    return float(2.0 / np.pi * np.arctan(p))


def compute_power_spectrum(mat, methods, psi_p=0.5, p_grid=None):
    """
    Re-run the ranking with GPM weights built from the selected weighting methods using a power
    mean with exponent p, for p across the whole spectrum (-inf ... +inf).

    Returns dict with p_grid, labels, weights (n_p x k), ranks (n_alt x n_p)
    and p_fwd, the exponent of the consolidation carried forward from Step 11.
    """
    p_grid = list(POWER_P_GRID if p_grid is None else p_grid)
    sets = selected_weight_sets(mat, st.session_state.get("sel_weight_methods", set()))
    if len(sets) < 2:
        sets = [entropy_weights(mat), critic_weights(mat), cilos_weights(mat)]

    def _rank_for(w):
        weighted = mat * w[:, None]
        ranks = run_mcdm_suite(weighted, w, methods)
        if len(methods) > 1:
            psi = calc_psi(ranks, methods, psi_p)
            return rank_with_ties(psi, ascending=False), ranks
        return np.asarray(ranks[methods[0]], dtype=int), ranks

    def _weights_for(p):
        P = power_mean_weights(sets, p)
        tot = P.sum()
        return P / tot if tot > 1e-12 else np.full(len(P), 1.0 / len(P))

    weights, rank_cols, per_method = [], [], []
    for p in p_grid:
        w = _weights_for(p)
        r, pm = _rank_for(w)
        weights.append(w); rank_cols.append(r); per_method.append(pm)

    p_fwd = float(st.session_state.get("gpm_forward_p", 1.0))
    return {
        "p_grid": p_grid, "labels": [_p_label(p) for p in p_grid],
        "weights": np.array(weights), "ranks": np.array(rank_cols).T,
        "per_method": per_method, "p_fwd": p_fwd,
    }


def _assess_power_spectrum(winner_idx, l3_cats, cat_scores, methods):
    if len(l3_cats) < 2:
        return {"id": "power_spectrum", "name": "Power-mean spectrum sensitivity",
                "status": "na", "detail": "Needs at least two categories",
                "status_label": TRAFFIC_LABELS["na"]}
    mat = np.array([cat_scores[c] for c in l3_cats])
    res = compute_power_spectrum(mat, methods)
    wr = [int(r) for r in res["ranks"][winner_idx]]
    key_idx = [i for i, p in enumerate(res["p_grid"]) if float(p) in POWER_P_KEY]
    key_ranks = [int(res["ranks"][winner_idx][i]) for i in key_idx]
    if all(r == 1 for r in wr):
        status, detail = "green", "Winner Rank 1 across the full power-mean spectrum (min to max)"
    elif all(r == 1 for r in key_ranks) and max(wr) <= 2:
        status = "amber"
        detail = f"Rank 1 at p = -1, 0, 1 but varies at extreme p (ranks {min(wr)}–{max(wr)})"
    elif max(wr) <= 2:
        status = "amber"
        detail = f"Winner rank varies (ranks {min(wr)}–{max(wr)}) but remains competitive"
    else:
        status = "red"
        detail = f"Winner loses top rank under some power means (worst rank {max(wr)})"
    return {"id": "power_spectrum", "name": "Power-mean spectrum sensitivity",
            "status": status, "detail": detail, "status_label": TRAFFIC_LABELS[status]}


def _assess_bc_sensitivity(winner_idx, l3_cats, methods, method_ranks, sel_wm):
    multi = len(methods) > 1
    base_rank = _winner_headline_rank(method_ranks, methods, winner_idx, 0.5)

    rng_bc = np.random.default_rng(42)
    ben_pct, cost_pct = 10, 10
    cat_scores_pert = {}
    for ckey in l3_cats:
        raw, benefits = get_raw_matrix(ckey)
        raw_pert = raw.copy()
        for j in range(raw.shape[0]):
            pct = ben_pct if benefits[j] else cost_pct
            half = abs(pct) * 0.5
            noise = rng_bc.uniform(-half, half, size=raw.shape[1])
            factors = 1 + (pct + noise) / 100.0
            raw_pert[j] = np.maximum(raw[j] * factors, 1e-9)
        cat_scores_pert[ckey] = compute_category_score_from_raw(ckey, raw_pert)

    mat = np.array([cat_scores_pert[c] for c in l3_cats])
    w = get_category_weights(mat, sel_wm)
    weighted_mat = mat * w[:, None]
    ranks = run_mcdm_suite(weighted_mat, w, methods)
    if multi:
        pert_rank = int(rank_with_ties(calc_psi(ranks, methods, 0.5), ascending=False)[winner_idx])
    else:
        pert_rank = int(ranks[methods[0]][winner_idx])

    if pert_rank == base_rank:
        status, detail = "green", f"No winner rank change under ±{ben_pct}% benefit / ±{cost_pct}% cost perturbation"
    elif pert_rank <= 2 and base_rank == 1:
        status = "amber"
        detail = f"Winner rank shifts from {base_rank} to {pert_rank} under ±10% indicator perturbation"
    else:
        status = "red"
        detail = f"Winner rank changes from {base_rank} to {pert_rank} under ±10% indicator perturbation"
    return {
        "id": "bc", "name": "Benefit/Cost indicator sensitivity",
        "status": status, "detail": detail, "status_label": TRAFFIC_LABELS[status],
    }


def _assess_monte_carlo(winner_idx, l3_cats, cat_scores, methods, final_w, n_iter=1000):
    mat = np.array([cat_scores[c] for c in l3_cats])
    k_value, _, _, _ = compute_dirichlet_k(mat)
    alpha_scale = 1.0 + (k_value / 100.0) * 49.0
    alpha = np.maximum(final_w * alpha_scale, 0.05)
    rng = np.random.default_rng(42)
    draws = rng.dirichlet(alpha, size=n_iter)
    rank1_count = 0
    p_val = 0.5
    for it in range(n_iter):
        w_draw = draws[it]
        weighted_mat = mat * w_draw[:, None]
        ranks_draw = run_mcdm_suite(weighted_mat, w_draw, methods)
        if len(methods) > 1:
            psi_ranks = rank_with_ties(calc_psi(ranks_draw, methods, p_val), ascending=False)
        else:
            psi_ranks = ranks_draw[methods[0]]
        if int(psi_ranks[winner_idx]) == 1:
            rank1_count += 1
    pct = rank1_count / n_iter * 100
    status = _status_from_rank1_pct(pct)
    detail = f"Winner holds Rank 1 in {pct:.1f}% of {n_iter:,} Monte Carlo weight draws"
    return {
        "id": "monte_carlo", "name": "Monte Carlo uncertainty (Dirichlet)",
        "status": status, "detail": detail, "status_label": TRAFFIC_LABELS[status],
        "metric_pct": pct,
    }


def _assess_rank_reversal(winner_idx, l3_cats, methods, method_ranks, sel_wm, names):
    n_proc = len(names)
    if n_proc < 3:
        return {
            "id": "rank_reversal", "name": "Rank-reversal test",
            "status": "na", "detail": "Requires at least 3 alternatives",
            "status_label": TRAFFIC_LABELS["na"],
        }

    multi = len(methods) > 1
    if multi:
        baseline_all = rank_with_ties(calc_psi(method_ranks, methods, 0.5), ascending=False)
    else:
        baseline_all = method_ranks[methods[0]]

    exclude_idx = max(
        (pi for pi in range(n_proc) if pi != winner_idx),
        key=lambda pi: int(baseline_all[pi]),
    )
    keep_idx = [i for i in range(n_proc) if i != exclude_idx]
    wi_kept = keep_idx.index(winner_idx)

    base_method_ranks_kept = {}
    for m in methods:
        scores_kept = np.array([method_ranks[m][i] for i in keep_idx], dtype=float)
        base_method_ranks_kept[m] = rank_with_ties(scores_kept, ascending=True)

    cat_scores_pert = {}
    for ckey in l3_cats:
        ind_names, _, benefits = get_full_indicators(ckey)
        n_ind = len(ind_names)
        raw_full = np.zeros((n_ind, n_proc))
        for j in range(n_ind):
            for pi in range(n_proc):
                raw_full[j, pi] = st.session_state.indicator_values.get((ckey, j, pi), 0.0)
        raw_kept = raw_full[:, keep_idx]
        nm = np.zeros_like(raw_kept)
        n2 = np.zeros_like(raw_kept)
        for j in range(n_ind):
            nm[j] = merec_norm(raw_kept[j], benefits[j])
            n2[j] = n2_norm(raw_kept[j], benefits[j])
        w_ind = merec_weights(nm)
        cat_scores_pert[ckey] = (n2 * w_ind[:, None]).sum(axis=0)

    mat_pert = np.array([cat_scores_pert[c] for c in l3_cats])
    w_cat_pert = get_category_weights(mat_pert, sel_wm)
    weighted_mat_pert = mat_pert * w_cat_pert[:, None]
    ranks_pert = run_mcdm_suite(weighted_mat_pert, w_cat_pert, methods)

    if multi:
        base_rank = int(rank_with_ties(
            calc_psi(base_method_ranks_kept, methods, 0.5), ascending=False,
        )[wi_kept])
        pert_rank = int(rank_with_ties(calc_psi(ranks_pert, methods, 0.5), ascending=False)[wi_kept])
    else:
        base_rank = int(base_method_ranks_kept[methods[0]][wi_kept])
        pert_rank = int(ranks_pert[methods[0]][wi_kept])

    excluded_name = names[exclude_idx]
    if pert_rank == base_rank:
        status, detail = "green", f"No rank reversal for winner after excluding {excluded_name}"
    else:
        status, detail = "red", f"Winner rank changes ({base_rank} → {pert_rank}) after excluding {excluded_name}"
    return {
        "id": "rank_reversal", "name": "Rank-reversal test",
        "status": status, "detail": detail, "status_label": TRAFFIC_LABELS[status],
    }


def _assess_normalisation(winner_idx, l3_cats, methods, method_ranks, sel_wm):
    def minmax_norm(vals, benefit):
        vals = np.asarray(vals, dtype=float)
        mn, mx = vals.min(), vals.max()
        rng = (mx - mn) or 1.0
        return (vals - mn) / rng if benefit else (mx - vals) / rng

    multi = len(methods) > 1
    base_rank = _winner_headline_rank(method_ranks, methods, winner_idx, 0.5)

    cat_scores_alt = {}
    for ckey in l3_cats:
        ind_names, _, benefits = get_full_indicators(ckey)
        raw, _ = get_raw_matrix(ckey)
        nm = np.zeros_like(raw)
        for j in range(len(ind_names)):
            nm[j] = merec_norm(raw[j], benefits[j])
        w_ind = merec_weights(nm)
        alt_n = np.zeros_like(raw)
        for j in range(len(ind_names)):
            alt_n[j] = minmax_norm(raw[j], benefits[j])
        cat_scores_alt[ckey] = (alt_n * w_ind[:, None]).sum(axis=0)

    mat_alt = np.array([cat_scores_alt[c] for c in l3_cats])
    w_cat_alt = get_category_weights(mat_alt, sel_wm)
    weighted_mat_alt = mat_alt * w_cat_alt[:, None]
    ranks_alt = run_mcdm_suite(weighted_mat_alt, w_cat_alt, methods)
    if multi:
        alt_rank = int(rank_with_ties(calc_psi(ranks_alt, methods, 0.5), ascending=False)[winner_idx])
    else:
        alt_rank = int(ranks_alt[methods[0]][winner_idx])

    if alt_rank == base_rank:
        status, detail = "green", "Winner rank unchanged when switching from linear-sum (N2) to min-max normalisation"
    elif alt_rank <= 2 and base_rank == 1:
        status, detail = "amber", f"Winner rank shifts from {base_rank} to {alt_rank} under Min-max normalisation"
    else:
        status, detail = "red", f"Winner rank changes from {base_rank} to {alt_rank} under Min-max normalisation"
    return {
        "id": "normalisation", "name": "Normalisation sensitivity",
        "status": status, "detail": detail, "status_label": TRAFFIC_LABELS[status],
    }


def _assess_bootstrap(winner_idx, l3_cats, methods, sel_wm, n_iter=500, unc_pct=10):
    rng = np.random.default_rng(42)
    multi = len(methods) > 1
    rank1_count = 0
    for _ in range(n_iter):
        cat_scores_b = {}
        for ckey in l3_cats:
            raw, benefits = get_raw_matrix(ckey)
            noise = rng.uniform(1 - unc_pct / 100, 1 + unc_pct / 100, size=raw.shape)
            raw_b = np.maximum(raw * noise, 1e-9)
            nm_b = np.zeros_like(raw_b)
            n2_b = np.zeros_like(raw_b)
            for j in range(raw.shape[0]):
                nm_b[j] = merec_norm(raw_b[j], benefits[j])
                n2_b[j] = n2_norm(raw_b[j], benefits[j])
            w_ind_b = merec_weights(nm_b)
            cat_scores_b[ckey] = (n2_b * w_ind_b[:, None]).sum(axis=0)
        mat_b = np.array([cat_scores_b[c] for c in l3_cats])
        w_rcw_b = get_category_weights(mat_b, sel_wm)
        wm_b = mat_b * w_rcw_b[:, None]
        ranks_b = run_mcdm_suite(wm_b, w_rcw_b, methods)
        if multi:
            psi_ranks = rank_with_ties(calc_psi(ranks_b, methods, 0.5), ascending=False)
        else:
            psi_ranks = ranks_b[methods[0]]
        if int(psi_ranks[winner_idx]) == 1:
            rank1_count += 1
    pct = rank1_count / n_iter * 100
    status = _status_from_rank1_pct(pct)
    detail = f"Winner holds Rank 1 in {pct:.1f}% of {n_iter} bootstrap iterations (±{unc_pct}% noise)"
    return {
        "id": "bootstrap", "name": "Bootstrap stability (MEREC and GPM)",
        "status": status, "detail": detail, "status_label": TRAFFIC_LABELS[status],
        "metric_pct": pct,
    }


def _assess_indicator_uncertainty(winner_idx, l3_cats, methods, sel_wm, n_iter=500, unc_pct=10):
    multi = len(methods) > 1
    rng = np.random.default_rng(42)
    rank1_count = 0
    valid = 0
    for _ in range(n_iter):
        psi_b, ranks_b = _indicator_uncertainty_psi(
            l3_cats, sel_wm, methods, multi, 0.5,
            rng=rng, unc_pct=unc_pct, perturb=True,
        )
        if not np.all(np.isfinite(psi_b)):
            continue
        valid += 1
        if multi:
            psi_ranks = rank_with_ties(psi_b, ascending=False)
        else:
            psi_ranks = ranks_b[methods[0]]
        if int(psi_ranks[winner_idx]) == 1:
            rank1_count += 1
    if valid == 0:
        return {
            "id": "indicator_unc", "name": "Indicator-level uncertainty propagation",
            "status": "red", "detail": "Uncertainty propagation produced no valid iterations",
            "status_label": TRAFFIC_LABELS["red"],
        }
    pct = rank1_count / valid * 100
    status = _status_from_rank1_pct(pct)
    detail = f"Winner holds Rank 1 in {pct:.1f}% of {valid} valid iterations (±{unc_pct}% indicator noise)"
    return {
        "id": "indicator_unc", "name": "Indicator-level uncertainty propagation",
        "status": status, "detail": detail, "status_label": TRAFFIC_LABELS[status],
    }


def _build_dashboard_summary(checks, winner_name):
    scored = [c for c in checks if c["status"] != "na"]
    robust = [c for c in scored if c["status"] == "green"]
    partial = [c for c in scored if c["status"] == "amber"]
    sensitive = [c for c in scored if c["status"] == "red"]
    n_scored = len(scored)
    n_robust = len(robust)

    parts = [
        f"The recommendation for **{winner_name}** is robust to "
        f"**{n_robust} of {n_scored}** analyses."
    ]
    if sensitive:
        names = ", ".join(c["name"].lower() for c in sensitive)
        parts.append(f"It is sensitive to **{names}**.")
    elif partial:
        names = ", ".join(c["name"].lower() for c in partial)
        parts.append(f"It is partially sensitive to **{names}**.")
    else:
        parts.append("No material sensitivity was detected across the verification suite.")
    return " ".join(parts)


def _overall_dashboard_status(checks):
    scored = [c for c in checks if c["status"] != "na"]
    if not scored:
        return "na"
    reds = sum(1 for c in scored if c["status"] == "red")
    ambers = sum(1 for c in scored if c["status"] == "amber")
    greens = sum(1 for c in scored if c["status"] == "green")
    if reds >= 2 or (reds >= 1 and greens <= len(scored) // 2):
        return "red"
    if reds >= 1 or ambers >= 2:
        return "amber"
    if ambers >= 1:
        return "amber"
    return "green"


def _dashboard_iter_settings():
    """Iteration counts used by the Step 14 sensitivity dashboard."""
    return {
        "v": 5,
        "gpm_p": _dash_gpm_p(),
        "bs_n_iter": int(st.session_state.get("dash_bs_n_iter", st.session_state.get("bs_n_iter", 500))),
        "bs_unc_pct": int(st.session_state.get("dash_bs_unc_pct", st.session_state.get("bs_unc_pct", 10))),
        "ind_n_iter": int(st.session_state.get("dash_ind_unc_iter", st.session_state.get("ind_unc_iter", 500))),
        "ind_unc_pct": int(st.session_state.get("dash_ind_unc_pct", st.session_state.get("ind_unc_pct", 10))),
    }


def compute_sensitivity_dashboard(force=False):
    prev = st.session_state.get("gpm_override_p")
    st.session_state["gpm_override_p"] = _dash_gpm_p()
    try:
        return _compute_sensitivity_dashboard(force)
    finally:
        st.session_state["gpm_override_p"] = prev


def _compute_sensitivity_dashboard(force=False):
    cache_key = "validation_dashboard_results"
    settings = _dashboard_iter_settings()
    cached = st.session_state.get(cache_key)
    if not force and cached and cached.get("settings") == settings:
        return cached

    method_ranks = st.session_state.last_method_ranks
    names = st.session_state.proc_names
    methods = list(st.session_state.sel_mcdm_methods) or list(method_ranks.keys())
    l3_cats = ordered_l3_cats()
    cat_scores = st.session_state.cat_scores
    sel_wm = st.session_state.sel_weight_methods
    final_w = current_final_weights()

    winner_info = _resolve_overall_winner(names, method_ranks, methods)
    wi = winner_info["winner_idx"]
    base_ranks = baseline_method_ranks(methods)

    checks = [
        _assess_weight_sensitivity(wi, l3_cats, cat_scores, methods),
        _assess_bc_sensitivity(wi, l3_cats, methods, base_ranks, sel_wm),
        _assess_monte_carlo(wi, l3_cats, cat_scores, methods, final_w),
        _assess_rank_reversal(wi, l3_cats, methods, base_ranks, sel_wm, names),
        _assess_normalisation(wi, l3_cats, methods, base_ranks, sel_wm),
        _assess_bootstrap(
            wi, l3_cats, methods, sel_wm,
            n_iter=settings["bs_n_iter"], unc_pct=settings["bs_unc_pct"],
        ),
        _assess_indicator_uncertainty(
            wi, l3_cats, methods, sel_wm,
            n_iter=settings["ind_n_iter"], unc_pct=settings["ind_unc_pct"],
        ),
        _assess_power_spectrum(wi, l3_cats, cat_scores, methods),
    ]

    overall = _overall_dashboard_status(checks)
    summary = _build_dashboard_summary(checks, winner_info["winner_name"])
    scored = [c for c in checks if c["status"] != "na"]
    result = {
        "checks": checks,
        "winner_name": winner_info["winner_name"],
        "winner_basis": winner_info["basis_label"],
        "robust_count": sum(1 for c in scored if c["status"] == "green"),
        "scored_count": len(scored),
        "overall_status": overall,
        "overall_label": TRAFFIC_LABELS[overall],
        "summary": summary,
        "settings": settings,
    }
    st.session_state[cache_key] = result
    st.session_state.validation_choice = "Sensitivity dashboard"
    return result


def validation_intro():
    st.header("Step 14 - Verification (optional)")

    method_ranks = st.session_state.get("last_method_ranks")
    if not method_ranks:
        st.warning("Complete Step 13 first to generate rankings before running verification.")
        st.divider()
        c1, c2, c3 = st.columns(3)
        with c1:
            if st.button("<- Back to results"):
                st.session_state.step = 13
                st.rerun()
        with c2:
            if st.button("Decision support ->", type="primary"):
                st.session_state.step = 16
                st.rerun()
        with c3:
            _reset_with_confirmation("val_empty")
        return

    c_refresh, c_info = st.columns([1, 3])
    with c_refresh:
        force = st.button("Refresh dashboard", type="primary", key="val_dash_refresh")
    with c_info:
        st.caption(
            "All eight verification checks run automatically and focus on the "
            "recommended winner from Step 13."
        )

    for k, v in st.session_state.pop("_dash_pending", {}).items():
        st.session_state[k] = v
    for k, d in (("dash_bs_n_iter", 500), ("dash_bs_unc_pct", 10),
                 ("dash_ind_unc_iter", 500), ("dash_ind_unc_pct", 10)):
        st.session_state.setdefault(k, d)

    st.markdown("**Dashboard iteration settings**")
    dc1, dc2, dc3, dc4 = st.columns(4)
    with dc1:
        st.slider(
            "Bootstrap iterations",
            min_value=100, max_value=2000, step=100,
            key="dash_bs_n_iter",
            help="Iterations for check 6 in the dashboard summary.",
        )
    with dc2:
        st.slider(
            "Bootstrap ±%",
            min_value=1, max_value=50, step=1,
            key="dash_bs_unc_pct",
            help="Indicator noise range for dashboard bootstrap check.",
        )
    with dc3:
        st.slider(
            "Indicator uncertainty iterations",
            min_value=100, max_value=10000, step=100,
            key="dash_ind_unc_iter",
            help="Iterations for check 7 in the dashboard summary.",
        )
    with dc4:
        st.slider(
            "Indicator uncertainty ±%",
            min_value=1, max_value=50, step=1,
            key="dash_ind_unc_pct",
            help="Indicator noise range for dashboard uncertainty check.",
        )

    gpm_picker("dash", "Power mean for the dashboard checks")
    with st.spinner("Running sensitivity dashboard..."):
        dashboard = compute_sensitivity_dashboard(force=force)

    overall = dashboard["overall_status"]
    st.markdown(
        f"<span class='prism-traffic-badge prism-traffic-{overall}'>"
        f"Overall recommendation: {dashboard['overall_label']}</span>",
        unsafe_allow_html=True,
    )
    st.markdown(
        f"<div class='prism-about-panel'>"
        f"<p class='prism-about-body'>{dashboard['summary']}</p>"
        f"<p class='prism-about-body' style='margin-top:8px;color:{_BRAND_MUTED};'>"
        f"Recommended alternative: <strong>{dashboard['winner_name']}</strong> "
        f"({dashboard['winner_basis']})</p></div>",
        unsafe_allow_html=True,
    )

    table_rows = [
        {
            "Analysis": c["name"],
            "Status": c["status_label"],
            "Finding": c["detail"],
        }
        for c in dashboard["checks"]
    ]
    st.dataframe(pd.DataFrame(table_rows), width="stretch", hide_index=True)

    st.markdown("##### Detailed verification views")
    with st.expander("1. Weighting-method sensitivity"):
        validation_weight_sensitivity()
    with st.expander("2. Benefit/Cost indicator sensitivity"):
        validation_bc_sensitivity()
    with st.expander("3. Monte Carlo uncertainty (Dirichlet)"):
        validation_monte_carlo()
    with st.expander("4. Rank-reversal test"):
        validation_rank_reversal()
    with st.expander("5. Normalisation sensitivity"):
        validation_normalisation_sensitivity()
    with st.expander("6. Bootstrap stability (MEREC and GPM)"):
        validation_bootstrap_merec_rcw()
    with st.expander("7. Indicator-level uncertainty propagation"):
        validation_indicator_uncertainty()
    with st.expander("8. Power-mean spectrum sensitivity"):
        validation_power_spectrum()

    st.divider()
    c1, c2, c3 = st.columns(3)
    with c1:
        if st.button("<- Back to results"):
            st.session_state.step = 13
            st.rerun()
    with c2:
        if st.button("Decision support ->", type="primary"):
            st.session_state.step = 16
            st.rerun()
    with c3:
        _reset_with_confirmation("val_footer")


@with_gpm_picker("wsens")
def validation_weight_sensitivity():
    st.subheader("1. Weighting-method sensitivity")

    names = st.session_state.proc_names
    l3_cats = ordered_l3_cats()
    cat_scores = st.session_state.cat_scores
    mat = np.array([cat_scores[c] for c in l3_cats])

    rows = [{"Alternative": name} for name in names]
    for combo_methods, combo_label in WEIGHT_COMBO_SETS:
        w = get_category_weights(mat, set(combo_methods))
        weighted_mat = mat * w[:, None]
        ranks = run_mcdm_suite(weighted_mat, w, ALL_MCDM_KEYS)
        for pi in range(len(names)):
            for mkey in ALL_MCDM_KEYS:
                col = f"{combo_label} - {METHOD_LABELS[mkey]}"
                rows[pi][col] = int(ranks[mkey][pi])

    df = pd.DataFrame(rows)
    st.session_state["export_weight_sens"] = df
    st.dataframe(df, width="stretch", hide_index=True)
    rank_cols = [c for c in df.columns if c != "Alternative"]
    any_change = any(
        len(set(df.loc[i, rank_cols].tolist())) > 1
        for i in range(len(df))
    )
    if any_change:
        st.markdown(
            '<div style="background:#FFF8E1;border-left:3px solid #D97706;'
            'padding:8px 12px;border-radius:4px;margin:6px 0;'
            'font-family:Times New Roman,serif;color:#7B5800;font-size:13px;">'
            'Rank variation detected across weighting schemes.</div>',
            unsafe_allow_html=True)
    else:
        st.markdown(
            '<div style="background:#E8F5E9;border-left:3px solid #16A34A;'
            'padding:8px 12px;border-radius:4px;margin:6px 0;'
            'font-family:Times New Roman,serif;color:#1B5E20;font-size:13px;">'
            'No rank changes detected. The ranking is robust to category '
            'weighting method choice.</div>',
            unsafe_allow_html=True)

    st.divider()
    st.markdown("**Overall ranking across category combinations (this weighting scheme set)**")

    wm_options = {"entropy": "Entropy", "critic": "CRITIC", "cilos": "CILOS"}
    sens1_weight_help = {
        "entropy": FIELD_HELP["weight_entropy"],
        "critic": FIELD_HELP["weight_critic"],
        "cilos": FIELD_HELP["weight_cilos"],
    }
    if "sens1_wm" not in st.session_state:
        st.session_state.sens1_wm = (set(st.session_state.sel_weight_methods) - {"equal"}) or {"entropy", "critic", "cilos"}
    st.session_state.sens1_wm.discard("equal")
    cols = st.columns(3)
    for i, (k, lbl) in enumerate(wm_options.items()):
        with cols[i]:
            checked = k in st.session_state.sens1_wm
            new_val = st.checkbox(lbl, value=checked, key=f"sens1wm_{k}",
                                  help=sens1_weight_help.get(k))
            if new_val:
                st.session_state.sens1_wm.add(k)
            else:
                st.session_state.sens1_wm.discard(k)
    if not st.session_state.sens1_wm:
        st.session_state.sens1_wm = {"entropy", "critic", "cilos"}

    sens1_p = st.slider("p for combination view", min_value=0.0, max_value=1.0,
                         value=0.5, step=0.01, key="sens1_p_slider",
                         help=FIELD_HELP["combo_p"])

    combos = get_combinations(l3_cats)
    cat_initial = {c: CAT_SHORT.get(c, CATS[c]["label"][:1]) for c in l3_cats}
    combo_labels = ["+".join(cat_initial[c] for c in combo) for combo in combos]
    n_proc = len(names)

    rank_grid = np.zeros((n_proc, len(combos)), dtype=int)
    for ci, combo in enumerate(combos):
        if len(combo) == 1:
            rank_grid[:, ci] = rank_with_ties(cat_scores[combo[0]], ascending=False)
        else:
            sub_mat = np.array([cat_scores[c] for c in combo])
            sub_w = get_category_weights(sub_mat, st.session_state.sens1_wm)
            sub_weighted = sub_mat * sub_w[:, None]
            sub_ranks = run_mcdm_suite(sub_weighted, sub_w, ALL_MCDM_KEYS)
            psi_combo = calc_psi(sub_ranks, ALL_MCDM_KEYS, sens1_p)
            rank_grid[:, ci] = rank_with_ties(psi_combo, ascending=False)

    apply_mpl_style()
    n_combos_c = len(combos)
    jitter_step = 0.12
    fig_val_combo = go.Figure()
    for pi, name in enumerate(names):
        offset = (pi - (len(names)-1)/2) * jitter_step
        x_jit = [ci + offset for ci in range(n_combos_c)]
        hover = [
            f"<b>{name}</b><br>Combination: {combo_labels[ci]}<br>Rank: {rank_grid[pi, ci]}"
            for ci in range(n_combos_c)
        ]
        fig_val_combo.add_trace(go.Scatter(
            x=x_jit,
            y=rank_grid[pi, :],
            mode="markers",
            name=name,
            marker=dict(size=9, symbol="square",
                        color=PROC_COLORS[pi % len(PROC_COLORS)]),
            hovertemplate="%{customdata}<extra></extra>",
            customdata=hover,
        ))
    fig_val_combo.update_layout(
        xaxis=dict(
            tickmode="array",
            tickvals=list(range(n_combos_c)),
            ticktext=combo_labels,
            tickangle=-90,
            tickfont=dict(size=9, family="Times New Roman"),
            title="Category combination",
            title_font=dict(family="Times New Roman", color="#0D2B5E"),
        ),
        yaxis=dict(
            title="Rank",
            autorange="reversed",
            dtick=1, tick0=1,
            range=[0.5, n_proc + 0.5],
            gridcolor="rgba(0,0,0,0.1)",
            gridwidth=1,
            griddash="dash",
            title_font=dict(family="Times New Roman", color="#0D2B5E"),
            tickfont=dict(family="Times New Roman"),
        ),
        legend=dict(orientation="h", yanchor="bottom", y=1.02,
                    font=dict(family="Times New Roman")),
        height=420,
        margin=dict(l=10, r=10, t=40, b=120),
        plot_bgcolor="white",
        paper_bgcolor="white",
        font=dict(family="Times New Roman", color="#0D2B5E"),
        hoverlabel=dict(font_family="Times New Roman"),
    )
    st.plotly_chart(fig_val_combo, width="stretch")


def validation_power_spectrum():
    st.subheader("8. Power-mean spectrum sensitivity")
    st.caption(
        "GPM combines the selected weighting methods (Entropy, CRITIC, CILOS) with a power mean of exponent p. Here p is swept "
        "from -inf (minimum) through -1 (harmonic), 0 (geometric) and +1 (arithmetic) to +inf "
        "(maximum), and the full MCDM + PSI ranking is recomputed at every p. "
        "The dashed line marks the consolidation carried forward from Step 11."
    )
    names = st.session_state.proc_names
    l3_cats = ordered_l3_cats()
    cat_scores = st.session_state.cat_scores
    if len(l3_cats) < 2:
        st.info("At least two categories are needed for this check.")
        return
    mat = np.array([cat_scores[c] for c in l3_cats])
    psi_p = st.slider("p for PSI compromise rank", min_value=0.0, max_value=1.0,
                      value=0.5, step=0.01, key="spec_psi_p", help=FIELD_HELP["psi_p"])
    methods = list(st.session_state.sel_mcdm_methods) or ALL_MCDM_KEYS
    res = compute_power_spectrum(mat, methods, psi_p=psi_p)
    labels = res["labels"]
    cat_labels = [CATS[c]["label"] for c in l3_cats]

    # ---- rank table -----------------------------------------------------
    rank_rows = []
    for pi, name in enumerate(names):
        row = {"Alternative": name}
        for j, lab in enumerate(labels):
            row[lab] = int(res["ranks"][pi, j])
        rank_rows.append(row)
    df_rank = pd.DataFrame(rank_rows)
    st.markdown("**Compromise rank across the power-mean spectrum**")
    st.dataframe(df_rank, width="stretch", hide_index=True)
    st.session_state["export_power_spectrum"] = df_rank

    changed = [names[i] for i in range(len(names))
               if len(set(res["ranks"][i].tolist())) > 1]
    key_idx = [i for i, p in enumerate(res["p_grid"]) if float(p) in POWER_P_KEY]
    key_changed = [names[i] for i in range(len(names))
                   if len(set(int(res["ranks"][i][j]) for j in key_idx)) > 1]
    if not changed:
        st.markdown(
            '<div style="background:#E8F5E9;border-left:3px solid #16A34A;padding:8px 12px;'
            'border-radius:4px;margin:6px 0;font-family:Times New Roman,serif;color:#1B5E20;'
            'font-size:13px;">No rank changes anywhere on the power-mean spectrum. '
            'The ranking is independent of how the weighting methods are consolidated.</div>',
            unsafe_allow_html=True)
    else:
        msg = ("Rank variation detected: " + ", ".join(changed) + ".")
        if not key_changed:
            msg += " Ranks are stable at p = -1, 0, 1; changes occur only toward the extreme means."
        else:
            msg += " Ranks already change between p = -1, 0 and 1."
        st.markdown(
            '<div style="background:#FFF8E1;border-left:3px solid #D97706;padding:8px 12px;'
            'border-radius:4px;margin:6px 0;font-family:Times New Roman,serif;color:#7B5800;'
            f'font-size:13px;">{msg}</div>', unsafe_allow_html=True)

    # ---- plots (x = (2/pi) * arctan(p) so the whole real line fits) ------------
    xs = [_p_to_x(p) for p in res["p_grid"]]
    tick_p = [-_P_INF, -5, -2, -1, 0, 1, 2, 5, _P_INF]
    tickvals = [_p_to_x(p) for p in tick_p]
    ticktext = ["-inf", "-5", "-2", "-1", "0", "1", "2", "5", "+inf"]
    apply_mpl_style()

    def _decorate(fig, ytitle):
        for kp in POWER_P_KEY:
            fig.add_vline(x=_p_to_x(kp), line_width=1, line_color="#9CA3AF", opacity=0.6)
        fig.add_vline(x=_p_to_x(res["p_fwd"]), line_width=2, line_dash="dash",
                      line_color="#0D2B5E",
                      annotation_text="carried forward", annotation_position="top")
        fig.update_xaxes(tickmode="array", tickvals=tickvals, ticktext=ticktext,
                         title="Power parameter p  (-inf = min, -1 harmonic, 0 geometric, 1 arithmetic, +inf = max)",
                         range=[-1.05, 1.05])
        fig.update_yaxes(title=ytitle)
        fig.update_layout(height=420, margin=dict(l=40, r=20, t=40, b=60),
                          plot_bgcolor="white", paper_bgcolor="white",
                          font=dict(family="Times New Roman", size=13),
                          legend=dict(orientation="h", y=-0.35))

    fig_r = go.Figure()
    jitter = 0.04
    for pi, name in enumerate(names):
        off = (pi - (len(names) - 1) / 2) * jitter
        fig_r.add_trace(go.Scatter(
            x=[x + off * 0 for x in xs], y=res["ranks"][pi] + off,
            mode="lines+markers", name=name,
            line=dict(color=PROC_COLORS[pi % len(PROC_COLORS)], shape="hv"),
            marker=dict(size=7, color=PROC_COLORS[pi % len(PROC_COLORS)]),
            customdata=[[labels[j], int(res["ranks"][pi, j])] for j in range(len(xs))],
            hovertemplate="<b>" + name + "</b><br>p: %{customdata[0]}<br>Rank: %{customdata[1]}<extra></extra>",
        ))
    _decorate(fig_r, "Compromise rank")
    fig_r.update_yaxes(autorange="reversed", dtick=1)
    st.plotly_chart(fig_r, width="stretch")

    # ---- weights ------------------------------------------------------------
    st.markdown("**How the category weights move across the spectrum**")
    fig_w = go.Figure()
    for j, cl in enumerate(cat_labels):
        fig_w.add_trace(go.Scatter(
            x=xs, y=res["weights"][:, j], mode="lines+markers", name=cl,
            customdata=labels,
            hovertemplate="<b>" + cl + "</b><br>p: %{customdata}<br>Weight: %{y:.4f}<extra></extra>",
        ))
    _decorate(fig_w, "Category weight")
    st.plotly_chart(fig_w, width="stretch")

    w_rows = []
    for i, lab in enumerate(labels):
        row = {"p": lab}
        for j, cl in enumerate(cat_labels):
            row[cl] = round(float(res["weights"][i, j]), 4)
        w_rows.append(row)
    with st.expander("Weights table"):
        st.dataframe(pd.DataFrame(w_rows), width="stretch", hide_index=True)


@with_gpm_picker("bc")
def validation_bc_sensitivity():
    st.subheader("2. Benefit/Cost indicator sensitivity")

    l3_cats = ordered_l3_cats()
    names = st.session_state.proc_names
    sel_weight_methods = st.session_state.sel_weight_methods
    sel_mcdm_methods = list(st.session_state.sel_mcdm_methods) or ALL_MCDM_KEYS
    method_ranks = baseline_method_ranks(sel_mcdm_methods)

    c1, c2 = st.columns(2)
    with c1:
        ben_pct = st.slider("Benefit-type indicators (%)", min_value=-25, max_value=25,
                             value=0, step=5, key="bc_ben_slider",
                             help=FIELD_HELP["ben_pct"])
    with c2:
        cost_pct = st.slider("Cost-type indicators (%)", min_value=-25, max_value=25,
                              value=0, step=5, key="bc_cost_slider",
                              help=FIELD_HELP["cost_pct"])

    p_val = st.slider("p value", min_value=0.0, max_value=1.0, value=0.5, step=0.01,
                       key="bc_p_slider", help=FIELD_HELP["psi_p"])

    multi = len(sel_mcdm_methods) > 1
    cols = ["Alternative"] + [METHOD_LABELS[m] for m in sel_mcdm_methods]
    if multi and method_ranks:
        cols.append("PSI Rank (p=0.50)")
        base_psi = calc_psi(method_ranks, sel_mcdm_methods, 0.5)
        base_psi_rank = rank_with_ties(base_psi, ascending=False)

    base_rows = []
    for pi, name in enumerate(names):
        row = [name] + [int(method_ranks[m][pi]) for m in sel_mcdm_methods if m in method_ranks]
        if multi and method_ranks:
            row.append(int(base_psi_rank[pi]))
        base_rows.append(row)

    st.markdown("**Baseline results (Step 13, unperturbed)**")
    st.dataframe(pd.DataFrame(base_rows, columns=cols), width="stretch", hide_index=True)

    rng_bc = np.random.default_rng(42)
    cat_scores_pert = {}
    for ckey in l3_cats:
        raw, benefits = get_raw_matrix(ckey)
        raw_pert = raw.copy()
        n_ind_bc, n_p_bc = raw.shape
        for j in range(n_ind_bc):
            pct = ben_pct if benefits[j] else cost_pct
            if pct == 0:
                raw_pert[j] = raw[j].copy()  # no perturbation at 0%
            else:
                half = abs(pct) * 0.5  # ±50% of the stated % as random spread
                noise = rng_bc.uniform(-half, half, size=n_p_bc)
                factors = 1 + (pct + noise) / 100.0
                raw_pert[j] = np.maximum(raw[j] * factors, 1e-9)
        cat_scores_pert[ckey] = compute_category_score_from_raw(ckey, raw_pert)

    mat = np.array([cat_scores_pert[c] for c in l3_cats])
    w = get_category_weights(mat, sel_weight_methods)
    weighted_mat = mat * w[:, None]
    ranks = run_mcdm_suite(weighted_mat, w, sel_mcdm_methods)

    p_cols = ["Alternative"] + [METHOD_LABELS[m] for m in sel_mcdm_methods]
    if multi:
        p_cols.append(f"PSI Rank (p={p_val:.2f})")
        psi_vals = calc_psi(ranks, sel_mcdm_methods, p_val)
        psi_ranks = rank_with_ties(psi_vals, ascending=False)

    p_rows = []
    for pi, name in enumerate(names):
        row = [name] + [int(ranks[m][pi]) for m in sel_mcdm_methods]
        if multi:
            row.append(int(psi_ranks[pi]))
        p_rows.append(row)

    st.markdown(
        f"**Perturbed results** — Benefit indicators: **{ben_pct:+d}%**, "
        f"Cost indicators: **{cost_pct:+d}%**, p = **{p_val:.2f}**"
    )
    df_bc_export = pd.DataFrame(p_rows, columns=p_cols)
    st.session_state["export_bc_sens"] = df_bc_export
    st.dataframe(df_bc_export, width="stretch", hide_index=True)

    # ── Rank change summary ───────────────────────────────────────────────────
    base_df  = pd.DataFrame(base_rows, columns=cols)
    pert_df  = df_bc_export
    any_rank_change = False
    for m in sel_mcdm_methods:
        ml = METHOD_LABELS[m]
        if ml in base_df.columns and ml in pert_df.columns:
            if not (base_df[ml].values == pert_df[ml].values).all():
                any_rank_change = True
                break
    if multi and method_ranks:
        psi_col_base = "PSI Rank (p=0.50)"
        psi_col_pert = f"PSI Rank (p={p_val:.2f})"
        if psi_col_base in base_df.columns and psi_col_pert in pert_df.columns:
            if not (base_df[psi_col_base].values == pert_df[psi_col_pert].values).all():
                any_rank_change = True

    if not any_rank_change:
        st.markdown(
            f'<div style="background:#E8F5E9;border-left:3px solid #16A34A;'
            f'padding:8px 12px;border-radius:4px;margin:6px 0;'
            f'font-family:Times New Roman,Tinos,serif;font-size:13px;color:#1B5E20;">'
            f'✅ No rank changes detected under {ben_pct:+d}% benefit / '
            f'{cost_pct:+d}% cost perturbation. '
            f'The ranking is robust to this level of indicator uncertainty. '
            f'This is expected when absolute performance differences between '
            f'alternatives are large relative to the perturbation magnitude.</div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f'<div style="background:#FFF8E1;border-left:3px solid #D97706;'
            f'padding:8px 12px;border-radius:4px;margin:6px 0;'
            f'font-family:Times New Roman,Tinos,serif;font-size:13px;color:#7B5800;">'
            f'⚠️ Rank changes detected under {ben_pct:+d}% benefit / '
            f'{cost_pct:+d}% cost perturbation. '
            f'Review which alternatives are sensitive.</div>',
            unsafe_allow_html=True,
        )

    # ── Category score changes ────────────────────────────────────────────────
    st.markdown("**Category score changes under perturbation**")
    st.caption("Even when ranks are unchanged, the magnitude of category scores shifts — "
               "showing the perturbation was applied and the analysis is working correctly.")
    base_scores = st.session_state.cat_scores
    score_rows = []
    for pi, name in enumerate(names):
        row = {"Process": name}
        for ckey in l3_cats:
            orig = float(base_scores[ckey][pi])
            pert = float(cat_scores_pert[ckey][pi])
            delta = pert - orig
            pct_chg = (delta / orig * 100) if orig > 1e-10 else 0.0
            row[f"{CATS[ckey]['label']} (orig)"]   = round(orig, 4)
            row[f"{CATS[ckey]['label']} (pert)"]   = round(pert, 4)
            row[f"{CATS[ckey]['label']} (Δ%)"]     = f"{pct_chg:+.1f}%"
        score_rows.append(row)
    st.dataframe(pd.DataFrame(score_rows), width="stretch",
                 hide_index=True)


@with_gpm_picker("mc")
def validation_monte_carlo():
    st.subheader("3. Monte Carlo uncertainty (Dirichlet)")

    l3_cats = ordered_l3_cats()
    names = st.session_state.proc_names
    n_proc = len(names)
    cat_scores = st.session_state.cat_scores
    final_w = current_final_weights()
    sel_mcdm_methods = list(st.session_state.sel_mcdm_methods) or ALL_MCDM_KEYS

    mat = np.array([cat_scores[c] for c in l3_cats])
    k_value, w_en, w_cr, w_ci = compute_dirichlet_k(mat)

    c1, c2, c3 = st.columns(3)
    with c1:
        st.metric("Data-driven k (inter-method agreement)", f"{k_value:.1f} / 100")
    with c2:
        use_custom_k = st.checkbox("Override k manually", value=False, key="mc_use_custom_k",
                                   help=FIELD_HELP["mc_override"])
        if use_custom_k:
            k_value = st.slider("k value", min_value=1.0, max_value=100.0,
                                 value=float(min(k_value, 50.0)), step=1.0, key="mc_k_override",
                                 help=FIELD_HELP["mc_k"])
    with c3:
        p_val = st.slider("p value (for PSI compromise rank)", min_value=0.0, max_value=1.0,
                           value=0.5, step=0.01, key="mc_p_slider",
                           help=FIELD_HELP["psi_p"])

    with st.expander("Show Entropy/CRITIC/CILOS weights used to compute k"):
        wdf = pd.DataFrame(
            [w_en, w_cr, w_ci], index=["Entropy", "CRITIC", "CILOS"],
            columns=[CATS[c]["label"] for c in l3_cats],
        ).round(4)
        st.dataframe(wdf, width="stretch")

    run_mc = st.button("Run Monte Carlo simulation (10,000 iterations)", type="primary")
    sig = _verification_signature()

    if run_mc:
        n_iter = 10000
        alpha_scale = 1.0 + (k_value / 100.0) * 49.0  # range 1-50
        alpha = np.maximum(final_w * alpha_scale, 0.05)

        rng = np.random.default_rng()
        draws = rng.dirichlet(alpha, size=n_iter)

        rank_counts = {m: np.zeros((n_proc, n_proc), dtype=int) for m in sel_mcdm_methods}
        psi_rank_counts = np.zeros((n_proc, n_proc), dtype=int) if len(sel_mcdm_methods) > 1 else None

        progress = st.progress(0, text="Running Monte Carlo simulation...")
        batch = max(1, n_iter // 20)

        for it in range(n_iter):
            w_draw = draws[it]
            weighted_mat = mat * w_draw[:, None]
            ranks_draw = run_mcdm_suite(weighted_mat, w_draw, sel_mcdm_methods)
            for m in sel_mcdm_methods:
                for pi in range(n_proc):
                    r = ranks_draw[m][pi]
                    rank_counts[m][pi, r - 1] += 1
            if psi_rank_counts is not None:
                psi_vals = calc_psi(ranks_draw, sel_mcdm_methods, p_val)
                psi_ranks = rank_with_ties(psi_vals, ascending=False)
                for pi in range(n_proc):
                    psi_rank_counts[pi, psi_ranks[pi] - 1] += 1
            if it % batch == 0:
                progress.progress(min(1.0, it / n_iter), text=f"Running Monte Carlo simulation... {it}/{n_iter}")
        progress.progress(1.0, text="Done.")

        st.session_state.mc_rank_counts = rank_counts
        st.session_state["export_mc"] = rank_counts
        st.session_state.mc_psi_rank_counts = psi_rank_counts
        st.session_state.mc_n_iter = n_iter
        st.session_state.mc_methods_used = sel_mcdm_methods
        st.session_state.mc_k_value = k_value
        st.session_state.mc_sig = sig

    if "mc_rank_counts" in st.session_state and st.session_state.get("mc_sig") != sig:
        st.info("Inputs have changed since the last Monte Carlo run. "
                "Click Run Monte Carlo simulation to update the results.")
    elif "mc_rank_counts" in st.session_state:
        rank_counts = st.session_state.mc_rank_counts
        psi_rank_counts = st.session_state.mc_psi_rank_counts
        n_iter = st.session_state.mc_n_iter
        methods_used = st.session_state.mc_methods_used

        st.markdown(
            f"**Results from {n_iter:,} iterations** "
            f"(k = {st.session_state.mc_k_value:.1f}, rank distribution as % of draws)"
        )

        for m in methods_used:
            st.markdown(f"**{METHOD_LABELS[m]}**")
            pct_table = (rank_counts[m] / n_iter * 100).round(1)
            df = pd.DataFrame(pct_table, index=names, columns=[f"Rank {r+1}" for r in range(n_proc)])
            st.dataframe(df, width="stretch")

        if psi_rank_counts is not None:
            st.markdown(f"**PSI compromise rank (p={p_val:.2f})**")
            pct_table = (psi_rank_counts / n_iter * 100).round(1)
            df = pd.DataFrame(pct_table, index=names, columns=[f"Rank {r+1}" for r in range(n_proc)])
            st.dataframe(df, width="stretch")



# ============================================================================
# STEP 15 - AUXILIARY ASSESSMENT (optional)
# ============================================================================





@with_gpm_picker("acw")
def analytics_category_weighted_contribution():
    """
    Category contribution to weighted MCDM input analysis.

    Formulae (from PRISM methodology):
      S_c,i  = CategoryScore_c,i × w_c^GPM
      T_i    = Σ_c S_c,i
      Pct^PSI_c,i = (S_c,i / T_i) × 100
      PSI_c,i = PSI_i × (S_c,i / T_i)

    Each row sums to 100% — directly linked to PSI.
    """
    st.subheader("A. Category contribution to weighted MCDM input")

    names     = st.session_state.proc_names
    n_proc    = len(names)
    l3_cats   = ordered_l3_cats()
    cat_scores = st.session_state.cat_scores
    final_w   = current_final_weights()
    sel_mcdm  = list(st.session_state.sel_mcdm_methods) or ALL_MCDM_KEYS
    method_ranks = baseline_method_ranks(sel_mcdm)
    multi     = len(sel_mcdm) > 1

    p_val = st.slider("p value (PSI)", min_value=0.0, max_value=1.0,
                       value=0.5, step=0.01, key="cat_contrib_p",
                       help=FIELD_HELP["psi_p"])

    # ── Step 1: S_c,i = CategoryScore × w_c^GPM ─────────────────────────────
    S = np.array([cat_scores[c] * final_w[ci]
                  for ci, c in enumerate(l3_cats)])  # (n_cats, n_proc)

    # ── Step 2: T_i = Σ_c S_c,i ─────────────────────────────────────────────
    T = S.sum(axis=0)  # (n_proc,)

    # ── Step 3: Pct^PSI_c,i = S_c,i / T_i × 100 ─────────────────────────────
    pct = np.where(T > 0, S / T * 100, 0.0)  # (n_cats, n_proc)

    # ── Step 4: PSI scores for reference ─────────────────────────────────────
    if multi and method_ranks:
        psi_scores = calc_psi(method_ranks, sel_mcdm, p_val)
    else:
        psi_scores = np.ones(n_proc)

    shorts = proc_short_labels(names)

    # ── Chart A: Stacked 100% bar — Pct^PSI per category ─────────────────────
    st.markdown(
        "<p style='font-family:Times New Roman,Tinos,serif;font-size:13px;"
        "color:#0D2B5E;margin:4px 0;'>"
        "<b>Pct<sub>c,i</sub></b> = "
        "(<i>S<sub>c,i</sub></i> / <i>T<sub>i</sub></i>) × 100 &nbsp;|&nbsp; "
        "<i>S<sub>c,i</sub></i> = CategoryScore<sub>c,i</sub> × <i>w<sub>c</sub><sup>GPM</sup></i>"
        "</p>",
        unsafe_allow_html=True,
    )

    apply_mpl_style()
    fig, ax = plt.subplots(figsize=(max(5, n_proc * 1.5), 3.8))
    bottoms = np.zeros(n_proc)
    for ci, ckey in enumerate(l3_cats):
        ax.bar(shorts, pct[ci], bottom=bottoms,
               color=CATS[ckey]["color"], label=CATS[ckey]["label"],
               edgecolor="white", linewidth=0.5)
        bottoms += pct[ci]
    ax.set_ylabel("% contribution to weighted MCDM input", fontsize=10)
    ax.set_ylim(0, 105)
    ax.axhline(y=100, color="#0D2B5E", linewidth=0.5, linestyle="--", alpha=0.4)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.14),
              ncol=min(len(l3_cats), 3), fontsize=8, frameon=False)
    ax.tick_params(labelsize=9)
    plt.tight_layout()
    mpl_show(fig)

    # ── Table A: Pct^PSI per category ────────────────────────────────────────
    st.markdown("**% contribution of each category to the weighted MCDM input $T_i$ (each row sums to 100%)**")
    rows_pct = []
    for pi, name in enumerate(names):
        row = {"Process": name, "PSI rank": int(rank_with_ties(psi_scores, ascending=False)[pi]), "PSI score (ref)": round(float(psi_scores[pi]), 4)}
        for ci, ckey in enumerate(l3_cats):
            row[f"{CATS[ckey]['label']} (%)"] = round(float(pct[ci, pi]), 1)
        row["Total (%)"] = 100.0
        rows_pct.append(row)
    df_pct = pd.DataFrame(rows_pct)
    st.session_state["export_cat_contrib"] = df_pct
    st.dataframe(df_pct, width="stretch", hide_index=True)



    # ── GPM weights reference ─────────────────────────────────────────────────
    with st.expander("GPM category weights"):
        w_rows = [{"Category": CATS[l3_cats[ci]]["label"],
                   "GPM weight": round(float(final_w[ci]), 4),
                   "Weight (%)": round(float(final_w[ci]) * 100, 1)}
                  for ci in range(len(l3_cats))]
        st.dataframe(pd.DataFrame(w_rows), width="stretch", hide_index=True)


@with_gpm_picker("acomb")
def analytics_combined_contribution():
    """
    Combined contribution analysis — nested donut per process.

    Inner ring: categories sized by Pct_c,i = S_c,i / T_i × 100
                % label shown inside each slice
    Outer ring: indicators sized by Pct^PSI_j,i = n2×w^MEREC×w^GPM / T × 100
                leader lines to labels outside the ring for ALL indicators
    Centre:     short process name + PSI score
    """
    st.subheader("1. Contribution analysis")

    names    = st.session_state.proc_names
    n_proc   = len(names)
    l3_cats  = ordered_l3_cats()
    n2_data  = st.session_state.n2_data
    merec_w  = st.session_state.merec_w
    final_w  = current_final_weights()
    sel_mcdm = list(st.session_state.sel_mcdm_methods) or ALL_MCDM_KEYS
    method_ranks = baseline_method_ranks(sel_mcdm)
    multi    = len(sel_mcdm) > 1

    p_val = st.slider("p value (PSI)", min_value=0.0, max_value=1.0,
                       value=0.5, step=0.01, key="combined_contrib_p",
                       help=FIELD_HELP["psi_p"])

    if multi and method_ranks:
        psi_scores = calc_psi(method_ranks, sel_mcdm, p_val)
    else:
        psi_scores = np.ones(n_proc)

    # ── Pre-compute S_c,i and T_i ─────────────────────────────────────────────
    S_cat = np.array([
        st.session_state.cat_scores[c] * final_w[ci]
        for ci, c in enumerate(l3_cats)
    ])
    T = S_cat.sum(axis=0)
    cat_pct = np.where(T > 0, S_cat / T * 100, 0.0)

    # ── Build flat indicator lists ─────────────────────────────────────────────
    ind_labels  = []
    ind_units_l = []
    ind_cat_key = []
    ind_psi_pct = []   # (n_ind_total, n_proc)

    for ci, ckey in enumerate(l3_cats):
        ind_names, ind_units, _ = get_full_indicators(ckey)
        n_ind = len(ind_names)
        n2    = n2_data[ckey]
        w_ind = merec_w[ckey]
        u     = n2 * w_ind[:, None]
        psi_pct = np.where(T > 0, u * final_w[ci] / T * 100, 0.0)
        for j in range(n_ind):
            ind_labels.append(ind_names[j])
            ind_units_l.append(ind_units[j])
            ind_cat_key.append(ckey)
            ind_psi_pct.append(psi_pct[j])

    ind_psi_pct = np.array(ind_psi_pct)  # (n_total, n_proc)
    n_total = len(ind_labels)
    n_cats  = len(l3_cats)

    shorts_c = proc_short_labels(names)

    # ── Pre-build outer colours ────────────────────────────────────────────────
    cat_counts = {}
    for ck in ind_cat_key:
        cat_counts[ck] = cat_counts.get(ck, 0) + 1
    cat_idx = {}
    outer_colors_base = []
    for j in range(n_total):
        ck    = ind_cat_key[j]
        idx   = cat_idx.get(ck, 0)
        count = cat_counts[ck]
        alpha = 0.42 + 0.58 * (idx / max(count - 1, 1))
        hex_c = CATS[ck]["color"].lstrip("#")
        r,g,b = (int(hex_c[i:i+2],16)/255 for i in (0,2,4))
        outer_colors_base.append((r, g, b, alpha))
        cat_idx[ck] = idx + 1

    # ── Shared legend (same categories and indicators for every alternative) ──
    from matplotlib.patches import Patch
    col_entries = []
    for ck in l3_cats:
        entries = [(Patch(facecolor=CATS[ck]["color"], edgecolor="white"), CATS[ck]["label"], True)]
        entries += [(Patch(facecolor=outer_colors_base[j], edgecolor="white"), ind_labels[j], False)
                    for j in range(n_total) if ind_cat_key[j] == ck]
        col_entries.append(entries)
    n_rows = max(len(e) for e in col_entries)
    handles, labels, bold = [], [], []
    for entries in col_entries:          # legend fills column by column
        entries = entries + [(Patch(alpha=0), "", False)] * (n_rows - len(entries))
        for h, lab, is_hdr in entries:
            handles.append(h); labels.append(lab); bold.append(is_hdr)
    apply_mpl_style()
    fig_leg, ax_leg = plt.subplots(figsize=(max(2.6 * n_cats, 6.0), 0.30 * n_rows + 0.3))
    ax_leg.axis("off")
    leg = ax_leg.legend(handles, labels, ncol=n_cats, loc="center", frameon=False,
                        prop={"family": "Times New Roman", "size": 11},
                        handlelength=1.4, handleheight=1.0, columnspacing=2.0,
                        labelspacing=0.45)
    for txt, is_hdr in zip(leg.get_texts(), bold):
        if is_hdr:
            txt.set_fontweight("bold")
    st.markdown("**Legend** — inner ring: categories (bold); outer ring: indicators. "
                "Values are % of each alternative's weighted MCDM input.")
    mpl_show(fig_leg, alt="Legend for the contribution donuts")

    def _text_color(rgba):
        r_, g_, b_ = mcolors.to_rgb(rgba)
        a_ = mcolors.to_rgba(rgba)[3]
        r_, g_, b_ = (a_ * c + (1 - a_) for c in (r_, g_, b_))  # over white
        return "#111111" if 0.299 * r_ + 0.587 * g_ + 0.114 * b_ > 0.62 else "white"

    def _draw_donut(pi, name):
        apply_mpl_style()
        fig, ax = plt.subplots(figsize=(6.2, 6.2))
        ax.set_aspect("equal")
        inner_sizes  = [float(cat_pct[ci, pi]) for ci in range(n_cats)]
        inner_colors = [CATS[ckey]["color"] for ckey in l3_cats]
        outer_vals   = [float(ind_psi_pct[j, pi]) for j in range(n_total)]
        outer_sizes  = [max(v, 0.001) for v in outer_vals]

        wedges_inner, _ = ax.pie(
            inner_sizes, radius=0.62, colors=inner_colors, startangle=90,
            wedgeprops=dict(width=0.30, edgecolor="white", linewidth=2.0),
            labels=None, counterclock=False)
        wedges_outer, _ = ax.pie(
            outer_sizes, radius=1.18, colors=outer_colors_base, startangle=90,
            wedgeprops=dict(width=0.52, edgecolor="white", linewidth=1.0),
            labels=None, counterclock=False)

        # Centre — short process name + PSI
        ax.text(0, 0.07, shorts_c[pi], ha="center", va="center", fontsize=15,
                fontweight="bold", fontfamily="Times New Roman", color="#0D2B5E")
        if multi and method_ranks:
            ax.text(0, -0.12, f"PSI  {psi_scores[pi]:.4f}", ha="center", va="center",
                    fontsize=9, fontfamily="Times New Roman", color="#444444")

        # Inner ring — category values only; slices too thin for text are
        # listed under the chart instead
        small_cats = []
        for ci, (wedge, sz) in enumerate(zip(wedges_inner, inner_sizes)):
            if round(sz, 1) <= 0.0:
                continue
            if sz < 4.0:
                small_cats.append(f"{CATS[l3_cats[ci]]['label']} {sz:.1f}%")
                continue
            a = np.deg2rad((wedge.theta1 + wedge.theta2) / 2)
            ax.text(0.47 * np.cos(a), 0.47 * np.sin(a), f"{sz:.1f}%",
                    ha="center", va="center", fontsize=9,
                    fontweight="bold", fontfamily="Times New Roman", color="white")
        if small_cats:
            ax.text(0, -1.52, "Inner ring: " + ", ".join(small_cats), ha="center",
                    va="center", fontsize=9, fontfamily="Times New Roman", color="#444444")

        # Outer ring — values inside large wedges, outside (with leader) for small ones
        outside = {1: [], -1: []}
        for j, (wedge, val) in enumerate(zip(wedges_outer, outer_vals)):
            if round(val, 1) <= 0.0:
                continue
            a = np.deg2rad((wedge.theta1 + wedge.theta2) / 2)
            if val >= 4.0:
                ax.text(0.92 * np.cos(a), 0.92 * np.sin(a), f"{val:.1f}%",
                        ha="center", va="center", fontsize=10,
                        fontfamily="Times New Roman",
                        color=_text_color(outer_colors_base[j]))
            else:
                side = 1 if np.cos(a) >= 0 else -1
                outside[side].append([1.30 * np.sin(a), a, val])

        R_LBL, GAP, Y_MAX = 1.30, 0.115, 1.40
        for side, items in outside.items():
            if not items:
                continue
            items.sort(key=lambda t: t[0])
            ys = [t[0] for t in items]
            for k in range(1, len(ys)):                 # push apart upwards
                ys[k] = max(ys[k], ys[k - 1] + GAP)
            over = ys[-1] - Y_MAX
            if over > 0:                                # shift back into range
                ys = [y - over for y in ys]
                for k in range(len(ys) - 2, -1, -1):
                    ys[k] = min(ys[k], ys[k + 1] - GAP)
            for (_, a, val), y in zip(items, ys):
                x = side * max(np.sqrt(max(R_LBL ** 2 - y ** 2, 0.0)), 0.30)
                x0, y0 = 1.19 * np.cos(a), 1.19 * np.sin(a)
                ax.plot([x0, x - side * 0.03], [y0, y], color="#888888", lw=0.7)
                ax.text(x, y, f"{val:.1f}%", ha="left" if side > 0 else "right",
                        va="center", fontsize=9.5, fontfamily="Times New Roman",
                        color="#111111")

        ax.set_xlim(-1.45, 1.45)
        ax.set_ylim(-1.45, 1.45)
        ax.set_title(name, fontsize=13, fontweight="bold",
                     fontfamily="Times New Roman", color="#0D2B5E", pad=6)
        plt.tight_layout()
        mpl_show(fig, alt=f"Contribution donut for {name}")

    # ── Donuts, two per row ───────────────────────────────────────────────────
    for row_start in range(0, n_proc, 2):
        cols_d = st.columns(2)
        for k, pi in enumerate(range(row_start, min(row_start + 2, n_proc))):
            with cols_d[k]:
                name = names[pi]
                if not (np.isfinite(cat_pct[:, pi]).all() and cat_pct[:, pi].sum() > 0):
                    st.caption(f"{name}: no contribution to chart (its weighted score total is 0).")
                    continue
                _draw_donut(pi, name)

    # ── Summary tables in expander ────────────────────────────────────────────
    with st.expander("Detailed contribution tables"):
        # Category table
        st.markdown("**Category contribution to weighted MCDM input**")
        rows_cat = []
        for pi, pname in enumerate(names):
            row = {"Process": pname,
                   "PSI rank": int(rank_with_ties(psi_scores,
                                                   ascending=False)[pi])}
            for ci, ckey in enumerate(l3_cats):
                row[f"{CATS[ckey]['label']} (%)"] = round(
                    float(cat_pct[ci, pi]), 1)
            row["Total (%)"] = 100.0
            rows_cat.append(row)
        st.dataframe(pd.DataFrame(rows_cat),
                     width="stretch", hide_index=True)
        st.divider()

        # Indicator table per category
        for ci, ckey in enumerate(l3_cats):
            cat = CATS[ckey]
            ind_names, ind_units, _ = get_full_indicators(ckey)
            n_ind = len(ind_names)
            n2    = n2_data[ckey]
            w_ind = merec_w[ckey]
            u     = n2 * w_ind[:, None]
            cat_total = u.sum(axis=0)
            shares = np.where(cat_total > 0, u / cat_total * 100, 0.0)
            psi_pct_this = np.where(T > 0,
                                    u * final_w[ci] / T * 100, 0.0)

            st.markdown(
                f"<span style='background:{cat['bg']};color:{cat['color']};"
                f"padding:2px 10px;border-radius:12px;font-size:13px;"
                f"font-weight:600;font-family:Times New Roman,Tinos,serif;'>"
                f"{cat['label']}</span>", unsafe_allow_html=True,
            )
            rows_ind = []
            for j in range(n_ind):
                row = {"Indicator": f"{ind_names[j]} ({ind_units[j]})",
                       "MEREC weight": round(float(w_ind[j]), 4)}
                for pi, pname in enumerate(names):
                    row[f"{pname} within-cat (%)"] = round(
                        float(shares[j, pi]), 1)
                for pi, pname in enumerate(names):
                    row[f"{pname} full (%)"] = round(
                        float(psi_pct_this[j, pi]), 1)
                rows_ind.append(row)
            tot_row = {"Indicator": "Total", "MEREC weight": None}
            for pi, pname in enumerate(names):
                tot_row[f"{pname} within-cat (%)"] = 100.0
                tot_row[f"{pname} full (%)"] = round(
                    float(psi_pct_this[:, pi].sum()), 1)
            rows_ind.append(tot_row)
            st.dataframe(pd.DataFrame(rows_ind),
                         width="stretch", hide_index=True)
            st.write("")



@with_gpm_picker("aloo")
def analytics_leave_one_out():
    st.subheader("B. Leave-one-out category analysis")
    
    names = st.session_state.proc_names
    n_proc = len(names)
    l3_cats = ordered_l3_cats()
    cat_scores = st.session_state.cat_scores
    sel_weight_methods = st.session_state.sel_weight_methods
    sel_mcdm_methods = list(st.session_state.sel_mcdm_methods) or ALL_MCDM_KEYS
    method_ranks = baseline_method_ranks(sel_mcdm_methods)
    multi = len(sel_mcdm_methods) > 1

    if len(l3_cats) < 2:
        st.warning("Need at least 2 categories selected for leave-one-out analysis.")
        return

    p_val = st.slider("p value (PSI)", min_value=0.0, max_value=1.0,
                       value=0.5, step=0.01, key="loo_p_slider",
                       help=FIELD_HELP["psi_p"])

    # ── Baseline PSI ranks ────────────────────────────────────────────────────
    if multi and method_ranks:
        base_psi = calc_psi(method_ranks, sel_mcdm_methods, p_val)
        base_psi_ranks = rank_with_ties(base_psi, ascending=False)
    else:
        st.warning("Need at least 2 MCDM methods for PSI-based leave-one-out.")
        return

    # ── Leave-one-out runs ────────────────────────────────────────────────────
    loo_results = {}  # ckey -> psi_ranks array

    for excl_ci, excl_ckey in enumerate(l3_cats):
        reduced_cats = [c for c in l3_cats if c != excl_ckey]
        mat_red = np.array([cat_scores[c] for c in reduced_cats])
        w_red = get_category_weights(mat_red, sel_weight_methods)
        wm_red = mat_red * w_red[:, None]
        ranks_red = run_mcdm_suite(wm_red, w_red, sel_mcdm_methods)
        psi_red = calc_psi(ranks_red, sel_mcdm_methods, p_val)
        loo_results[excl_ckey] = rank_with_ties(psi_red, ascending=False)

    # ── Rank change matrix ────────────────────────────────────────────────────
    st.markdown("**Rank change when each category is excluded**")

    matrix_rows = []
    any_change = False
    for excl_ckey in l3_cats:
        row = {"Category excluded": CATS[excl_ckey]["label"]}
        for pi, name in enumerate(names):
            base_r = int(base_psi_ranks[pi])
            new_r = int(loo_results[excl_ckey][pi])
            delta = new_r - base_r
            if delta != 0:
                any_change = True
            row[f"{name} (Δ rank)"] = (f"+{delta}" if delta > 0 else
                                        str(delta) if delta != 0 else "—")
        matrix_rows.append(row)

    df_matrix = pd.DataFrame(matrix_rows)
    st.dataframe(df_matrix, width="stretch", hide_index=True)

    # ── Heatmap ───────────────────────────────────────────────────────────────
    z_vals = []
    for excl_ckey in l3_cats:
        row_z = []
        for pi in range(n_proc):
            delta = int(loo_results[excl_ckey][pi]) - int(base_psi_ranks[pi])
            row_z.append(delta)
        z_vals.append(row_z)



    # ── Within-category ranking ───────────────────────────────────────────────
    st.divider()
    st.markdown("**Within-category ranking**")

    wc_rows = []
    for ckey in l3_cats:
        scores = cat_scores[ckey]
        ranks = rank_with_ties(scores, ascending=False)
        row = {"Category": CATS[ckey]["label"]}
        for pi, name in enumerate(names):
            row[f"{name} (score)"] = round(float(scores[pi]), 4)
            row[f"{name} (rank)"] = int(ranks[pi])
        wc_rows.append(row)
    st.dataframe(pd.DataFrame(wc_rows), width="stretch", hide_index=True)

    # ── Interpretation ────────────────────────────────────────────────────────
    st.divider()
    if not any_change:
        st.markdown('<div style="background:#E8F5E9;border-left:3px solid #16A34A;padding:8px 12px;border-radius:4px;margin:6px 0;font-family:Times New Roman,Tinos,Times,serif;color:#1B5E20;font-size:13px;">No rank changes detected across all leave-one-out runs. The PSI ranking is robust to the exclusion of any single category.</div>', unsafe_allow_html=True)
    else:
        critical = []
        for excl_ckey in l3_cats:
            for pi in range(n_proc):
                delta = int(loo_results[excl_ckey][pi]) - int(base_psi_ranks[pi])
                if delta != 0:
                    critical.append(CATS[excl_ckey]["label"])
                    break
        critical = list(dict.fromkeys(critical))
        st.warning(
            f"⚠️ Rank changes detected when the following "
            f"{'category is' if len(critical) == 1 else 'categories are'} excluded: "
            f"**{', '.join(critical)}**. "
            f"{'This category is' if len(critical) == 1 else 'These categories are'} "
            f"critical to the current ranking."
        )


@with_gpm_picker("ailoo")
def analytics_indicator_loo():
    st.subheader("B. Leave-one-out indicator analysis")

    names = st.session_state.proc_names
    l3_cats = ordered_l3_cats()
    cat_scores = st.session_state.cat_scores
    sel_weight_methods = st.session_state.sel_weight_methods
    sel_mcdm_methods = list(st.session_state.sel_mcdm_methods) or ALL_MCDM_KEYS
    method_ranks = baseline_method_ranks(sel_mcdm_methods)
    multi = len(sel_mcdm_methods) > 1

    if not multi:
        st.warning("Need at least 2 MCDM methods for PSI-based leave-one-out.")
        return

    p_val = st.slider("p value (PSI)", min_value=0.0, max_value=1.0,
                       value=0.5, step=0.01, key="ind_loo_p",
                       help=FIELD_HELP["psi_p"])

    # Baseline PSI ranks
    base_psi = calc_psi(method_ranks, sel_mcdm_methods, p_val)
    base_psi_ranks = rank_with_ties(base_psi, ascending=False)

    # Run leave-one-out per indicator per category
    def run_loo(excl_ckey, excl_j):
        """Rerun pipeline excluding indicator j from category excl_ckey."""
        new_cat_scores = {}
        for ckey in l3_cats:
            ind_names_, ind_units_, benefits_ = get_full_indicators(ckey)
            n_ind_ = len(ind_names_)
            raw, _ = get_raw_matrix(ckey)

            if ckey == excl_ckey and n_ind_ > 1:
                # Remove row j
                keep = [jj for jj in range(n_ind_) if jj != excl_j]
                raw_red = raw[keep, :]
                ben_red = [benefits_[jj] for jj in keep]
                nm = np.zeros_like(raw_red)
                n2 = np.zeros_like(raw_red)
                for jj in range(len(keep)):
                    nm[jj] = merec_norm(raw_red[jj], ben_red[jj])
                    n2[jj] = n2_norm(raw_red[jj], ben_red[jj])
                w = merec_weights(nm)
                new_cat_scores[ckey] = (n2 * w[:, None]).sum(axis=0)
            else:
                new_cat_scores[ckey] = cat_scores[ckey]

        mat = np.array([new_cat_scores[c] for c in l3_cats])
        w_cat = get_category_weights(mat, sel_weight_methods)
        wm = mat * w_cat[:, None]
        ranks_ = run_mcdm_suite(wm, w_cat, sel_mcdm_methods)
        psi_ = calc_psi(ranks_, sel_mcdm_methods, p_val)
        return rank_with_ties(psi_, ascending=False)

    any_change = False

    for ckey in l3_cats:
        cat = CATS[ckey]
        ind_names, ind_units, _ = get_full_indicators(ckey)
        n_ind = len(ind_names)

        if n_ind < 2:
            st.markdown(
                f"<span style='background:{cat['bg']};color:{cat['color']};"
                f"padding:2px 10px;border-radius:12px;font-size:13px;font-weight:600;"
                f"font-family:Times New Roman,Tinos,Times,serif;'>"
                f"{cat['label']}</span> — only one indicator, skip.", 
                unsafe_allow_html=True,
            )
            st.write("")
            continue

        st.markdown(
            f"<span style='background:{cat['bg']};color:{cat['color']};"
            f"padding:2px 10px;border-radius:12px;font-size:13px;font-weight:600;"
            f"font-family:Times New Roman,Tinos,Times,serif;'>"
            f"{cat['label']}</span>", unsafe_allow_html=True,
        )

        # Build rank change matrix for this category
        matrix_rows = []
        z_vals = []
        ind_labels = [f"{ind_names[j]} ({ind_units[j]})" for j in range(n_ind)]

        for j in range(n_ind):
            new_ranks = run_loo(ckey, j)
            row = {"Indicator excluded": ind_labels[j]}
            row_z = []
            for pi, name in enumerate(names):
                delta = int(new_ranks[pi]) - int(base_psi_ranks[pi])
                if delta != 0:
                    any_change = True
                row[f"{name} (Δ rank)"] = (
                    f"+{delta}" if delta > 0 else str(delta) if delta != 0 else "—"
                )
                row_z.append(delta)
            matrix_rows.append(row)
            z_vals.append(row_z)

        st.dataframe(pd.DataFrame(matrix_rows),
                     width="stretch", hide_index=True)

        # Heatmap per category

        st.write("")

    # Overall interpretation
    st.divider()
    if not any_change:
        st.markdown('<div style="background:#E8F5E9;border-left:3px solid #16A34A;padding:8px 12px;border-radius:4px;margin:6px 0;font-family:Times New Roman,Tinos,Times,serif;color:#1B5E20;font-size:13px;">No rank changes detected across all indicator leave-one-out runs. The PSI ranking is robust to the exclusion of any single indicator.</div>', unsafe_allow_html=True)
    else:
        st.warning(
            "⚠️ One or more rank changes detected. "
            "Indicators highlighted in red above are critical to the current ranking — "
            "their removal alters the final alternative order."
        )


@with_gpm_picker("astake")
def analytics_stakeholder_preference():
    st.subheader("3. Stakeholder preference simulation")
    
    names = st.session_state.proc_names
    n_proc = len(names)
    l3_cats = ordered_l3_cats()
    cat_scores = st.session_state.cat_scores
    sel_mcdm_methods = list(st.session_state.sel_mcdm_methods) or ALL_MCDM_KEYS
    method_ranks = baseline_method_ranks(sel_mcdm_methods)
    final_w = current_final_weights()
    multi = len(sel_mcdm_methods) > 1

    cat_labels = [CATS[c]["label"] for c in l3_cats]
    n_cats = len(l3_cats)

    stakeholder = "Stakeholder"

    # ── p value ───────────────────────────────────────────────────────────────
    p_val = st.slider("p value (PSI)", min_value=0.0, max_value=1.0,
                       value=0.5, step=0.01, key="sh_p_slider",
                       help=FIELD_HELP["psi_p"])

    # ── Category weight sliders ───────────────────────────────────────────────
    st.markdown("**Adjust category weights (%)**")

    # Largest-remainder rounding so the default sliders add up to exactly 100.
    raw_pct = np.asarray(final_w, dtype=float) * 100
    defaults = np.floor(raw_pct).astype(int)
    for i in np.argsort(-(raw_pct - defaults))[:max(0, 100 - int(defaults.sum()))]:
        defaults[i] += 1

    custom_weights = {}
    for ci, ckey in enumerate(l3_cats):
        cat = CATS[ckey]
        c1, c2 = st.columns([1, 3])
        with c1:
            st.markdown(
                f"<span style='background:{cat['bg']};color:{cat['color']};"
                f"padding:2px 10px;border-radius:10px;font-size:13px;font-weight:600;"
                f"font-family:Times New Roman,Tinos,Times,serif;'>"
                f"{cat['label']}</span>", unsafe_allow_html=True,
            )
        with c2:
            default_val = int(defaults[ci])
            val = st.slider(
                cat["label"], min_value=0, max_value=100,
                value=st.session_state.get(f"sh_w_{ckey}", default_val),
                step=1, key=f"sh_w_{ckey}",
                label_visibility="collapsed",
                help=FIELD_HELP["stakeholder_weight"],
            )
        custom_weights[ckey] = val

    total = sum(custom_weights.values())
    c1, c2 = st.columns([3, 1])
    with c1:
        st.progress(min(total / 100, 1.0))
    with c2:
        if total == 100:
            st.success(f"Total: {total}% ✅")
        else:
            st.error(f"Total: {total}%")

    if total != 100:
        st.error("Adjust weights to sum to exactly 100% before running.")
        return

    # ── Run button: results stay visible until the inputs they used change ──
    sig = _verification_signature(tuple(custom_weights[c] for c in l3_cats), float(p_val))
    if st.button("Run simulation →", type="primary", key="sh_run"):
        st.session_state["sh_results"] = {"sig": sig}
    res = st.session_state.get("sh_results")
    if res is None:
        return
    if res["sig"] != sig:
        st.info("Weights or inputs have changed since the last simulation. "
                "Click Run simulation to update the results.")
        return

    # ── Original ranking ──────────────────────────────────────────────────────
    if multi and method_ranks:
        base_psi = calc_psi(method_ranks, sel_mcdm_methods, p_val)
        base_psi_ranks = rank_with_ties(base_psi, ascending=False)
    else:
        st.warning("Need at least 2 MCDM methods for PSI ranking.")
        return

    # ── Rerun pipeline with custom weights ────────────────────────────────────
    w_custom = np.array([custom_weights[c] / 100.0 for c in l3_cats])
    mat = np.array([cat_scores[c] for c in l3_cats])
    wm_custom = mat * w_custom[:, None]
    ranks_custom = run_mcdm_suite(wm_custom, w_custom, sel_mcdm_methods)
    psi_custom = calc_psi(ranks_custom, sel_mcdm_methods, p_val)
    psi_ranks_custom = rank_with_ties(psi_custom, ascending=False)

    # ── Comparison table ──────────────────────────────────────────────────────
    st.divider()
    st.markdown(f"**Ranking comparison — Original GPM vs {stakeholder}**")

    comp_rows = []
    any_change = False
    for pi, name in enumerate(names):
        orig_r = int(base_psi_ranks[pi])
        new_r = int(psi_ranks_custom[pi])
        delta = new_r - orig_r
        if delta != 0:
            any_change = True
        comp_rows.append({
            "Alternative": name,
            "Original PSI rank (GPM)": orig_r,
            f"New PSI rank ({stakeholder})": new_r,
            "Rank change": (f"+{delta}" if delta > 0
                            else str(delta) if delta != 0 else "—"),
        })

    df_sh = pd.DataFrame(comp_rows)
    st.session_state["export_stakeholder"] = df_sh
    st.dataframe(df_sh, width="stretch", hide_index=True)

    if any_change:
        st.warning(
            f"⚠️ The ranking changes under {stakeholder}'s weights. "
            "The current GPM-based ranking is sensitive to this stakeholder's priorities."
        )
    else:
        st.markdown('<div style="background:#E8F5E9;border-left:3px solid #16A34A;padding:8px 12px;border-radius:4px;margin:6px 0;font-family:Times New Roman,Tinos,Times,serif;color:#1B5E20;font-size:13px;">The ranking is identical under the custom weights. The result is robust to this stakeholder profile.</div>', unsafe_allow_html=True)

    # ── Method-by-method breakdown ────────────────────────────────────────────
    st.divider()
    st.markdown(f"**Method-by-method ranking under {stakeholder}'s weights**")

    method_rows = []
    for pi, name in enumerate(names):
        row = {"Alternative": name,
               f"PSI rank ({stakeholder})": int(psi_ranks_custom[pi]),
               f"PSI score ({stakeholder})": round(float(psi_custom[pi]), 4)}
        for m in sel_mcdm_methods:
            row[METHOD_LABELS[m]] = int(ranks_custom[m][pi])
        method_rows.append(row)

    st.dataframe(pd.DataFrame(method_rows),
                 width="stretch", hide_index=True)

    # ── Weight comparison chart ───────────────────────────────────────────────
    st.divider()
    st.markdown("**Category weight comparison — GPM vs stakeholder**")

    apply_mpl_style()
    x_w = np.arange(n_cats)
    w_bar = 0.35
    fig, ax = plt.subplots(figsize=(max(5, n_cats*1.2), 3.0))
    rcw_vals = [round(float(final_w[ci])*100, 1) for ci in range(n_cats)]
    sh_vals  = [custom_weights[c] for c in l3_cats]
    ax.bar(x_w - w_bar/2, rcw_vals, width=w_bar,
           color="#185FA5", label="GPM (original)", edgecolor="white")
    ax.bar(x_w + w_bar/2, sh_vals,  width=w_bar,
           color="#EA580C", label="Stakeholder",    edgecolor="white")
    for xi, (rv, sv) in enumerate(zip(rcw_vals, sh_vals)):
        ax.text(xi - w_bar/2, rv + 0.5, f"{rv}%", ha="center", fontsize=8, color="#0D2B5E")
        ax.text(xi + w_bar/2, sv + 0.5, f"{sv}%", ha="center", fontsize=8, color="#0D2B5E")
    ax.set_xticks(x_w)
    ax.set_xticklabels(cat_labels, fontsize=9)
    ax.set_ylabel("Weight (%)", fontsize=10)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.12),
              ncol=2, fontsize=9, frameon=False)
    ax.tick_params(labelsize=9)
    plt.tight_layout()
    mpl_show(fig)

    # ── PSI score comparison chart ────────────────────────────────────────────
    st.markdown("**PSI score comparison — Original vs stakeholder**")

    apply_mpl_style()
    shorts = proc_short_labels(names)
    x_p = np.arange(n_proc)
    w_bar_p = 0.35
    fig, ax = plt.subplots(figsize=(max(5, n_proc*1.2), 3.0))
    base_vals = [round(float(base_psi[pi]), 4) for pi in range(n_proc)]
    cust_vals  = [round(float(psi_custom[pi]), 4) for pi in range(n_proc)]
    ax.bar(x_p - w_bar_p/2, base_vals, width=w_bar_p,
           color="#185FA5", label="Original PSI (GPM)", edgecolor="white")
    ax.bar(x_p + w_bar_p/2, cust_vals, width=w_bar_p,
           color="#EA580C", label="Stakeholder PSI",    edgecolor="white")
    ax.set_xticks(x_p)
    ax.set_xticklabels(shorts, fontsize=9)
    ax.set_ylabel("PSI score", fontsize=10)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.12),
              ncol=2, fontsize=9, frameon=False)
    ax.tick_params(labelsize=9)
    plt.tight_layout()
    mpl_show(fig)

    # Values in table
    psi_table_rows = []
    for pi, name in enumerate(names):
        psi_table_rows.append({
            "Alternative": name,
            "Original PSI (GPM)": round(float(base_psi[pi]), 4),
            "Stakeholder PSI": round(float(psi_custom[pi]), 4),
            "Δ PSI": round(float(psi_custom[pi]) - float(base_psi[pi]), 4),
        })
    st.dataframe(pd.DataFrame(psi_table_rows), width="stretch", hide_index=True)



def auxiliary_intro():
    st.header("Step 15 - Analytics (optional)")

    choice = st.radio(
        "Select tool",
        [
            "None - skip",
            "1. Contribution analysis",
            "2. Leave-one-out: categories",
            "3. Leave-one-out: indicators",
            "4. Stakeholder preference simulation",
        ],
        index=0, key="auxiliary_radio",
        help=FIELD_HELP["analytics_tool"],
    )

    if choice.startswith("1."):
        analytics_combined_contribution()
    elif choice.startswith("2."):
        analytics_leave_one_out()
    elif choice.startswith("3."):
        analytics_indicator_loo()
    elif choice.startswith("4."):
        analytics_stakeholder_preference()

    st.divider()
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        if st.button("<- Back to verification"):
            st.session_state.step = 14
            st.rerun()
    with c2:
        if st.button("<- Back to results"):
            st.session_state.step = 13
            st.rerun()
    with c3:
        if st.button("Decision support ->", type="primary"):
            st.session_state.step = 16
            st.rerun()
    with c4:
        _reset_with_confirmation("step14")



def step15():
    st.header("Step 16 - Decision support")

    method_ranks = st.session_state.get("last_method_ranks")
    if not method_ranks:
        st.warning("Complete Step 13 first to generate rankings and decision support.")
        st.divider()
        c1, c2 = st.columns(2)
        with c1:
            if st.button("<- Back to results", key="ds_back_results_empty"):
                st.session_state.step = 13
                st.rerun()
        with c2:
            _reset_with_confirmation("ds_empty")
        return

    names = st.session_state.proc_names
    methods = list(st.session_state.sel_mcdm_methods) or list(method_ranks.keys())
    winner_info = _resolve_overall_winner(names, method_ranks, methods)

    summary, strengths, weaknesses, profile = _build_decision_support_tables(winner_info)

    st.subheader("Overall recommendation")
    st.dataframe(pd.DataFrame(summary).astype({"Value": str}), width="stretch", hide_index=True)

    st.subheader("Strengths — why the winner wins")
    if strengths:
        st.dataframe(pd.DataFrame(strengths), width="stretch", hide_index=True)
    else:
        st.info(
            "No clear strength signals yet. Run Step 14 verification, select multiple "
            "MCDM methods in Step 12, or review category-combination sensitivity in Step 13."
        )

    st.subheader("Weaknesses — where the winner fails")
    if weaknesses:
        st.dataframe(pd.DataFrame(weaknesses), width="stretch", hide_index=True)
    else:
        st.info(
            "No material weaknesses detected. This may indicate a robust winner — "
            "confirm with Step 14 verification before finalising your recommendation."
        )

    st.subheader("Category score profile")
    st.dataframe(pd.DataFrame(profile), width="stretch", hide_index=True)

    st.divider()
    st.subheader("Full assessment report")
    st.caption(
        "Download a single Excel workbook with data from all workflow steps "
        "(inputs, processing, results, verification, analytics, and decision support)."
    )
    _render_excel_download_button(key_suffix="step15")

    st.divider()
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        if st.button("<- Back to results", key="ds_back_results"):
            st.session_state.step = 13
            st.rerun()
    with c2:
        if st.button("<- Back to verification", key="ds_back_verification"):
            st.session_state.step = 14
            st.rerun()
    with c3:
        if st.button("<- Back to analytics", key="ds_back_analytics"):
            st.session_state.step = 15
            st.rerun()
    with c4:
        _reset_with_confirmation("ds_reset")


STEPS = {
    -2: method_descriptions_page,
    -1: how_to_use_page,
    0: landing_page, 1: step1, 2: step2, 3: step3, 4: step4, 5: step5,
    6: step_dqa,
    # A Data quality step was inserted as Step 6, so the functions below are
    # shown one step later than their names (step6 is Step 7, and so on).
    7: step6, 8: step7, 9: step8, 10: step9, 11: step10, 12: step11, 13: step12,
    14: validation_intro, 15: auxiliary_intro, 16: step15,
}

STEPS[st.session_state.step]()
