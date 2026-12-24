"""Theme palettes and theme-aware CSS helpers for the CyberGuard ML SOC dashboard."""

import streamlit as st

THEMES = {
    "Dark": {
        "name": "Dark",
        "bg": "#0B111A",
        "surface": "#131C2B",
        "surface_alt": "#182336",
        "border": "#26354D",
        "text": "#F1F5F9",
        "text_muted": "#94A3B8",
        "accent": "#38BDF8",
        "accent_soft": "#12324A",
        "normal": "#4ADE80",
        "normal_soft": "#143326",
        "warning": "#FBBF24",
        "warning_soft": "#3B2A12",
        "danger": "#F87171",
        "danger_soft": "#3B181E",
        "bar_muted": "#475569",
        "grid": "rgba(148, 163, 184, 0.16)",
        "plotly_template": "plotly_dark",
    },
    "Light": {
        "name": "Light",
        "bg": "#F4F6F9",
        "surface": "#FFFFFF",
        "surface_alt": "#E8EEF5",
        "border": "#CBD5E1",
        "text": "#0F172A",
        "text_muted": "#475569",
        "accent": "#0369A1",
        "accent_soft": "#E0F2FE",
        "normal": "#166534",
        "normal_soft": "#DCFCE7",
        "warning": "#92400E",
        "warning_soft": "#FEF3C7",
        "danger": "#991B1B",
        "danger_soft": "#FEE2E2",
        "bar_muted": "#94A3B8",
        "grid": "rgba(15, 23, 42, 0.10)",
        "plotly_template": "plotly_white",
    },
}


def get_active_palette(theme_mode: str) -> dict[str, str]:
    """Return the color palette dict for 'Dark' or 'Light' mode."""
    return THEMES["Light"] if theme_mode == "Light" else THEMES["Dark"]


def inject_theme_css(p: dict[str, str]) -> None:
    """Inject theme-aware CSS for cards, panels, typography, tables, and Streamlit widgets."""
    st.markdown(
        f"""
        <style>
        :root, .stApp {{
            --background-color: {p['bg']};
            --secondary-background-color: {p['surface']};
            --text-color: {p['text']};
            --primary-color: {p['accent']};
            --gdg-bg-cell: {p['surface']};
            --gdg-bg-cell-medium: {p['surface_alt']};
            --gdg-bg-header: {p['surface_alt']};
            --gdg-bg-header-has-focus: {p['surface_alt']};
            --gdg-bg-header-hovered: {p['border']};
            --gdg-text-dark: {p['text']};
            --gdg-text-medium: {p['text_muted']};
            --gdg-text-header: {p['text']};
            --gdg-border-color: {p['border']};
        }}
        .stApp {{
            background-color: {p['bg']} !important;
            color: {p['text']} !important;
        }}
        [data-testid="stHeader"] {{
            background-color: {p['bg']} !important;
            border-bottom: 1px solid {p['border']};
        }}
        [data-testid="stSidebar"] {{
            background-color: {p['surface']} !important;
            border-right: 1px solid {p['border']};
        }}
        .block-container {{
            padding-top: 4.1rem !important;
            padding-bottom: 2.5rem;
            max-width: 1380px;
        }}
        h1, h2, h3, h4, p, span, li, div {{
            color: {p['text']};
        }}
        [data-testid="stWidgetLabel"] label,
        [data-testid="stWidgetLabel"] p,
        [data-testid="stCaptionContainer"] p {{
            color: {p['text_muted']} !important;
            font-weight: 500;
        }}
        /* Input, DateInput, Selectbox & Multiselect controls */
        [data-testid="stSelectbox"] [data-baseweb="select"] > div,
        [data-testid="stSelectbox"] [data-baseweb="select"] > div > div,
        [data-testid="stMultiSelect"] [data-baseweb="select"] > div,
        [data-testid="stMultiSelect"] [data-baseweb="select"] > div > div,
        [data-testid="stDateInput"] [data-baseweb="input"],
        [data-testid="stDateInput"] [data-baseweb="input"] > div,
        [data-testid="stDateInput"] [data-baseweb="base-input"] {{
            background-color: {p['surface']} !important;
            border-color: {p['border']} !important;
            color: {p['text']} !important;
        }}
        [data-testid="stSelectbox"] [data-baseweb="select"] *,
        [data-testid="stMultiSelect"] [data-baseweb="select"] input,
        [data-testid="stDateInput"] input,
        [data-testid="stDateInput"] [data-baseweb="input"] * {{
            color: {p['text']} !important;
            -webkit-text-fill-color: {p['text']} !important;
        }}
        [data-baseweb="select"] svg,
        [data-testid="stDateInput"] svg {{
            fill: {p['text_muted']} !important;
            color: {p['text_muted']} !important;
        }}
        [data-baseweb="popover"],
        [data-baseweb="menu"],
        ul[role="listbox"] {{
            background-color: {p['surface']} !important;
            color: {p['text']} !important;
            border: 1px solid {p['border']} !important;
        }}
        ul[role="listbox"] li,
        ul[role="listbox"] li span {{
            color: {p['text']} !important;
        }}
        ul[role="listbox"] li:hover {{
            background-color: {p['surface_alt']} !important;
        }}
        [data-testid="stMultiSelect"] span[data-baseweb="tag"] {{
            background-color: {p['accent_soft']} !important;
            border: 1px solid {p['accent']} !important;
            color: {p['text']} !important;
        }}
        [data-testid="stMultiSelect"] span[data-baseweb="tag"] * {{
            color: {p['text']} !important;
            fill: {p['text']} !important;
        }}
        /* Radio theme switch pill */
        [data-testid="stRadio"] div[role="radiogroup"] {{
            background-color: {p['surface']};
            border: 1px solid {p['border']};
            border-radius: 8px;
            padding: 0.25rem 0.6rem;
        }}
        [data-testid="stRadio"] label p {{
            color: {p['text']} !important;
            font-weight: 600;
        }}
        /* Tabs, Expanders, DataFrames */
        [data-testid="stTabs"] button[role="tab"] {{
            color: {p['text_muted']} !important;
            font-weight: 600;
        }}
        [data-testid="stTabs"] button[role="tab"][aria-selected="true"] {{
            color: {p['accent']} !important;
            border-bottom-color: {p['accent']} !important;
        }}
        [data-testid="stExpander"] {{
            background-color: {p['surface']} !important;
            border: 1px solid {p['border']} !important;
            border-radius: 10px;
        }}
        [data-testid="stDataFrame"] {{
            border: 1px solid {p['border']};
            border-radius: 8px;
            overflow: hidden;
        }}
        /* SOC Header & Cards */
        .cg-header {{
            background-color: {p['surface']};
            border: 1px solid {p['border']};
            border-left: 4px solid {p['accent']};
            border-radius: 10px;
            padding: 1.05rem 1.35rem;
            margin-bottom: 1rem;
            display: flex;
            justify-content: space-between;
            align-items: center;
            flex-wrap: wrap;
            gap: 0.75rem;
        }}
        .cg-title {{
            font-size: 1.55rem;
            font-weight: 700;
            color: {p['text']};
            margin: 0;
            letter-spacing: -0.01em;
        }}
        .cg-subtitle {{
            font-size: 0.92rem;
            color: {p['text_muted']};
            margin-top: 0.2rem;
        }}
        .cg-badges {{
            display: flex;
            gap: 0.5rem;
            flex-wrap: wrap;
            align-items: center;
        }}
        .cg-badge {{
            background-color: {p['accent_soft']};
            color: {p['accent']};
            border: 1px solid {p['accent']};
            padding: 0.28rem 0.7rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
        }}
        .cg-badge-neutral {{
            background-color: {p['surface_alt']};
            color: {p['text_muted']};
            border: 1px solid {p['border']};
            padding: 0.28rem 0.7rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
        }}
        .cg-kpi-card {{
            background-color: {p['surface']};
            border: 1px solid {p['border']};
            border-top: 3px solid {p['accent']};
            border-radius: 10px;
            padding: 0.9rem 1.05rem;
            min-height: 118px;
            display: flex;
            flex-direction: column;
            justify-content: space-between;
        }}
        .cg-kpi-label {{
            font-size: 0.76rem;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: {p['text_muted']};
            font-weight: 600;
            margin-bottom: 0.35rem;
        }}
        .cg-kpi-value {{
            font-size: 1.55rem;
            font-weight: 700;
            color: {p['text']};
            line-height: 1.2;
        }}
        .cg-kpi-sub {{
            font-size: 0.78rem;
            color: {p['text_muted']};
            margin-top: 0.3rem;
        }}
        .cg-section-title {{
            font-size: 1.15rem;
            font-weight: 700;
            color: {p['text']};
            margin: 1.25rem 0 0.55rem 0;
            padding-bottom: 0.35rem;
            border-bottom: 1px solid {p['border']};
        }}
        .cg-panel {{
            background-color: {p['surface_alt']};
            border: 1px solid {p['border']};
            border-radius: 10px;
            padding: 0.85rem 1rem 0.35rem 1rem;
            margin-bottom: 0.85rem;
        }}
        .cg-best-banner {{
            background-color: {p['normal_soft']};
            border: 1px solid {p['normal']};
            border-radius: 8px;
            padding: 0.65rem 1rem;
            margin: 0.5rem 0 0.85rem 0;
            font-size: 0.9rem;
            color: {p['text']};
        }}
        .cg-best-banner strong {{
            color: {p['normal']};
        }}
        [data-testid="stVerticalBlockBorderWrapper"] {{
            background-color: {p['surface_alt']} !important;
            border-color: {p['border']} !important;
            border-radius: 10px;
        }}
        hr {{
            border-color: {p['border']};
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )
