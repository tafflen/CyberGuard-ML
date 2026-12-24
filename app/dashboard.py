"""CyberGuard ML — Interactive SOC Dashboard (reads processed/ and outputs/ only)."""

from pathlib import Path
import sys
import pandas as pd
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import config
from app.model_comparison import render_model_comparison_section
from app.theme import get_active_palette, inject_theme_css
from app.ui_components import (
    render_flagged_table,
    render_header,
    render_kpi_cards,
    render_user_timeline,
)

st.set_page_config(
    page_title="CyberGuard ML — SOC Dashboard",
    page_icon="🛡️",
    layout="wide",
)


@st.cache_data
def load_dashboard_data() -> dict[str, pd.DataFrame]:
    """Load precomputed user-day data, flagged predictions, and evaluation CSVs."""
    needed_cols = {"user", "date", "role", "department", "total_activity", "label", "scenario"}
    user_day = (
        pd.read_csv(
            config.USER_DAY_PATH,
            usecols=lambda c: c in needed_cols,
            parse_dates=["date"],
        )
        if config.USER_DAY_PATH.exists()
        else pd.DataFrame()
    )
    flagged_path = config.OUTPUTS_DIR / "flagged_user_days.csv"
    flagged = pd.read_csv(flagged_path) if flagged_path.exists() else pd.DataFrame()
    if not flagged.empty and "date" in flagged.columns:
        flagged["date"] = pd.to_datetime(flagged["date"])

    metrics_path = config.OUTPUTS_DIR / "metrics.csv"
    metrics = pd.read_csv(metrics_path) if metrics_path.exists() else pd.DataFrame()

    scenario_path = config.OUTPUTS_DIR / "scenario_recall.csv"
    scenario = pd.read_csv(scenario_path) if scenario_path.exists() else pd.DataFrame()

    user_split_path = config.OUTPUTS_DIR / "user_split_metrics.csv"
    user_split = pd.read_csv(user_split_path) if user_split_path.exists() else pd.DataFrame()

    return {
        "user_day": user_day,
        "flagged": flagged,
        "metrics": metrics,
        "scenario": scenario,
        "user_split": user_split,
    }


def _init_theme_mode() -> str:
    """Initialize theme from Streamlit config without resetting other widget state."""
    if "theme_mode" not in st.session_state:
        base = str(st.get_option("theme.base") or "dark").lower()
        st.session_state["theme_mode"] = "Light" if base == "light" else "Dark"

    _, right_col = st.columns([4.5, 1.3])
    with right_col:
        st.radio(
            "Interface Theme",
            options=["Dark", "Light"],
            horizontal=True,
            key="theme_mode",
            label_visibility="collapsed",
        )
    return st.session_state["theme_mode"]


def main() -> None:
    """Run the CyberGuard ML Streamlit dashboard."""
    theme_mode = _init_theme_mode()
    palette = get_active_palette(theme_mode)
    inject_theme_css(palette)

    data = load_dashboard_data()
    user_day = data["user_day"]

    if user_day.empty:
        render_header(palette, "No processed data")
        st.error(f"Processed dataset not found at {config.USER_DAY_PATH}. Run `python run_all.py` first.")
        return

    min_date = user_day["date"].min().strftime("%Y-%m-%d")
    max_date = user_day["date"].max().strftime("%Y-%m-%d")
    render_header(palette, f"Window: {min_date} to {max_date}")

    render_kpi_cards(user_day, data["flagged"])
    render_flagged_table(data["flagged"], palette)
    render_user_timeline(user_day, data["flagged"], palette)
    render_model_comparison_section(data["metrics"], data["user_split"], data["scenario"], palette)


if __name__ == "__main__":
    main()
