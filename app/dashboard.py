"""Streamlit dashboard for exploring CyberGuard ML results (reads processed/ & outputs/ only)."""

from pathlib import Path
import sys
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

# Ensure project root is importable when running `streamlit run app/dashboard.py`
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import config

st.set_page_config(page_title="CyberGuard ML Dashboard", layout="wide")


@st.cache_data
def load_dashboard_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load precomputed user-day features, flagged predictions, and metrics."""
    user_day = pd.read_csv(config.USER_DAY_PATH, parse_dates=["date"])
    flagged_path = config.OUTPUTS_DIR / "flagged_user_days.csv"
    flagged = pd.read_csv(flagged_path) if flagged_path.exists() else pd.DataFrame()
    if not flagged.empty and "date" in flagged.columns:
        flagged["date"] = pd.to_datetime(flagged["date"])
    metrics_path = config.OUTPUTS_DIR / "metrics.csv"
    metrics = pd.read_csv(metrics_path) if metrics_path.exists() else pd.DataFrame()
    return user_day, flagged, metrics


def render_overview(user_day: pd.DataFrame, flagged: pd.DataFrame) -> None:
    """Render top-level KPI metrics."""
    n_users = int(user_day["user"].nunique())
    n_days = int(user_day["date"].nunique())
    n_flagged = len(flagged)
    pos_rate = float(user_day["label"].mean() * 100.0) if len(user_day) else 0.0

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Users", f"{n_users:,}")
    c2.metric("Days Covered", f"{n_days:,}")
    c3.metric("Flagged User-Days (Test)", f"{n_flagged:,}")
    c4.metric("Ground-Truth Positive Rate", f"{pos_rate:.4f}%")


def render_flagged_table(flagged: pd.DataFrame) -> None:
    """Render filterable table of flagged user-days."""
    st.subheader("Flagged User-Days")
    if flagged.empty:
        st.info("No flagged user-days found in outputs/flagged_user_days.csv.")
        return

    col1, col2, col3 = st.columns(3)
    min_d, max_d = flagged["date"].min().date(), flagged["date"].max().date()
    date_range = col1.date_input("Date range", value=(min_d, max_d), min_value=min_d, max_value=max_d)
    roles = ["All"] + sorted(flagged["role"].dropna().astype(str).unique().tolist())
    sel_role = col2.selectbox("Role", roles)
    depts = ["All"] + sorted(flagged["department"].dropna().astype(str).unique().tolist())
    sel_dept = col3.selectbox("Department", depts)

    filtered = flagged.copy()
    if isinstance(date_range, tuple) and len(date_range) == 2:
        start_d, end_d = pd.Timestamp(date_range[0]), pd.Timestamp(date_range[1])
        filtered = filtered[(filtered["date"] >= start_d) & (filtered["date"] <= end_d)]
    if sel_role != "All":
        filtered = filtered[filtered["role"].astype(str) == sel_role]
    if sel_dept != "All":
        filtered = filtered[filtered["department"].astype(str) == sel_dept]

    st.caption(f"Showing {len(filtered):,} of {len(flagged):,} flagged user-days")
    display_df = filtered.copy()
    display_df["date"] = display_df["date"].dt.strftime("%Y-%m-%d")
    st.dataframe(display_df, use_container_width=True, hide_index=True)


def render_user_timeline(user_day: pd.DataFrame, flagged: pd.DataFrame) -> None:
    """Render daily activity line chart for a selected user with flagged days highlighted."""
    st.subheader("User Daily Activity Timeline")
    flagged_users = sorted(flagged["user"].unique().tolist()) if not flagged.empty else []
    all_users = sorted(user_day["user"].unique().tolist())
    ordered_users = flagged_users + [u for u in all_users if u not in set(flagged_users)]

    selected_user = st.selectbox("Select User (flagged users listed first)", ordered_users)
    u_df = user_day[user_day["user"] == selected_user].sort_values("date").copy()
    u_flagged = flagged[flagged["user"] == selected_user] if not flagged.empty else pd.DataFrame()
    flagged_dates = set(u_flagged["date"]) if not u_flagged.empty else set()
    flagged_pts = u_df[u_df["date"].isin(flagged_dates)]

    fig, ax = plt.subplots(figsize=(11, 3.8))
    ax.plot(u_df["date"], u_df["total_activity"], color="#2b6cb0", linewidth=1.2, label="Total Activity")
    if not flagged_pts.empty:
        ax.scatter(
            flagged_pts["date"],
            flagged_pts["total_activity"],
            color="#e53e3e",
            s=65,
            zorder=5,
            label="Flagged Day",
        )
    ax.set_title(f"Daily Activity for {selected_user}")
    ax.set_xlabel("Date")
    ax.set_ylabel("Total Activity")
    ax.grid(alpha=0.25)
    ax.legend(loc="upper left")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
    if not u_flagged.empty:
        st.caption(f"Red markers highlight {len(u_flagged)} flagged day(s) for {selected_user}.")


def render_model_comparison(metrics: pd.DataFrame) -> None:
    """Render model comparison metrics table and saved evaluation plots."""
    st.subheader("Model Comparison")
    if metrics.empty:
        st.info("No metrics found in outputs/metrics.csv.")
    else:
        st.dataframe(metrics, use_container_width=True, hide_index=True)

    plot_specs = [
        ("Precision-Recall Curves", config.OUTPUTS_DIR / "pr_curves.png"),
        ("Confusion Matrices", config.OUTPUTS_DIR / "confusion_matrices.png"),
        ("LightGBM Feature Importance", config.OUTPUTS_DIR / "lgbm_feature_importance.png"),
    ]
    cols = st.columns(2)
    for idx, (title, img_path) in enumerate(plot_specs):
        if img_path.exists():
            with cols[idx % 2]:
                st.markdown(f"**{title}**")
                st.image(str(img_path), use_container_width=True)


def main() -> None:
    """Run the CyberGuard ML Streamlit dashboard."""
    st.title("CyberGuard ML — Insider Threat Detection (CERT r4.2)")
    if not config.USER_DAY_PATH.exists():
        st.error(f"Processed dataset not found at {config.USER_DAY_PATH}. Run `python run_all.py` first.")
        return

    user_day, flagged, metrics = load_dashboard_data()
    render_overview(user_day, flagged)
    st.divider()
    render_flagged_table(flagged)
    st.divider()
    render_user_timeline(user_day, flagged)
    st.divider()
    render_model_comparison(metrics)


if __name__ == "__main__":
    main()
