"""Reusable SOC header, KPI cards, flagged table, and user timeline components."""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st


def render_header(palette: dict[str, str], date_span: str) -> None:
    """Render the CyberGuard ML SOC header with dataset indicator."""
    st.markdown(
        f"""
        <div class="cg-header">
            <div>
                <div class="cg-title">CyberGuard ML</div>
                <div class="cg-subtitle">Intelligent Insider Threat Detection</div>
            </div>
            <div class="cg-badges">
                <span class="cg-badge">Dataset: CERT r4.2</span>
                <span class="cg-badge-neutral">{date_span}</span>
                <span class="cg-badge-neutral">Theme: {palette['name']}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_cards(user_day: pd.DataFrame, flagged: pd.DataFrame) -> None:
    """Render four balanced KPI cards for overview telemetry."""
    n_users = int(user_day["user"].nunique())
    n_days = int(user_day["date"].nunique())
    n_flagged = len(flagged)
    pos_count = int(user_day["label"].sum()) if "label" in user_day.columns else 0
    pos_rate = float(user_day["label"].mean() * 100.0) if len(user_day) else 0.0
    tp_flagged = int((flagged["label"] == 1).sum()) if not flagged.empty and "label" in flagged.columns else 0

    cards = [
        ("Total Users", f"{n_users:,}", "Monitored employees (insiders retained)"),
        ("Days Covered", f"{n_days:,}", f"{len(user_day):,} total user-day records"),
        ("Flagged User-Days", f"{n_flagged:,}", f"{tp_flagged:,} confirmed insider days in test alerts"),
        ("Ground-Truth Positive Rate", f"{pos_rate:.4f}%", f"{pos_count:,} labeled suspicious user-days"),
    ]
    cols = st.columns(4)
    for col, (label, value, sub) in zip(cols, cards):
        with col:
            st.markdown(
                f"""
                <div class="cg-kpi-card">
                    <div class="cg-kpi-label">{label}</div>
                    <div class="cg-kpi-value">{value}</div>
                    <div class="cg-kpi-sub">{sub}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def _style_flagged_table(df: pd.DataFrame, p: dict[str, str]):
    """Apply theme-aware status & risk score colors to the flagged table."""

    def _score_style(val: float) -> str:
        if pd.isna(val):
            return f"background-color: {p['surface']}; color: {p['text']};"
        if val >= 0.85:
            return f"background-color: {p['danger_soft']}; color: {p['danger']}; font-weight: 700;"
        if val >= 0.65:
            return f"background-color: {p['warning_soft']}; color: {p['warning']}; font-weight: 600;"
        return f"background-color: {p['accent_soft']}; color: {p['accent']}; font-weight: 600;"

    def _status_style(val: str) -> str:
        if val == "Confirmed Insider":
            return f"background-color: {p['danger_soft']}; color: {p['danger']}; font-weight: 700;"
        return f"background-color: {p['warning_soft']}; color: {p['warning']}; font-weight: 600;"

    styler = (
        df.style.set_properties(**{"background-color": p["surface"], "color": p["text"]})
        .format({"Risk Score": "{:.4f}"})
        .map(_score_style, subset=["Risk Score"])
        .map(_status_style, subset=["Status"])
    )
    return styler


def render_flagged_table(flagged: pd.DataFrame, palette: dict[str, str]) -> None:
    """Render bordered filter controls and styled flagged user-days table."""
    st.markdown('<div class="cg-section-title">Flagged User-Days Triage</div>', unsafe_allow_html=True)
    if flagged.empty:
        st.info("No flagged user-days found in outputs/flagged_user_days.csv.")
        return

    with st.container(border=True):
        c1, c2, c3, c4 = st.columns([1.4, 1.1, 1.1, 1.0])
        min_d, max_d = flagged["date"].min().date(), flagged["date"].max().date()
        date_range = c1.date_input(
            "Date range",
            value=(min_d, max_d),
            min_value=min_d,
            max_value=max_d,
            key="flagged_date_range",
        )
        roles = ["All"] + sorted(flagged["role"].dropna().astype(str).unique().tolist())
        sel_role = c2.selectbox("Role", roles, key="flagged_role_filter")
        depts = ["All"] + sorted(flagged["department"].dropna().astype(str).unique().tolist())
        sel_dept = c3.selectbox("Department", depts, key="flagged_dept_filter")
        sort_choice = c4.selectbox(
            "Sort by",
            ["Risk Score (High -> Low)", "Risk Score (Low -> High)", "Date (Newest)", "Date (Oldest)", "User (A -> Z)"],
            key="flagged_sort_by",
        )

    filtered = flagged.copy()
    if isinstance(date_range, tuple) and len(date_range) == 2:
        start_d, end_d = pd.Timestamp(date_range[0]), pd.Timestamp(date_range[1])
        filtered = filtered[(filtered["date"] >= start_d) & (filtered["date"] <= end_d)]
    if sel_role != "All":
        filtered = filtered[filtered["role"].astype(str) == sel_role]
    if sel_dept != "All":
        filtered = filtered[filtered["department"].astype(str) == sel_dept]

    sort_map = {
        "Risk Score (High -> Low)": ("score", False),
        "Risk Score (Low -> High)": ("score", True),
        "Date (Newest)": ("date", False),
        "Date (Oldest)": ("date", True),
        "User (A -> Z)": ("user", True),
    }
    sort_col, ascending = sort_map[sort_choice]
    filtered = filtered.sort_values(sort_col, ascending=ascending).reset_index(drop=True)

    confirmed = int((filtered["label"] == 1).sum()) if "label" in filtered.columns else 0
    st.caption(
        f"Showing {len(filtered):,} of {len(flagged):,} flagged user-days "
        f"| Confirmed Insider Alerts: {confirmed:,} | Unconfirmed / Review: {len(filtered) - confirmed:,}"
    )

    if filtered.empty:
        st.warning("No flagged user-days match the selected filters.")
        return

    display_df = pd.DataFrame({
        "User": filtered["user"],
        "Date": filtered["date"].dt.strftime("%Y-%m-%d"),
        "Role": filtered["role"],
        "Department": filtered["department"],
        "Risk Score": filtered["score"].astype(float),
        "Status": filtered["label"].map({1: "Confirmed Insider", 0: "Suspicious Alert"}).fillna("Suspicious Alert"),
        "Scenario": filtered["scenario"].apply(lambda s: f"Scenario {int(s)}" if pd.notna(s) and int(s) > 0 else "None"),
        "Detector": filtered["model"] if "model" in filtered.columns else "Model",
    })

    st.dataframe(_style_flagged_table(display_df, palette), use_container_width=True, hide_index=True, height=340)


def render_user_timeline(user_day: pd.DataFrame, flagged: pd.DataFrame, palette: dict[str, str]) -> None:
    """Render an interactive Plotly daily activity chart for a selected user."""
    st.markdown('<div class="cg-section-title">User Daily Activity Timeline</div>', unsafe_allow_html=True)

    flagged_users = sorted(flagged["user"].unique().tolist()) if not flagged.empty else []
    all_users = sorted(user_day["user"].unique().tolist())
    ordered_users = flagged_users + [u for u in all_users if u not in set(flagged_users)]

    c_sel, c_meta = st.columns([1.4, 2.6])
    with c_sel:
        selected_user = st.selectbox(
            "Select User (flagged users listed first)",
            ordered_users,
            key="timeline_selected_user",
        )

    u_df = user_day[user_day["user"] == selected_user].sort_values("date").copy()
    u_flagged = flagged[flagged["user"] == selected_user].copy() if not flagged.empty else pd.DataFrame()
    role_val = str(u_df["role"].iloc[-1]) if "role" in u_df.columns and not u_df.empty else "Unknown"
    dept_val = str(u_df["department"].iloc[-1]) if "department" in u_df.columns and not u_df.empty else "Unknown"

    with c_meta:
        st.markdown(
            f"""
            <div class="cg-panel" style="margin-top:0.2rem; padding:0.7rem 1rem;">
                <strong>{selected_user}</strong> &nbsp;|&nbsp; Role: <strong>{role_val}</strong> &nbsp;|&nbsp;
                Dept: <strong>{dept_val}</strong> &nbsp;|&nbsp;
                Flagged Days: <strong style="color:{palette['danger']}">{len(u_flagged)}</strong>
            </div>
            """,
            unsafe_allow_html=True,
        )

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=u_df["date"],
            y=u_df["total_activity"],
            mode="lines",
            name="Normal Daily Activity",
            line={"color": palette["accent"], "width": 2},
            fill="tozeroy",
            fillcolor=palette["accent_soft"],
            hovertemplate="<b>%{x|%Y-%m-%d}</b><br>Total Activity: %{y:,.0f}<extra></extra>",
        )
    )

    if not u_flagged.empty:
        merged_pts = u_df[["date", "total_activity"]].merge(
            u_flagged[["date", "score", "scenario"]], on="date", how="inner"
        )
        if not merged_pts.empty:
            fig.add_trace(
                go.Scatter(
                    x=merged_pts["date"],
                    y=merged_pts["total_activity"],
                    mode="markers",
                    name="Flagged Day",
                    marker={
                        "color": palette["danger"],
                        "size": 10,
                        "symbol": "diamond",
                        "line": {"color": palette["surface"], "width": 1.5},
                    },
                    customdata=merged_pts[["score", "scenario"]].to_numpy(),
                    hovertemplate=(
                        "<b>Flagged: %{x|%Y-%m-%d}</b><br>"
                        "Total Activity: %{y:,.0f}<br>"
                        "Risk Score: %{customdata[0]:.4f}<br>"
                        "Scenario: %{customdata[1]}<extra></extra>"
                    ),
                )
            )

    fig.update_layout(
        template=palette["plotly_template"],
        paper_bgcolor=palette["surface"],
        plot_bgcolor=palette["surface"],
        font={"color": palette["text"], "size": 12},
        height=370,
        margin={"l": 48, "r": 24, "t": 44, "b": 40},
        title={"text": f"Daily Activity Profile — {selected_user}", "x": 0.01, "font": {"size": 15, "color": palette["text"]}},
        xaxis={"title": "Date", "gridcolor": palette["grid"], "zeroline": False, "color": palette["text"], "tickfont": {"color": palette["text_muted"]}},
        yaxis={"title": "Total Activity Events", "gridcolor": palette["grid"], "zeroline": False, "color": palette["text"], "tickfont": {"color": palette["text_muted"]}},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1, "font": {"color": palette["text"]}},
        hoverlabel={"bgcolor": palette["surface"], "font": {"color": palette["text"]}, "bordercolor": palette["border"]},
        hovermode="x unified",
    )
    st.plotly_chart(fig, use_container_width=True, theme=None)

    if not u_flagged.empty:
        st.caption(f"Red diamond markers highlight {len(u_flagged)} flagged day(s) for {selected_user}.")
    else:
        st.caption(f"No test-period days were flagged for {selected_user}.")
