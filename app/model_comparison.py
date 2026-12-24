"""Interactive model comparison charts, styled table, and model analysis tabs."""

import re
import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import config

METRIC_OPTIONS = {
    "PR-AUC": ("pr_auc", True),
    "F1-score": ("f1", True),
    "ROC-AUC": ("roc_auc", True),
    "Precision": ("precision", True),
    "Recall": ("recall", True),
    "False Positives per User-Day": ("fp_per_user_day", False),
}


def _slugify(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


@st.cache_data
def load_model_feature_importance(model_name: str) -> pd.DataFrame:
    """Read feature importances or absolute coefficients from a saved .joblib model."""
    path = config.MODELS_DIR / f"{_slugify(model_name)}.joblib"
    if not path.exists():
        return pd.DataFrame()
    bundle = joblib.load(path)
    model = bundle.get("model")
    names = [n.replace("num__", "").replace("cat__", "") for n in bundle.get("feature_names", [])]
    if model is None or not names:
        return pd.DataFrame()

    if hasattr(model, "feature_importances_"):
        vals = np.asarray(model.feature_importances_, dtype=float)
    elif hasattr(model, "coef_"):
        vals = np.abs(np.asarray(model.coef_[0], dtype=float))
    else:
        return pd.DataFrame()

    return (
        pd.DataFrame({"feature": names, "importance": vals})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )


def _style_metrics_table(df: pd.DataFrame, p: dict[str, str]):
    """Format numeric columns and highlight the best value per metric column."""
    max_cols = ["Precision", "Recall", "F1-score", "PR-AUC", "ROC-AUC"]
    min_cols = ["False Positives / User-Day"]

    def _highlight_best(col: pd.Series, higher_is_better: bool) -> list[str]:
        if col.empty:
            return []
        target = col.max() if higher_is_better else col.min()
        best_css = f"background-color: {p['normal_soft']}; color: {p['normal']}; font-weight: 700;"
        base_css = f"background-color: {p['surface']}; color: {p['text']};"
        return [best_css if val == target else base_css for val in col]

    styler = df.style.set_properties(**{"background-color": p["surface"], "color": p["text"]})
    for col in max_cols:
        if col in df.columns:
            styler = styler.apply(_highlight_best, higher_is_better=True, subset=[col])
    for col in min_cols:
        if col in df.columns:
            styler = styler.apply(_highlight_best, higher_is_better=False, subset=[col])

    fmt = {
        "Precision": "{:.4f}",
        "Recall": "{:.4f}",
        "F1-score": "{:.4f}",
        "PR-AUC": "{:.4f}",
        "ROC-AUC": "{:.4f}",
        "False Positives / User-Day": "{:.4f}",
    }
    return styler.format({k: v for k, v in fmt.items() if k in df.columns})


def _render_comparison_chart(
    filtered: pd.DataFrame, metric_label: str, col_name: str, higher_better: bool, palette: dict[str, str]
) -> None:
    """Render ranked interactive Plotly bar chart for the selected models and metric."""
    ranked = filtered.sort_values(col_name, ascending=higher_better).reset_index(drop=True)
    best_val = ranked[col_name].max() if higher_better else ranked[col_name].min()
    best_model = ranked.loc[ranked[col_name] == best_val, "model"].iloc[0]

    colors = [palette["normal"] if m == best_model else palette["accent"] for m in ranked["model"]]
    fig = go.Figure(
        go.Bar(
            x=ranked[col_name],
            y=ranked["model"],
            orientation="h",
            marker={"color": colors, "line": {"color": palette["border"], "width": 1}},
            text=[f"{v:.4f}" for v in ranked[col_name]],
            textposition="outside",
            textfont={"color": palette["text"]},
            customdata=ranked[["precision", "recall", "f1", "pr_auc", "roc_auc", "fp_per_user_day"]].to_numpy(),
            hovertemplate=(
                "<b>%{y}</b><br>"
                f"{metric_label}: %{{x:.4f}}<br>"
                "Precision: %{customdata[0]:.4f} | Recall: %{customdata[1]:.4f}<br>"
                "F1-score: %{customdata[2]:.4f} | PR-AUC: %{customdata[3]:.4f}<br>"
                "ROC-AUC: %{customdata[4]:.4f} | FP/User-Day: %{customdata[5]:.4f}<extra></extra>"
            ),
        )
    )
    max_x = max(float(ranked[col_name].max()), 1e-4)
    fig.update_layout(
        template=palette["plotly_template"],
        paper_bgcolor=palette["surface"],
        plot_bgcolor=palette["surface"],
        font={"color": palette["text"], "size": 12},
        height=max(260, 54 * len(ranked) + 90),
        margin={"l": 20, "r": 55, "t": 44, "b": 40},
        title={"text": f"Model Comparison — {metric_label}", "x": 0.01, "font": {"size": 15, "color": palette["text"]}},
        xaxis={"title": metric_label, "range": [0, max_x * 1.18], "gridcolor": palette["grid"], "color": palette["text"], "tickfont": {"color": palette["text_muted"]}},
        yaxis={"title": "", "gridcolor": palette["grid"], "color": palette["text"], "tickfont": {"color": palette["text"]}},
        hoverlabel={"bgcolor": palette["surface"], "font": {"color": palette["text"]}, "bordercolor": palette["border"]},
    )
    st.plotly_chart(fig, use_container_width=True, theme=None)


def _render_analysis_tabs(
    filtered: pd.DataFrame, scenario_df: pd.DataFrame, palette: dict[str, str]
) -> None:
    """Render interactive confusion matrix, feature importance, scenario recall, and saved plots."""
    tab_cm, tab_fi, tab_pr, tab_sc = st.tabs([
        "Confusion Matrix Inspector",
        "Feature Importance",
        "Saved PR Curves & Plots",
        "Per-Scenario Recall",
    ])

    with tab_cm:
        cm_models = filtered["model"].tolist()
        sel_cm_model = st.selectbox("Select model for confusion matrix", cm_models, key="cm_model_select")
        row = filtered[filtered["model"] == sel_cm_model].iloc[0]
        if all(c in row.index for c in ("tn", "fp", "fn", "tp")):
            z = [[int(row["tn"]), int(row["fp"])], [int(row["fn"]), int(row["tp"])]]
            fig_cm = go.Figure(
                go.Heatmap(
                    z=z,
                    x=["Predicted Normal (0)", "Predicted Suspicious (1)"],
                    y=["Actual Normal (0)", "Actual Suspicious (1)"],
                    text=[[f"TN: {z[0][0]:,}", f"FP: {z[0][1]:,}"], [f"FN: {z[1][0]:,}", f"TP: {z[1][1]:,}"]],
                    texttemplate="%{text}",
                    colorscale=[[0.0, palette["surface_alt"]], [1.0, palette["accent"]]],
                    showscale=False,
                )
            )
            fig_cm.update_layout(
                template=palette["plotly_template"],
                paper_bgcolor=palette["surface"],
                plot_bgcolor=palette["surface"],
                font={"color": palette["text"], "size": 13},
                height=340,
                title={"text": f"Confusion Matrix — {sel_cm_model}", "x": 0.01, "font": {"color": palette["text"]}},
                xaxis={"color": palette["text"], "tickfont": {"color": palette["text"]}},
                yaxis={"color": palette["text"], "tickfont": {"color": palette["text"]}},
                hoverlabel={"bgcolor": palette["surface"], "font": {"color": palette["text"]}, "bordercolor": palette["border"]},
            )
            fig_cm.update_yaxes(autorange="reversed")
            st.plotly_chart(fig_cm, use_container_width=True, theme=None)
        cm_png = config.OUTPUTS_DIR / "confusion_matrices.png"
        if cm_png.exists():
            with st.expander("View saved all-models confusion matrix grid"):
                st.image(str(cm_png), use_container_width=True)

    with tab_fi:
        supported = [
            m for m in filtered["model"].tolist()
            if any(k in m for k in ("LightGBM", "Random Forest", "Logistic Regression"))
        ]
        if supported:
            c1, c2 = st.columns([2, 1])
            sel_fi = c1.selectbox("Select model for feature importance", supported, key="fi_model_select")
            top_n = c2.slider("Top features", min_value=5, max_value=25, value=15, key="fi_top_n")
            imp_df = load_model_feature_importance(sel_fi).head(top_n)
            if not imp_df.empty:
                imp_plot = imp_df.iloc[::-1]
                fig_fi = go.Figure(
                    go.Bar(
                        x=imp_plot["importance"],
                        y=imp_plot["feature"],
                        orientation="h",
                        marker={"color": palette["accent"]},
                        hovertemplate="<b>%{y}</b><br>Importance: %{x:.4f}<extra></extra>",
                    )
                )
                fig_fi.update_layout(
                    template=palette["plotly_template"],
                    paper_bgcolor=palette["surface"],
                    plot_bgcolor=palette["surface"],
                    font={"color": palette["text"], "size": 12},
                    height=max(320, 24 * len(imp_plot) + 80),
                    margin={"l": 20, "r": 25, "t": 44, "b": 40},
                    title={"text": f"Top {len(imp_plot)} Features — {sel_fi}", "x": 0.01, "font": {"color": palette["text"]}},
                    xaxis={"title": "Importance / |Coefficient|", "gridcolor": palette["grid"], "color": palette["text"], "tickfont": {"color": palette["text_muted"]}},
                    yaxis={"color": palette["text"], "tickfont": {"color": palette["text"]}},
                    hoverlabel={"bgcolor": palette["surface"], "font": {"color": palette["text"]}, "bordercolor": palette["border"]},
                )
                st.plotly_chart(fig_fi, use_container_width=True, theme=None)
            else:
                st.info("Feature importances unavailable for the selected saved model.")
        fi_png = config.OUTPUTS_DIR / "lgbm_feature_importance.png"
        if fi_png.exists():
            with st.expander("View saved LightGBM (Model B) feature importance plot"):
                st.image(str(fi_png), use_container_width=True)

    with tab_pr:
        pr_png = config.OUTPUTS_DIR / "pr_curves.png"
        if pr_png.exists():
            st.image(str(pr_png), caption="Precision-Recall Curves (Chronological Test Set)", use_container_width=True)
        else:
            st.info("outputs/pr_curves.png not found.")

    with tab_sc:
        if scenario_df.empty:
            st.info("outputs/scenario_recall.csv not found.")
        else:
            sc_filtered = scenario_df[scenario_df["model"].isin(filtered["model"])].copy()
            sc_styled = sc_filtered.style.set_properties(
                **{"background-color": palette["surface"], "color": palette["text"]}
            )
            st.dataframe(sc_styled, use_container_width=True, hide_index=True)


def render_model_comparison_section(
    metrics_df: pd.DataFrame,
    user_split_df: pd.DataFrame,
    scenario_df: pd.DataFrame,
    palette: dict[str, str],
) -> None:
    """Render dynamic model comparison controls, ranked chart, table, and analysis tabs."""
    st.markdown('<div class="cg-section-title">Interactive Model Comparison</div>', unsafe_allow_html=True)
    if metrics_df.empty:
        st.info("No evaluation metrics found in outputs/metrics.csv. Run `python run_all.py` first.")
        return

    with st.container(border=True):
        c1, c2, c3 = st.columns([2.2, 1.3, 1.1])
        all_models = metrics_df["model"].tolist()
        selected_models = c1.multiselect(
            "Select Models to Compare",
            options=all_models,
            default=all_models,
            key="mc_selected_models",
        )
        metric_label = c2.selectbox(
            "Primary Comparison Metric",
            options=list(METRIC_OPTIONS.keys()),
            index=0,
            key="mc_selected_metric",
        )
        split_choices = ["Chronological Test Set"]
        if not user_split_df.empty:
            split_choices.append("Held-Out User Split")
        split_mode = c3.selectbox("Evaluation Split", split_choices, key="mc_eval_split")

    active_df = user_split_df if split_mode == "Held-Out User Split" and not user_split_df.empty else metrics_df
    if not selected_models:
        st.warning("Select at least one model above to display the comparison chart and table.")
        return

    filtered = active_df[active_df["model"].isin(selected_models)].copy()
    col_name, higher_better = METRIC_OPTIONS[metric_label]

    best_row = filtered.sort_values(col_name, ascending=not higher_better).iloc[0]
    direction = "highest" if higher_better else "lowest"
    st.markdown(
        f"""
        <div class="cg-best-banner">
            <strong>Best Performing Model ({metric_label}):</strong>
            {best_row['model']} ({direction} among {len(filtered)} selected: <strong>{best_row[col_name]:.4f}</strong>
            | F1: {best_row['f1']:.4f} | PR-AUC: {best_row['pr_auc']:.4f})
        </div>
        """,
        unsafe_allow_html=True,
    )

    _render_comparison_chart(filtered, metric_label, col_name, higher_better, palette)

    sorted_tbl = filtered.sort_values(col_name, ascending=not higher_better).reset_index(drop=True)
    table_df = pd.DataFrame({
        "Model": sorted_tbl["model"],
        "Precision": sorted_tbl["precision"],
        "Recall": sorted_tbl["recall"],
        "F1-score": sorted_tbl["f1"],
        "PR-AUC": sorted_tbl["pr_auc"],
        "ROC-AUC": sorted_tbl["roc_auc"],
        "False Positives / User-Day": sorted_tbl["fp_per_user_day"],
    })
    st.dataframe(_style_metrics_table(table_df, palette), use_container_width=True, hide_index=True)

    _render_analysis_tabs(filtered, scenario_df, palette)
