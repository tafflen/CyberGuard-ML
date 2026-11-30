"""User-day feature engineering for Model A (individual) and Model B (role context)."""

import numpy as np
import pandas as pd

import config

BASE_COUNT_COLS = [
    "logon_count",
    "offhours_logon_count",
    "unique_pcs_used",
    "usb_connect_count",
    "file_activity_count",
    "emails_sent_count",
    "total_email_size",
    "total_attachments",
    "external_email_count",
    "http_request_count",
    "unique_domains",
    "job_site_visits",
    "cloud_storage_visits",
]

CATEGORICAL_ROLE_COLS = ["role", "department", "functional_unit"]


def build_user_day_base(daily_sources: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Merge per-source daily tables onto a complete (user, date) grid."""
    non_empty = [df for df in daily_sources.values() if df is not None and not df.empty]
    if not non_empty:
        raise ValueError("No source data was loaded; cannot build user-day dataset.")

    all_users = sorted(set().union(*(set(df["user"].unique()) for df in non_empty)))
    min_date = min(df["date"].min() for df in non_empty)
    max_date = max(df["date"].max() for df in non_empty)
    all_days = pd.date_range(min_date, max_date, freq="D")

    grid = pd.MultiIndex.from_product([all_users, all_days], names=["user", "date"])
    base = pd.DataFrame(index=grid).reset_index()

    for name, src_df in daily_sources.items():
        if src_df is not None and not src_df.empty:
            base = base.merge(src_df, on=["user", "date"], how="left")

    # Fill missing counts with 0 for days with no activity
    for col in base.columns:
        if col not in ("user", "date"):
            base[col] = base[col].fillna(0)

    for col in BASE_COUNT_COLS:
        if col not in base.columns:
            base[col] = 0

    offhours_cols = [c for c in base.columns if c.endswith("_offhours_ev")]
    base["offhours_events"] = base[offhours_cols].sum(axis=1) if offhours_cols else 0
    base["total_activity"] = (
        base["logon_count"]
        + base["usb_connect_count"]
        + base["file_activity_count"]
        + base["emails_sent_count"]
        + base["http_request_count"]
    )
    base["is_weekend"] = (base["date"].dt.dayofweek >= 5).astype("int8")
    return base.sort_values(["user", "date"]).reset_index(drop=True)


def build_features_A(df: pd.DataFrame) -> pd.DataFrame:
    """Build Model A features: individual daily behavior and causal history z-scores."""
    out = df.sort_values(["user", "date"]).reset_index(drop=True).copy()

    # Off-hours ratio across all activity on that day
    denom = out["total_activity"].replace(0, np.nan)
    out["offhours_ratio"] = (out["offhours_events"] / denom).fillna(0.0).clip(0.0, 1.0)

    # Expanding-window z-score vs. the user's OWN past days (shift(1) prevents leakage)
    for col in config.KEY_COUNT_COLS:
        if col not in out.columns:
            out[col] = 0.0
        past = out.groupby("user")[col].shift(1)
        past_mean = past.groupby(out["user"]).expanding().mean().reset_index(level=0, drop=True)
        past_std = past.groupby(out["user"]).expanding().std(ddof=0).reset_index(level=0, drop=True)
        # If historical std is 0 (e.g., always 0 before today), fall back to delta over past_mean
        safe_std = np.where(past_std > 1e-6, past_std, 1.0)
        z = np.where(past_mean.notna(), (out[col] - past_mean) / safe_std, 0.0)
        out[f"{col}_self_z"] = np.nan_to_num(z, nan=0.0, posinf=0.0, neginf=0.0)

    return out


def _attach_ldap_context(df: pd.DataFrame, ldap_df: pd.DataFrame | None) -> pd.DataFrame:
    """Attach role, department, and functional_unit from matching or latest LDAP month."""
    out = df.copy()
    if ldap_df is None or ldap_df.empty:
        for col in CATEGORICAL_ROLE_COLS:
            out[col] = "Unknown"
        return out

    ldap_clean = ldap_df[["user_id", "year_month"] + CATEGORICAL_ROLE_COLS].copy()
    ldap_clean = ldap_clean.rename(columns={"user_id": "user"})
    ldap_clean = ldap_clean.drop_duplicates(subset=["user", "year_month"], keep="last")

    latest_ldap = (
        ldap_clean.sort_values("year_month")
        .drop_duplicates(subset=["user"], keep="last")
        .drop(columns=["year_month"])
    )

    out["year_month"] = out["date"].dt.strftime("%Y-%m")
    out = out.merge(ldap_clean, on=["user", "year_month"], how="left")
    out = out.merge(latest_ldap, on="user", how="left", suffixes=("", "_latest"))

    for col in CATEGORICAL_ROLE_COLS:
        latest_col = f"{col}_latest"
        out[col] = out[col].fillna(out[latest_col]).fillna("Unknown").astype(str)
        out = out.drop(columns=[latest_col])

    return out.drop(columns=["year_month"])


def build_features_B(df: pd.DataFrame, ldap_df: pd.DataFrame | None = None) -> pd.DataFrame:
    """Build Model B features: Model A features plus LDAP role context & peer comparisons."""
    out = df.copy()
    if "offhours_ratio" not in out.columns:
        out = build_features_A(out)

    out = _attach_ldap_context(out, ldap_df)

    # Peer z-scores and ratio to role median on the same day (no future leakage)
    peer_grp = out.groupby(["date", "role"])
    for col in config.KEY_COUNT_COLS:
        peer_mean = peer_grp[col].transform("mean")
        peer_std = peer_grp[col].transform("std").fillna(0.0)
        safe_std = np.where(peer_std > 1e-6, peer_std, 1.0)
        out[f"{col}_peer_z"] = np.where(peer_std > 1e-6, (out[col] - peer_mean) / safe_std, 0.0)

        peer_med = peer_grp[col].transform("median")
        out[f"{col}_role_med_ratio"] = np.where(
            peer_med > 0, out[col] / peer_med, np.where(out[col] > 0, out[col], 0.0)
        )

    return out


def build_features_C(df: pd.DataFrame) -> pd.DataFrame:
    """TODO (Level 2): Add record-level & tenant-boundary features from API simulator.

    Planned features:
    - record_ownership_mismatch_count / ratio (accessing records owned by other users)
    - cross_tenant_access_count (requests crossing tenant_id boundaries)
    - data_sensitivity_score (weighted access to PII / confidential / restricted records)
    - response_outcome_error_rate (403/401/denied vs 200 bulk exports)
    """
    raise NotImplementedError("build_features_C is reserved for Level 2 API simulator integration.")


def build_features_D(df: pd.DataFrame) -> pd.DataFrame:
    """TODO (Level 2): Add cumulative cross-session record access features.

    Planned features:
    - cumulative_unique_records_7d / 30d (slow-burn scraping across sessions)
    - cumulative_sensitive_bytes_exported (rolling cross-session exfiltration volume)
    - novel_tenant_or_endpoint_count (first-time API endpoints/tenants accessed)
    """
    raise NotImplementedError("build_features_D is reserved for Level 2 API simulator integration.")


def get_model_a_feature_cols() -> list[str]:
    """Return numeric feature column names used by Model A."""
    self_z_cols = [f"{c}_self_z" for c in config.KEY_COUNT_COLS]
    return BASE_COUNT_COLS + ["total_activity", "offhours_ratio", "is_weekend"] + self_z_cols


def get_model_b_feature_cols() -> tuple[list[str], list[str]]:
    """Return (numeric_cols, categorical_cols) used by Model B."""
    peer_z_cols = [f"{c}_peer_z" for c in config.KEY_COUNT_COLS]
    ratio_cols = [f"{c}_role_med_ratio" for c in config.KEY_COUNT_COLS]
    num_cols = get_model_a_feature_cols() + peer_z_cols + ratio_cols
    return num_cols, list(CATEGORICAL_ROLE_COLS)
