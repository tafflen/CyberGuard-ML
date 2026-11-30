"""Chunked data loading and daily source summaries for CERT r4.2."""

from collections import defaultdict
import re
from pathlib import Path
import numpy as np
import pandas as pd

import config
from src.labels import get_insider_users, resolve_raw_path

_EMAIL_DOMAIN_RE = re.compile(r"@([A-Za-z0-9.-]+)")


def load_ldap() -> pd.DataFrame:
    """Load monthly LDAP snapshots into one DataFrame with `year_month`."""
    ldap_dir = resolve_raw_path("LDAP")
    if ldap_dir is None or not ldap_dir.is_dir():
        print("[WARN] LDAP directory not found; role context will be unavailable.")
        return pd.DataFrame()

    frames = []
    for csv_path in sorted(ldap_dir.glob("*.csv")):
        df = pd.read_csv(csv_path)
        df["year_month"] = csv_path.stem
        frames.append(df)

    if not frames:
        print("[WARN] No CSV files found inside LDAP directory.")
        return pd.DataFrame()

    ldap_df = pd.concat(frames, ignore_index=True)
    ldap_df["user_id"] = ldap_df["user_id"].astype(str).str.strip()
    print(
        f"[LDAP] Loaded {len(frames)} monthly files | "
        f"Rows: {len(ldap_df):,} | Unique users: {ldap_df['user_id'].nunique():,}"
    )
    return ldap_df


def select_user_subset(ldap_df: pd.DataFrame, sample_users: int | None) -> set[str] | None:
    """Return a deterministic user subset keeping all insiders, or None for all."""
    if sample_users is None:
        return None

    insiders = get_insider_users()
    all_users = set(ldap_df["user_id"].unique()) if not ldap_df.empty else set()
    if not all_users:
        logon_path = resolve_raw_path("logon.csv")
        if logon_path is not None:
            users_col = pd.read_csv(logon_path, usecols=["user"])["user"]
            all_users = set(users_col.astype(str).str.strip().unique())

    non_insiders = sorted(all_users - insiders)
    rng = np.random.default_rng(config.RANDOM_SEED)
    n_non_insiders = max(0, sample_users - len(insiders))
    picked = set(rng.choice(non_insiders, size=min(n_non_insiders, len(non_insiders)), replace=False))
    selected = insiders | picked
    print(
        f"[Sampling] Selected {len(selected):,} users "
        f"({len(insiders)} insiders + {len(picked)} non-insiders)."
    )
    return selected


def _add_time_fields(chunk: pd.DataFrame) -> pd.DataFrame:
    """Parse timestamps and add date (day), hour, is_off_hours, and is_weekend."""
    dt = pd.to_datetime(chunk["date"], format=config.DATE_FORMAT, errors="coerce")
    chunk = chunk.loc[dt.notna()].copy()
    dt = dt.loc[chunk.index]
    chunk["ts"] = dt
    chunk["date"] = dt.dt.normalize()
    chunk["hour"] = dt.dt.hour
    chunk["is_off_hours"] = ((chunk["hour"] < config.WORK_START_HOUR) | (chunk["hour"] >= config.WORK_END_HOUR)).astype("int8")
    chunk["is_weekend"] = (dt.dt.dayofweek >= 5).astype("int8")
    return chunk


def _has_external_recipient(to_val: str, cc_val: str, bcc_val: str) -> int:
    combined = f"{to_val or ''};{cc_val or ''};{bcc_val or ''}".lower()
    domains = _EMAIL_DOMAIN_RE.findall(combined)
    return int(any(d not in config.COMPANY_DOMAINS for d in domains))


def _iter_clean_chunks(path: Path, usecols: list[str], selected_users: set[str] | None):
    """Yield cleaned chunks for a source CSV without loading `content`."""
    header = pd.read_csv(path, nrows=0).columns.tolist()
    valid_cols = [c for c in usecols if c in header]
    for chunk in pd.read_csv(path, usecols=valid_cols, chunksize=config.CHUNK_SIZE, low_memory=False):
        chunk["user"] = chunk["user"].astype(str).str.strip()
        if selected_users is not None:
            chunk = chunk[chunk["user"].isin(selected_users)]
        if chunk.empty:
            continue
        chunk = _add_time_fields(chunk)
        if not chunk.empty:
            yield chunk


def _print_stats(name: str, rows: int, users: set[str], min_dt, max_dt) -> None:
    drange = f"{min_dt.date()} to {max_dt.date()}" if min_dt is not None else "N/A"
    print(f"[{name}] Rows: {rows:,} | Users: {len(users):,} | Date range: {drange}")


def _merge_sum(acc: dict[tuple, list[float]], df_agg: pd.DataFrame, cols: list[str]) -> None:
    for row in df_agg.itertuples(index=False):
        key = (row[0], row[1])
        cur = acc.get(key)
        vals = row[2:]
        if cur is None:
            acc[key] = list(vals)
        else:
            for i, v in enumerate(vals):
                cur[i] += v


def _dict_to_df(acc: dict[tuple, list[float]], cols: list[str]) -> pd.DataFrame:
    if not acc:
        return pd.DataFrame(columns=["user", "date"] + cols)
    rows = [(k[0], k[1], *v) for k, v in acc.items()]
    return pd.DataFrame(rows, columns=["user", "date"] + cols)


def load_all_sources(selected_users: set[str] | None = None) -> dict[str, pd.DataFrame]:
    """Load and daily-aggregate all available CERT r4.2 sources in chunks."""
    daily: dict[str, pd.DataFrame] = {}

    # 1. Logon
    logon_path = resolve_raw_path("logon.csv")
    if logon_path is None:
        print("[WARN] logon.csv not found; skipping.")
    else:
        acc, pc_sets, users, rows, min_dt, max_dt = {}, defaultdict(set), set(), 0, None, None
        for ch in _iter_clean_chunks(logon_path, ["date", "user", "pc", "activity"], selected_users):
            rows += len(ch)
            users.update(ch["user"].unique())
            min_dt = ch["ts"].min() if min_dt is None else min(min_dt, ch["ts"].min())
            max_dt = ch["ts"].max() if max_dt is None else max(max_dt, ch["ts"].max())
            is_logon = (ch["activity"].astype(str).str.strip().str.lower() == "logon").astype("int32")
            ch["logon_ev"] = is_logon
            ch["offhours_logon_ev"] = (is_logon & (ch["is_off_hours"] == 1)).astype("int32")
            ch["offhours_ev"] = ch["is_off_hours"].astype("int32")
            ch["total_ev"] = 1
            agg = ch.groupby(["user", "date"], as_index=False)[["logon_ev", "offhours_logon_ev", "offhours_ev", "total_ev"]].sum()
            _merge_sum(acc, agg, ["logon_count", "offhours_logon_count", "logon_offhours_ev", "logon_total_ev"])
            for u, d, pc in zip(ch["user"], ch["date"], ch["pc"]):
                pc_sets[(u, d)].add(pc)
        _print_stats("logon", rows, users, min_dt, max_dt)
        df_logon = _dict_to_df(acc, ["logon_count", "offhours_logon_count", "logon_offhours_ev", "logon_total_ev"])
        df_logon["unique_pcs_used"] = [len(pc_sets[(u, d)]) for u, d in zip(df_logon["user"], df_logon["date"])]
        daily["logon"] = df_logon

    # 2. Device (USB)
    dev_path = resolve_raw_path("device.csv")
    if dev_path is None:
        print("[WARN] device.csv not found; skipping.")
    else:
        acc, users, rows, min_dt, max_dt = {}, set(), 0, None, None
        for ch in _iter_clean_chunks(dev_path, ["date", "user", "pc", "activity"], selected_users):
            rows += len(ch)
            users.update(ch["user"].unique())
            min_dt = ch["ts"].min() if min_dt is None else min(min_dt, ch["ts"].min())
            max_dt = ch["ts"].max() if max_dt is None else max(max_dt, ch["ts"].max())
            ch["usb_connect_ev"] = (ch["activity"].astype(str).str.strip().str.lower() == "connect").astype("int32")
            ch["offhours_ev"] = ch["is_off_hours"].astype("int32")
            ch["total_ev"] = 1
            agg = ch.groupby(["user", "date"], as_index=False)[["usb_connect_ev", "offhours_ev", "total_ev"]].sum()
            _merge_sum(acc, agg, ["usb_connect_count", "device_offhours_ev", "device_total_ev"])
        _print_stats("device", rows, users, min_dt, max_dt)
        daily["device"] = _dict_to_df(acc, ["usb_connect_count", "device_offhours_ev", "device_total_ev"])

    # 3. File
    file_path = resolve_raw_path("file.csv")
    if file_path is None:
        print("[WARN] file.csv not found; skipping.")
    else:
        acc, users, rows, min_dt, max_dt = {}, set(), 0, None, None
        for ch in _iter_clean_chunks(file_path, ["date", "user", "pc", "filename"], selected_users):
            rows += len(ch)
            users.update(ch["user"].unique())
            min_dt = ch["ts"].min() if min_dt is None else min(min_dt, ch["ts"].min())
            max_dt = ch["ts"].max() if max_dt is None else max(max_dt, ch["ts"].max())
            ch["file_ext"] = ch["filename"].astype(str).str.rsplit(".", n=1).str[-1].str.lower()
            ch["file_ev"] = 1
            ch["offhours_ev"] = ch["is_off_hours"].astype("int32")
            agg = ch.groupby(["user", "date"], as_index=False)[["file_ev", "offhours_ev"]].sum()
            _merge_sum(acc, agg, ["file_activity_count", "file_offhours_ev"])
        _print_stats("file", rows, users, min_dt, max_dt)
        daily["file"] = _dict_to_df(acc, ["file_activity_count", "file_offhours_ev"])

    # 4. Email
    email_path = resolve_raw_path("email.csv")
    if email_path is None:
        print("[WARN] email.csv not found; skipping.")
    else:
        acc, users, rows, min_dt, max_dt = {}, set(), 0, None, None
        cols = ["date", "user", "pc", "to", "cc", "bcc", "size", "attachments"]
        for ch in _iter_clean_chunks(email_path, cols, selected_users):
            rows += len(ch)
            users.update(ch["user"].unique())
            min_dt = ch["ts"].min() if min_dt is None else min(min_dt, ch["ts"].min())
            max_dt = ch["ts"].max() if max_dt is None else max(max_dt, ch["ts"].max())
            ch["emails_sent_ev"] = 1
            ch["size"] = pd.to_numeric(ch["size"], errors="coerce").fillna(0)
            ch["attachments"] = pd.to_numeric(ch["attachments"], errors="coerce").fillna(0)
            to_c = ch["to"].fillna("") if "to" in ch else [""] * len(ch)
            cc_c = ch["cc"].fillna("") if "cc" in ch else [""] * len(ch)
            bcc_c = ch["bcc"].fillna("") if "bcc" in ch else [""] * len(ch)
            ch["ext_ev"] = [_has_external_recipient(t, c, b) for t, c, b in zip(to_c, cc_c, bcc_c)]
            ch["offhours_ev"] = ch["is_off_hours"].astype("int32")
            agg = ch.groupby(["user", "date"], as_index=False)[
                ["emails_sent_ev", "size", "attachments", "ext_ev", "offhours_ev"]
            ].sum()
            _merge_sum(acc, agg, ["emails_sent_count", "total_email_size", "total_attachments", "external_email_count", "email_offhours_ev"])
        _print_stats("email", rows, users, min_dt, max_dt)
        daily["email"] = _dict_to_df(acc, ["emails_sent_count", "total_email_size", "total_attachments", "external_email_count", "email_offhours_ev"])

    # 5. HTTP
    http_path = resolve_raw_path("http.csv")
    if http_path is None:
        print("[WARN] http.csv not found; skipping.")
    else:
        acc, dom_sets, dom_ids = {}, defaultdict(set), {}
        users, rows, min_dt, max_dt = set(), 0, None, None
        job_pat = "|".join(re.escape(k) for k in config.JOB_SITE_KEYWORDS)
        cloud_pat = "|".join(re.escape(k) for k in config.CLOUD_STORAGE_KEYWORDS)
        for ch in _iter_clean_chunks(http_path, ["date", "user", "pc", "url"], selected_users):
            rows += len(ch)
            users.update(ch["user"].unique())
            min_dt = ch["ts"].min() if min_dt is None else min(min_dt, ch["ts"].min())
            max_dt = ch["ts"].max() if max_dt is None else max(max_dt, ch["ts"].max())
            dom_series = (
                ch["url"]
                .astype(str)
                .str.extract(r"^(?:https?://)?([^/:]+)", expand=False)
                .str.lower()
                .fillna("")
            )
            ch["http_ev"] = 1
            ch["job_ev"] = dom_series.str.contains(job_pat, regex=True).astype("int32")
            ch["cloud_ev"] = dom_series.str.contains(cloud_pat, regex=True).astype("int32")
            ch["offhours_ev"] = ch["is_off_hours"].astype("int32")
            agg = ch.groupby(["user", "date"], as_index=False)[["http_ev", "job_ev", "cloud_ev", "offhours_ev"]].sum()
            _merge_sum(acc, agg, ["http_request_count", "job_site_visits", "cloud_storage_visits", "http_offhours_ev"])
            dedup = pd.DataFrame({"user": ch["user"], "date": ch["date"], "dom": dom_series}).drop_duplicates()
            for u, d, dom in zip(dedup["user"], dedup["date"], dedup["dom"]):
                if dom:
                    did = dom_ids.setdefault(dom, len(dom_ids))
                    dom_sets[(u, d)].add(did)
        _print_stats("http", rows, users, min_dt, max_dt)
        df_http = _dict_to_df(acc, ["http_request_count", "job_site_visits", "cloud_storage_visits", "http_offhours_ev"])
        df_http["unique_domains"] = [len(dom_sets[(u, d)]) for u, d in zip(df_http["user"], df_http["date"])]
        daily["http"] = df_http

    return daily
