"""Ground-truth insider label loading and user-day labeling."""

from pathlib import Path
import pandas as pd

import config


def resolve_raw_path(*candidates: str) -> Path | None:
    """Return the first existing path under RAW_DATA_DIR (or RAW_DATA_DIR/r4.2)."""
    for rel in candidates:
        for base in (config.RAW_DATA_DIR, config.RAW_DATA_DIR / "r4.2"):
            path = base / rel
            if path.exists():
                return path
    return None


def load_insiders() -> pd.DataFrame:
    """Load CERT r4.2 insider metadata from answers/insiders.csv."""
    insiders_path = resolve_raw_path("answers/insiders.csv", "insiders.csv")
    if insiders_path is None:
        raise FileNotFoundError(
            f"Could not find answers/insiders.csv under {config.RAW_DATA_DIR}"
        )

    df = pd.read_csv(insiders_path)
    dataset_col = df["dataset"].astype(str).str.strip().str.lstrip("r")
    r42 = df[dataset_col == config.DATASET_RELEASE].copy()

    r42["user"] = r42["user"].astype(str).str.strip()
    r42["scenario"] = pd.to_numeric(r42["scenario"], errors="coerce").fillna(0).astype(int)
    r42["start_day"] = pd.to_datetime(r42["start"], errors="coerce").dt.normalize()
    r42["end_day"] = pd.to_datetime(r42["end"], errors="coerce").dt.normalize()
    r42 = r42.dropna(subset=["user", "start_day", "end_day"]).reset_index(drop=True)
    return r42[["user", "scenario", "start_day", "end_day"]]


def get_insider_users() -> set[str]:
    """Return the set of all r4.2 insider user IDs."""
    try:
        insiders = load_insiders()
        return set(insiders["user"].unique())
    except FileNotFoundError:
        return set()


def attach_labels(user_day_df: pd.DataFrame) -> pd.DataFrame:
    """Attach binary `label` (0/1) and `scenario` (0 if normal) to user-day rows."""
    df = user_day_df.copy()
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    df["label"] = 0
    df["scenario"] = 0

    insiders = load_insiders()
    # Map each insider's active [start_day, end_day] interval to user-day rows
    for _, row in insiders.iterrows():
        mask = (
            (df["user"] == row["user"])
            & (df["date"] >= row["start_day"])
            & (df["date"] <= row["end_day"])
        )
        df.loc[mask, "label"] = 1
        df.loc[mask, "scenario"] = int(row["scenario"])

    pos_count = int(df["label"].sum())
    total_count = len(df)
    pos_rate = (pos_count / total_count * 100.0) if total_count else 0.0
    print(
        f"[Labels] Total user-days: {total_count:,} | "
        f"Suspicious (label=1): {pos_count:,} ({pos_rate:.4f}%)"
    )
    return df
