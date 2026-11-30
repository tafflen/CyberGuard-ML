"""End-to-end runner for CyberGuard ML: load -> labels -> features -> train -> evaluate."""

import argparse
import time
import pandas as pd

import config
from src.evaluate import run_evaluation
from src.features import build_features_A, build_features_B, build_user_day_base
from src.labels import attach_labels
from src.load_data import load_all_sources, load_ldap, select_user_subset
from src.train import chronological_split, train_all_models


def build_dataset(sample_users: int | None) -> pd.DataFrame:
    """Run data loading, labeling, and Model A/B feature engineering."""
    print("[1/5] Loading LDAP snapshots...")
    ldap_df = load_ldap()
    selected_users = select_user_subset(ldap_df, sample_users)

    print("[2/5] Loading behavioral logs in chunks (dropping content columns)...")
    daily_sources = load_all_sources(selected_users=selected_users)

    print("[3/5] Building user-day grid and attaching ground-truth labels...")
    base_df = build_user_day_base(daily_sources)
    labeled_df = attach_labels(base_df)

    print("[4/5] Engineering Model A (individual) and Model B (role context) features...")
    feat_a_df = build_features_A(labeled_df)
    full_df = build_features_B(feat_a_df, ldap_df=ldap_df)

    config.PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    full_df.to_csv(config.USER_DAY_PATH, index=False)
    print(f"Saved processed user-day dataset to {config.USER_DAY_PATH} ({len(full_df):,} rows).")
    return full_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the full CyberGuard ML pipeline.")
    parser.add_argument(
        "--sample-users",
        type=int,
        default=config.SAMPLE_USERS,
        help="Optional user subset size (all insiders are always kept).",
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Force rebuilding data/processed/user_day.csv from raw logs.",
    )
    args = parser.parse_args()

    t0 = time.time()
    if config.USER_DAY_PATH.exists() and not args.rebuild:
        print(f"[1-4/5] Loading cached dataset from {config.USER_DAY_PATH} (pass --rebuild to regenerate)...")
        full_df = pd.read_csv(config.USER_DAY_PATH, parse_dates=["date"])
    else:
        full_df = build_dataset(args.sample_users)

    print("[5/5] Splitting chronologically, training 6 models, and evaluating...")
    train_df, test_df, cutoff = chronological_split(full_df)
    print(
        f"[Split] Cutoff: {cutoff.date()} | "
        f"Train rows: {len(train_df):,} (pos={int(train_df['label'].sum()):,}) | "
        f"Test rows: {len(test_df):,} (pos={int(test_df['label'].sum()):,})"
    )

    bundles = train_all_models(train_df, seed=config.RANDOM_SEED, save_models=True)
    run_evaluation(full_df, train_df, test_df, bundles)
    print(f"\nPipeline completed in {time.time() - t0:.1f}s.")
    print("Launch dashboard with: streamlit run app/dashboard.py")


if __name__ == "__main__":
    main()
