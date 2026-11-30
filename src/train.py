"""Model training, leak-free preprocessing, threshold tuning, and model saving."""

import re
import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

import config
from src.features import get_model_a_feature_cols, get_model_b_feature_cols


def chronological_split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.Timestamp]:
    """Split user-day DataFrame chronologically (~70% train, ~30% test)."""
    dates = np.sort(df["date"].unique())
    if config.SPLIT_DATE:
        cutoff = pd.Timestamp(config.SPLIT_DATE)
    else:
        idx = max(1, min(len(dates) - 1, int(len(dates) * config.TRAIN_FRACTION)))
        cutoff = pd.Timestamp(dates[idx])

    train_df = df[df["date"] < cutoff].reset_index(drop=True)
    test_df = df[df["date"] >= cutoff].reset_index(drop=True)
    return train_df, test_df, cutoff


def user_based_split(df: pd.DataFrame, seed: int = config.RANDOM_SEED) -> tuple[pd.DataFrame, pd.DataFrame] | None:
    """Split by user (holding out ~30% of insiders entirely) if enough insiders exist."""
    user_labels = df.groupby("user")["label"].max()
    n_insiders = int(user_labels.sum())
    if n_insiders < config.MIN_INSIDERS_FOR_USER_SPLIT:
        return None

    splitter = StratifiedShuffleSplit(n_splits=1, test_size=1.0 - config.TRAIN_FRACTION, random_state=seed)
    users = user_labels.index.to_numpy()
    y_u = user_labels.to_numpy()
    train_idx, test_idx = next(splitter.split(users, y_u))
    train_users = set(users[train_idx])
    test_users = set(users[test_idx])

    train_df = df[df["user"].isin(train_users)].reset_index(drop=True)
    test_df = df[df["user"].isin(test_users)].reset_index(drop=True)
    return train_df, test_df


def _make_tree_preprocessor(num_cols: list[str], cat_cols: list[str]) -> ColumnTransformer:
    transformers = [("num", "passthrough", num_cols)]
    if cat_cols:
        enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
        transformers.append(("cat", enc, cat_cols))
    return ColumnTransformer(transformers=transformers, remainder="drop")


def _make_linear_preprocessor(num_cols: list[str], cat_cols: list[str]) -> ColumnTransformer:
    transformers = [("num", StandardScaler(), num_cols)]
    if cat_cols:
        enc = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        transformers.append(("cat", enc, cat_cols))
    return ColumnTransformer(transformers=transformers, remainder="drop")


def _tune_f1_threshold(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Pick probability/score threshold maximizing F1 (never called on test set)."""
    if y_true.sum() == 0:
        return 0.5
    prec, rec, thresholds = precision_recall_curve(y_true, scores)
    if len(thresholds) == 0:
        return 0.5
    f1 = (2 * prec[:-1] * rec[:-1]) / np.maximum(prec[:-1] + rec[:-1], 1e-12)
    best_idx = int(np.argmax(f1))
    return float(thresholds[best_idx])


def _get_val_slice(train_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Carve out an internal validation slice from the end of train_df."""
    dates = np.sort(train_df["date"].unique())
    split_idx = max(1, int(len(dates) * (1.0 - config.VAL_FRACTION_WITHIN_TRAIN)))
    val_cutoff = pd.Timestamp(dates[split_idx])
    tr_sub = train_df[train_df["date"] < val_cutoff]
    val_sub = train_df[train_df["date"] >= val_cutoff]
    if val_sub["label"].sum() < 5 or tr_sub["label"].sum() < 5:
        # Fallback if positives are concentrated in one period (still train-only)
        return train_df, train_df
    return tr_sub, val_sub


def _fit_supervised_with_threshold(
    model_fn, preproc_fn, num_cols: list[str], cat_cols: list[str], train_df: pd.DataFrame
) -> dict:
    """Tune threshold on internal train/val split, then refit on full train_df."""
    cols = num_cols + cat_cols
    tr_sub, val_sub = _get_val_slice(train_df)

    val_prep = preproc_fn(num_cols, cat_cols)
    X_tr_sub = val_prep.fit_transform(tr_sub[cols])
    y_tr_sub = tr_sub["label"].to_numpy()
    val_model = model_fn(y_tr_sub)
    val_model.fit(X_tr_sub, y_tr_sub)

    X_val_sub = val_prep.transform(val_sub[cols])
    val_scores = val_model.predict_proba(X_val_sub)[:, 1]
    threshold = _tune_f1_threshold(val_sub["label"].to_numpy(), val_scores)

    # Refit scaler/encoder and model on the full training data
    full_prep = preproc_fn(num_cols, cat_cols)
    X_full = full_prep.fit_transform(train_df[cols])
    y_full = train_df["label"].to_numpy()
    full_model = model_fn(y_full)
    full_model.fit(X_full, y_full)

    feature_names = list(full_prep.get_feature_names_out())
    return {
        "model": full_model,
        "preprocessor": full_prep,
        "input_cols": cols,
        "feature_names": feature_names,
        "threshold": threshold,
        "kind": "supervised",
    }


def _slugify(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def train_all_models(
    train_df: pd.DataFrame, seed: int = config.RANDOM_SEED, save_models: bool = True
) -> dict[str, dict]:
    """Train all 6 baseline and ML models on train_df only."""
    cols_a = get_model_a_feature_cols()
    num_b, cat_b = get_model_b_feature_cols()
    bundles: dict[str, dict] = {}

    # 1. Simple rule baseline (99th percentile of training total_activity)
    p99 = float(np.percentile(train_df["total_activity"], config.BASELINE_PERCENTILE))
    bundles["Rule Baseline (99th Pct)"] = {
        "model": None,
        "preprocessor": None,
        "input_cols": ["total_activity"],
        "feature_names": ["total_activity"],
        "threshold": p99,
        "kind": "rule",
    }

    # 2. Logistic Regression (Model B)
    bundles["Logistic Regression (Model B)"] = _fit_supervised_with_threshold(
        lambda y: LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=seed
        ),
        _make_linear_preprocessor,
        num_b,
        cat_b,
        train_df,
    )

    def _lgbm_factory(y: np.ndarray) -> LGBMClassifier:
        n_pos = max(int(y.sum()), 1)
        n_neg = max(int((y == 0).sum()), 1)
        return LGBMClassifier(
            n_estimators=200,
            learning_rate=0.05,
            num_leaves=31,
            scale_pos_weight=n_neg / n_pos,
            random_state=seed,
            n_jobs=-1,
            verbose=-1,
        )

    # 3. LightGBM (Model A)
    bundles["LightGBM (Model A)"] = _fit_supervised_with_threshold(
        _lgbm_factory, _make_tree_preprocessor, cols_a, [], train_df
    )

    # 4. LightGBM (Model B)
    bundles["LightGBM (Model B)"] = _fit_supervised_with_threshold(
        _lgbm_factory, _make_tree_preprocessor, num_b, cat_b, train_df
    )

    # 5. Random Forest (Model B)
    bundles["Random Forest (Model B)"] = _fit_supervised_with_threshold(
        lambda y: RandomForestClassifier(
            n_estimators=150,
            max_depth=12,
            class_weight="balanced_subsample",
            random_state=seed,
            n_jobs=-1,
        ),
        _make_tree_preprocessor,
        num_b,
        cat_b,
        train_df,
    )

    # 6. Isolation Forest (unsupervised, Model B)
    iso_prep = _make_linear_preprocessor(num_b, cat_b)
    X_iso = iso_prep.fit_transform(train_df[num_b + cat_b])
    iso_model = IsolationForest(
        n_estimators=150,
        contamination=config.IF_CONTAMINATION,
        random_state=seed,
        n_jobs=-1,
    )
    iso_model.fit(X_iso)
    bundles["Isolation Forest (Model B)"] = {
        "model": iso_model,
        "preprocessor": iso_prep,
        "input_cols": num_b + cat_b,
        "feature_names": list(iso_prep.get_feature_names_out()),
        "threshold": 0.0,  # -decision_function > 0 matches IsolationForest predict == -1
        "kind": "unsupervised",
    }

    if save_models:
        config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
        for name, bundle in bundles.items():
            joblib.dump(bundle, config.MODELS_DIR / f"{_slugify(name)}.joblib")

    return bundles


def predict_scores(bundle: dict, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Compute continuous anomaly/risk scores and binary predictions from a model bundle."""
    kind = bundle["kind"]
    if kind == "rule":
        scores = df["total_activity"].to_numpy(dtype=float)
        preds = (scores > bundle["threshold"]).astype(int)
        return scores, preds

    X = bundle["preprocessor"].transform(df[bundle["input_cols"]])
    if kind == "supervised":
        scores = bundle["model"].predict_proba(X)[:, 1]
    else:
        # Negate decision_function so higher score = more anomalous
        scores = -bundle["model"].decision_function(X)
    preds = (scores > bundle["threshold"]).astype(int)
    return scores, preds
