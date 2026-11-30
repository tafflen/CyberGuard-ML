"""Model evaluation, plots, scenario recall, multi-seed stability, and summary."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)

import config
from src.train import predict_scores, train_all_models, user_based_split


def compute_metrics(y_true: np.ndarray, scores: np.ndarray, preds: np.ndarray) -> dict:
    """Compute classification, ranking, confusion matrix, and FP/user-day metrics."""
    tn, fp, fn, tp = confusion_matrix(y_true, preds, labels=[0, 1]).ravel()
    pr_auc = float(average_precision_score(y_true, scores)) if y_true.sum() > 0 else 0.0
    roc_auc = (
        float(roc_auc_score(y_true, scores))
        if 0 < y_true.sum() < len(y_true)
        else 0.0
    )
    return {
        "precision": float(precision_score(y_true, preds, zero_division=0)),
        "recall": float(recall_score(y_true, preds, zero_division=0)),
        "f1": float(f1_score(y_true, preds, zero_division=0)),
        "pr_auc": pr_auc,
        "roc_auc": roc_auc,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "fp_per_user_day": float(fp / max(len(y_true), 1)),
    }


def _evaluate_split(bundles: dict[str, dict], test_df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    y_true = test_df["label"].to_numpy()
    rows, outputs = [], {}
    for name, bundle in bundles.items():
        scores, preds = predict_scores(bundle, test_df)
        metrics = compute_metrics(y_true, scores, preds)
        metrics["model"] = name
        metrics["threshold"] = float(bundle["threshold"])
        rows.append(metrics)
        outputs[name] = (scores, preds)

    cols = [
        "model", "precision", "recall", "f1", "pr_auc", "roc_auc",
        "fp_per_user_day", "tp", "fp", "fn", "tn", "threshold",
    ]
    return pd.DataFrame(rows)[cols], outputs


def compute_scenario_recall(test_df: pd.DataFrame, model_outputs: dict) -> pd.DataFrame:
    """Compute recall per insider scenario present in test_df."""
    scenarios = sorted(s for s in test_df["scenario"].unique() if s > 0)
    records = []
    for model_name, (_, preds) in model_outputs.items():
        row = {"model": model_name}
        for sc in scenarios:
            mask = (test_df["scenario"] == sc).to_numpy()
            n_pos = int(mask.sum())
            row[f"scenario_{sc}_recall"] = float(preds[mask].sum() / n_pos) if n_pos else np.nan
            row[f"scenario_{sc}_support"] = n_pos
        records.append(row)
    return pd.DataFrame(records)


def run_multi_seed_stability(train_df: pd.DataFrame, test_df: pd.DataFrame) -> pd.DataFrame:
    """Repeat training with 5 random seeds and report mean/std of F1 and PR-AUC."""
    y_true = test_df["label"].to_numpy()
    records = []
    for seed in config.EVAL_SEEDS:
        bundles = train_all_models(train_df, seed=seed, save_models=False)
        for name, bundle in bundles.items():
            scores, preds = predict_scores(bundle, test_df)
            records.append({
                "model": name,
                "seed": seed,
                "f1": float(f1_score(y_true, preds, zero_division=0)),
                "pr_auc": float(average_precision_score(y_true, scores)) if y_true.sum() > 0 else 0.0,
            })

    seed_df = pd.DataFrame(records)
    summary = seed_df.groupby("model", as_index=False).agg(
        f1_mean_5seed=("f1", "mean"),
        f1_std_5seed=("f1", "std"),
        pr_auc_mean_5seed=("pr_auc", "mean"),
        pr_auc_std_5seed=("pr_auc", "std"),
    )
    return summary.fillna(0.0)


def _save_confusion_matrices(test_df: pd.DataFrame, model_outputs: dict, out_path) -> None:
    y_true = test_df["label"].to_numpy()
    n = len(model_outputs)
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    for ax, (name, (_, preds)) in zip(axes.flat, model_outputs.items()):
        cm = confusion_matrix(y_true, preds, labels=[0, 1])
        sns.heatmap(cm, annot=True, fmt=",d", cmap="Blues", cbar=False, ax=ax)
        ax.set_title(name, fontsize=10)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
    for ax in axes.flat[n:]:
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def _save_pr_curves(test_df: pd.DataFrame, model_outputs: dict, out_path) -> None:
    y_true = test_df["label"].to_numpy()
    fig, ax = plt.subplots(figsize=(9, 6))
    for name, (scores, _) in model_outputs.items():
        if y_true.sum() > 0:
            prec, rec, _ = precision_recall_curve(y_true, scores)
            ap = average_precision_score(y_true, scores)
            ax.plot(rec, prec, label=f"{name} (PR-AUC={ap:.3f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Curves (Chronological Test Set)")
    ax.legend(loc="best", fontsize=8)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def _save_lgbm_importance(bundle: dict, out_path, top_n: int = 20) -> None:
    importances = bundle["model"].feature_importances_
    names = [n.replace("num__", "").replace("cat__", "") for n in bundle["feature_names"]]
    imp_df = (
        pd.DataFrame({"feature": names, "importance": importances})
        .sort_values("importance", ascending=False)
        .head(top_n)
    )
    fig, ax = plt.subplots(figsize=(9, 6))
    sns.barplot(data=imp_df, x="importance", y="feature", color="#2b6cb0", ax=ax)
    ax.set_title(f"Top {top_n} LightGBM (Model B) Feature Importances")
    ax.set_xlabel("Split Importance")
    ax.set_ylabel("")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def _save_flagged_days(test_df: pd.DataFrame, model_outputs: dict, winner: str, out_path) -> None:
    scores, preds = model_outputs[winner]
    flagged = test_df.loc[preds == 1, ["user", "date", "role", "department", "scenario", "label"]].copy()
    flagged["score"] = scores[preds == 1]
    flagged["model"] = winner
    flagged["date"] = pd.to_datetime(flagged["date"]).dt.strftime("%Y-%m-%d")
    flagged = flagged[["user", "date", "role", "department", "score", "scenario", "label", "model"]]
    flagged = flagged.sort_values("score", ascending=False).reset_index(drop=True)
    flagged.to_csv(out_path, index=False)


def _print_summary(metrics_df: pd.DataFrame, scen_df: pd.DataFrame, user_df: pd.DataFrame | None) -> None:
    supervised = metrics_df[metrics_df["model"] != "Rule Baseline (99th Pct)"]
    winner = supervised.sort_values("pr_auc", ascending=False).iloc[0]
    row_a = metrics_df[metrics_df["model"] == "LightGBM (Model A)"].iloc[0]
    row_b = metrics_df[metrics_df["model"] == "LightGBM (Model B)"].iloc[0]
    role_delta = row_b["pr_auc"] - row_a["pr_auc"]

    print("\n=== Evaluation Summary ===")
    print(
        f"Winning model (by PR-AUC): {winner['model']} | "
        f"PR-AUC={winner['pr_auc']:.4f}, F1={winner['f1']:.4f}, "
        f"Precision={winner['precision']:.4f}, Recall={winner['recall']:.4f}"
    )
    print(
        f"Model A vs Model B (LightGBM): Model A PR-AUC={row_a['pr_auc']:.4f}, F1={row_a['f1']:.4f} | "
        f"Model B PR-AUC={row_b['pr_auc']:.4f}, F1={row_b['f1']:.4f} "
        f"({'role context improved PR-AUC' if role_delta > 0 else 'role context did not improve PR-AUC'} by {role_delta:+.4f})"
    )
    if not scen_df.empty:
        print("\nPer-Scenario Recall (Test Set):")
        print(scen_df.to_string(index=False))
    if user_df is not None:
        print("\nHeld-Out User Split Comparison:")
        print(user_df[["model", "precision", "recall", "f1", "pr_auc", "roc_auc"]].to_string(index=False))
    print(
        "\nCaveats & Failure Modes: CERT r4.2 is a synthetic benchmark with heavy class imbalance; "
        "user-day aggregation misses intra-day sequence details and has no API record-level or "
        "cross-tenant signals. Unsupervised Isolation Forest flags rare high-volume days with many "
        "false positives, and fixed chronological cutoffs may contain fewer positives for some scenarios."
    )


def run_evaluation(
    full_df: pd.DataFrame, train_df: pd.DataFrame, test_df: pd.DataFrame, bundles: dict[str, dict]
) -> pd.DataFrame:
    """Run full evaluation suite and write CSVs + plots to outputs/."""
    config.OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    metrics_df, model_outputs = _evaluate_split(bundles, test_df)
    seed_df = run_multi_seed_stability(train_df, test_df)
    metrics_df = metrics_df.merge(seed_df, on="model", how="left")
    metrics_df.to_csv(config.OUTPUTS_DIR / "metrics.csv", index=False)

    scen_df = compute_scenario_recall(test_df, model_outputs)
    scen_df.to_csv(config.OUTPUTS_DIR / "scenario_recall.csv", index=False)

    user_split = user_based_split(full_df, seed=config.RANDOM_SEED)
    user_metrics_df = None
    if user_split is not None:
        u_train, u_test = user_split
        u_bundles = train_all_models(u_train, seed=config.RANDOM_SEED, save_models=False)
        user_metrics_df, _ = _evaluate_split(u_bundles, u_test)
        user_metrics_df.to_csv(config.OUTPUTS_DIR / "user_split_metrics.csv", index=False)

    _save_confusion_matrices(test_df, model_outputs, config.OUTPUTS_DIR / "confusion_matrices.png")
    _save_pr_curves(test_df, model_outputs, config.OUTPUTS_DIR / "pr_curves.png")
    _save_lgbm_importance(bundles["LightGBM (Model B)"], config.OUTPUTS_DIR / "lgbm_feature_importance.png")

    winner_name = metrics_df.sort_values("pr_auc", ascending=False).iloc[0]["model"]
    _save_flagged_days(test_df, model_outputs, winner_name, config.OUTPUTS_DIR / "flagged_user_days.csv")

    print("\n=== Chronological Test Metrics ===")
    print(metrics_df.to_string(index=False))
    _print_summary(metrics_df, scen_df, user_metrics_df)
    return metrics_df
