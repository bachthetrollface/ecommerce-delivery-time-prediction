"""Model training, threshold selection, subgroup evaluation, and MLflow registration."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any, Dict, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    average_precision_score,
    mean_absolute_error,
    precision_score,
    recall_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import PROJECT_ROOT, Settings, get_settings
from src.features import ensure_feature_columns
from src.models.baselines import (
    GlobalMedianBaseline,
    PromisedDateBaseline,
    RouteLateRateBaseline,
    RouteMedianETABaseline,
)
from src.models.bundle import DeliveryModelBundle
from src.schemas import CATEGORICAL_FEATURES, NUMERIC_FEATURES

try:
    from catboost import CatBoostClassifier, CatBoostRegressor

    HAS_CATBOOST = True
except Exception:
    HAS_CATBOOST = False

try:
    import mlflow
    from mlflow.tracking import MlflowClient

    HAS_MLFLOW = True
except Exception:
    HAS_MLFLOW = False


def get_git_commit() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=PROJECT_ROOT,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except Exception:
        return "unknown"


def get_dvc_version(raw_dir: Path) -> str:
    dvc_file = raw_dir.with_suffix(".dvc")
    if dvc_file.exists():
        for line in dvc_file.read_text(encoding="utf-8").splitlines():
            if "md5:" in line:
                return line.split("md5:", 1)[1].strip()
    return "untracked-local"


def _make_linear_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", min_frequency=5),
                CATEGORICAL_FEATURES,
            ),
            (
                "num",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                NUMERIC_FEATURES,
            ),
        ]
    )


def _make_tree_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
            (
                "num",
                SimpleImputer(strategy="median"),
                NUMERIC_FEATURES,
            ),
        ]
    )


def select_threshold_for_budget(y_prob: np.ndarray, budget_rate: float = 0.10) -> float:
    """Choose operating threshold on validation so ~budget_rate of orders trigger alerts."""
    if len(y_prob) == 0:
        return 0.5
    quantile = float(np.clip(1.0 - budget_rate, 0.0, 1.0))
    return float(np.quantile(y_prob, quantile))


def evaluate_eta(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    abs_err = np.abs(y_true - y_pred)
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "p90_abs_error": float(np.quantile(abs_err, 0.90)),
        "n_samples": int(len(y_true)),
    }


def evaluate_late_at_budget(y_true: np.ndarray, y_prob: np.ndarray, budget_rate: float = 0.10) -> Dict[str, float]:
    """Compare late classifiers at the exact same number of inspections (top-k = budget_rate * N)."""
    k = max(1, int(round(len(y_prob) * budget_rate)))
    order = np.argsort(-y_prob, kind="mergesort")
    top_k_idx = order[:k]
    y_pred = np.zeros(len(y_prob), dtype=int)
    y_pred[top_k_idx] = 1
    ap = float(average_precision_score(y_true, y_prob)) if len(np.unique(y_true)) > 1 else 0.0
    tp = int(np.sum((y_pred == 1) & (y_true == 1)))
    fp = int(np.sum((y_pred == 1) & (y_true == 0)))
    fn = int(np.sum((y_pred == 0) & (y_true == 1)))
    return {
        "ap": ap,
        "precision": float(tp / max(tp + fp, 1)),
        "recall": float(tp / max(tp + fn, 1)),
        "alert_rate": float(k / max(len(y_prob), 1)),
        "alerts_total": int(k),
        "late_caught_tp": tp,
        "false_alerts_fp": fp,
        "missed_late_fn": fn,
        "n_samples": int(len(y_true)),
    }


def evaluate_late(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> Dict[str, float]:
    y_pred = (y_prob >= threshold).astype(int)
    ap = float(average_precision_score(y_true, y_prob)) if len(np.unique(y_true)) > 1 else 0.0
    precision = float(precision_score(y_true, y_pred, zero_division=0))
    recall = float(recall_score(y_true, y_pred, zero_division=0))
    tp = int(np.sum((y_pred == 1) & (y_true == 1)))
    fp = int(np.sum((y_pred == 1) & (y_true == 0)))
    fn = int(np.sum((y_pred == 0) & (y_true == 1)))
    return {
        "ap": ap,
        "precision": precision,
        "recall": recall,
        "alert_rate": float(np.mean(y_pred)),
        "alerts_total": int(np.sum(y_pred)),
        "late_caught_tp": tp,
        "false_alerts_fp": fp,
        "missed_late_fn": fn,
        "n_samples": int(len(y_true)),
    }


def evaluate_subgroups(
    df: pd.DataFrame,
    eta_pred: np.ndarray,
    late_prob: np.ndarray,
    threshold: float,
    route_counts: Dict[str, int],
    min_samples: int = 30,
) -> Dict[str, Dict[str, Any]]:
    """Evaluate same-state, cross-state, and rare-route (<30 train orders) subgroups (README Section 4)."""
    is_same = df["is_same_state"].to_numpy() == 1
    is_rare = df["route"].astype(str).map(lambda r: route_counts.get(r, 0) < min_samples).to_numpy()

    groups = {
        "same_state": is_same,
        "cross_state": ~is_same,
        "rare_route": is_rare,
    }
    report: dict[str, dict[str, Any]] = {}
    y_eta = df["eta_days"].to_numpy(dtype=float)
    y_late = df["is_late"].to_numpy(dtype=int)

    for name, mask in groups.items():
        if int(np.sum(mask)) == 0:
            report[name] = {"n_samples": 0}
            continue
        report[name] = {
            "n_samples": int(np.sum(mask)),
            "eta": evaluate_eta(y_eta[mask], eta_pred[mask]),
            "late": evaluate_late(y_late[mask], late_prob[mask], threshold),
        }
    return report


def train_and_select_models(
    splits: Dict[str, pd.DataFrame],
    geo_lookup: Dict[str, Tuple[float, float]],
    data_metadata: Dict[str, Any],
    settings: Settings | None = None,
    promote_to_champion: bool = False,
    log_to_mlflow: bool = True,
) -> Tuple[DeliveryModelBundle, Dict[str, Any]]:
    """Train baselines + ML candidates, lock threshold on val, evaluate once on test, and log to MLflow."""
    cfg = settings or get_settings()
    cfg.ensure_dirs()

    train_df = splits["train"]
    val_df = splits["val"]
    test_df = splits["test"]

    X_train = ensure_feature_columns(train_df)
    y_train_eta = train_df["eta_days"].to_numpy(dtype=float)
    y_train_late = train_df["is_late"].to_numpy(dtype=int)

    X_val = ensure_feature_columns(val_df)
    y_val_eta = val_df["eta_days"].to_numpy(dtype=float)
    y_val_late = val_df["is_late"].to_numpy(dtype=int)

    # --- 1. ETA candidates ---
    promised_baseline = PromisedDateBaseline().fit(X_train, y_train_eta)
    global_baseline = GlobalMedianBaseline().fit(X_train, y_train_eta)
    route_baseline = RouteMedianETABaseline(min_samples=cfg.route_min_samples).fit(X_train, y_train_eta)

    ridge_eta = Pipeline(
        steps=[("prep", _make_linear_preprocessor()), ("model", Ridge(alpha=10.0))]
    ).fit(X_train, y_train_eta)

    if HAS_CATBOOST:
        gbm_eta_name = "CatBoostRegressor"
        gbm_eta = CatBoostRegressor(
            loss_function="MAE",
            iterations=250,
            depth=6,
            learning_rate=0.06,
            random_seed=42,
            verbose=0,
            cat_features=CATEGORICAL_FEATURES,
        ).fit(X_train, y_train_eta)
    else:
        gbm_eta_name = "HistGradientBoostingRegressor"
        gbm_eta = Pipeline(
            steps=[
                ("prep", _make_tree_preprocessor()),
                ("model", HistGradientBoostingRegressor(loss="absolute_error", max_iter=150, random_state=42)),
            ]
        ).fit(X_train, y_train_eta)

    eta_candidates = {
        "OlistPromisedDate": promised_baseline,
        "GlobalMedian": global_baseline,
        "RouteMedian": route_baseline,
        "Ridge": ridge_eta,
        gbm_eta_name: gbm_eta,
    }
    eta_val_metrics = {
        name: evaluate_eta(y_val_eta, model.predict(X_val))
        for name, model in eta_candidates.items()
    }

    route_mae = eta_val_metrics["RouteMedian"]["mae"]
    ml_eta_names = ["Ridge", gbm_eta_name]
    best_ml_eta_name = min(ml_eta_names, key=lambda n: eta_val_metrics[n]["mae"])
    best_ml_eta_mae = eta_val_metrics[best_ml_eta_name]["mae"]

    # README Section 4 rule: beat route median by >= 5% MAE reduction, else serve baseline
    eta_improvement = (route_mae - best_ml_eta_mae) / max(route_mae, 1e-9)
    if eta_improvement >= cfg.eta_improvement_threshold:
        chosen_eta_name = best_ml_eta_name
        chosen_eta_model = eta_candidates[best_ml_eta_name]
        eta_decision = f"Selected {best_ml_eta_name} (MAE improvement {eta_improvement:.2%} >= {cfg.eta_improvement_threshold:.0%})"
    else:
        chosen_eta_name = "RouteMedian"
        chosen_eta_model = route_baseline
        eta_decision = f"Kept RouteMedian baseline (best ML {best_ml_eta_name} improvement {eta_improvement:.2%} < {cfg.eta_improvement_threshold:.0%})"

    # --- 2. Late delivery candidates ---
    route_late_baseline = RouteLateRateBaseline(min_samples=cfg.route_min_samples).fit(X_train, y_train_late)
    logreg_late = Pipeline(
        steps=[
            ("prep", _make_linear_preprocessor()),
            ("model", LogisticRegression(max_iter=500, class_weight="balanced", C=1.0)),
        ]
    ).fit(X_train, y_train_late)

    if HAS_CATBOOST:
        gbm_late_name = "CatBoostClassifier"
        gbm_late = CatBoostClassifier(
            iterations=250,
            depth=6,
            learning_rate=0.06,
            auto_class_weights="Balanced",
            random_seed=42,
            verbose=0,
            cat_features=CATEGORICAL_FEATURES,
        ).fit(X_train, y_train_late)
    else:
        gbm_late_name = "HistGradientBoostingClassifier"
        gbm_late = Pipeline(
            steps=[
                ("prep", _make_tree_preprocessor()),
                ("model", HistGradientBoostingClassifier(max_iter=150, random_state=42)),
            ]
        ).fit(X_train, y_train_late)

    late_candidates = {
        "RouteLateRate": route_late_baseline,
        "LogisticRegression": logreg_late,
        gbm_late_name: gbm_late,
    }
    late_thresholds: dict[str, float] = {}
    late_val_metrics: dict[str, dict[str, float]] = {}
    for name, model in late_candidates.items():
        probs = model.predict_proba(X_val)[:, 1]
        thr = select_threshold_for_budget(probs, budget_rate=cfg.alert_budget_rate)
        late_thresholds[name] = thr
        late_val_metrics[name] = evaluate_late_at_budget(y_val_late, probs, budget_rate=cfg.alert_budget_rate)

    baseline_caught = late_val_metrics["RouteLateRate"]["late_caught_tp"]
    ml_late_names = ["LogisticRegression", gbm_late_name]
    best_ml_late_name = max(
        ml_late_names,
        key=lambda n: (late_val_metrics[n]["late_caught_tp"], late_val_metrics[n]["ap"]),
    )
    if late_val_metrics[best_ml_late_name]["late_caught_tp"] > baseline_caught:
        chosen_late_name = best_ml_late_name
        chosen_late_model = late_candidates[best_ml_late_name]
        chosen_threshold = late_thresholds[best_ml_late_name]
        late_decision = (
            f"Selected {best_ml_late_name} (caught {late_val_metrics[best_ml_late_name]['late_caught_tp']} "
            f"> baseline {baseline_caught} at {cfg.alert_budget_rate:.0%} budget)"
        )
    else:
        chosen_late_name = "RouteLateRate"
        chosen_late_model = route_late_baseline
        chosen_threshold = late_thresholds["RouteLateRate"]
        late_decision = (
            f"Kept RouteLateRate baseline (best ML caught {late_val_metrics[best_ml_late_name]['late_caught_tp']} "
            f"<= baseline {baseline_caught})"
        )

    # Subgroup analysis on validation
    val_subgroups = evaluate_subgroups(
        val_df,
        chosen_eta_model.predict(X_val),
        chosen_late_model.predict_proba(X_val)[:, 1],
        chosen_threshold,
        route_baseline.route_counts_,
        min_samples=cfg.route_min_samples,
    )

    # One-time evaluation on held-out test set with locked threshold
    test_metrics: Dict[str, Any] = {}
    if len(test_df) > 0:
        X_test = ensure_feature_columns(test_df)
        y_test_eta = test_df["eta_days"].to_numpy(dtype=float)
        y_test_late = test_df["is_late"].to_numpy(dtype=int)
        test_eta_pred = chosen_eta_model.predict(X_test)
        test_late_prob = chosen_late_model.predict_proba(X_test)[:, 1]
        test_metrics = {
            "eta": evaluate_eta(y_test_eta, test_eta_pred),
            "late": evaluate_late(y_test_late, test_late_prob, chosen_threshold),
            "subgroups": evaluate_subgroups(
                test_df,
                test_eta_pred,
                test_late_prob,
                chosen_threshold,
                route_baseline.route_counts_,
                min_samples=cfg.route_min_samples,
            ),
        }

    git_commit = get_git_commit()
    dvc_version = get_dvc_version(Path(data_metadata.get("source_dir", cfg.data_raw_dir)))

    summary: Dict[str, Any] = {
        "git_commit": git_commit,
        "dvc_version": dvc_version,
        "split_counts": {k: int(len(v)) for k, v in splits.items()},
        "eta_val_metrics": eta_val_metrics,
        "late_val_metrics": late_val_metrics,
        "chosen_eta_model": chosen_eta_name,
        "eta_decision": eta_decision,
        "chosen_late_model": chosen_late_name,
        "late_decision": late_decision,
        "alert_threshold": chosen_threshold,
        "val_subgroups": val_subgroups,
        "test_metrics": test_metrics,
        "data_metadata": data_metadata,
    }

    bundle = DeliveryModelBundle(
        eta_model=chosen_eta_model,
        late_model=chosen_late_model,
        alert_threshold=chosen_threshold,
        geo_lookup=geo_lookup,
        metadata={
            "model_version": f"local-{git_commit}",
            "eta_model_name": chosen_eta_name,
            "late_model_name": chosen_late_name,
            "git_commit": git_commit,
            "dvc_version": dvc_version,
            "train_period": f"{cfg.train_start}..{cfg.train_end}",
            "val_period": f"{cfg.val_start}..{cfg.val_end}",
            "test_period": f"{cfg.test_start}..{cfg.test_end}",
            "eta_decision": eta_decision,
            "late_decision": late_decision,
            "mlflow_run_id": None,
        },
    )

    if log_to_mlflow and HAS_MLFLOW:
        run_id, reg_version = _log_and_register_mlflow(
            bundle=bundle,
            summary=summary,
            cfg=cfg,
            promote_to_champion=promote_to_champion,
        )
        bundle.metadata["mlflow_run_id"] = run_id
        bundle.metadata["model_version"] = f"v{reg_version}"
        summary["mlflow_run_id"] = run_id
        summary["registered_model_version"] = reg_version

    # Save local champion bundle for fast serving/offline fallback
    bundle.save(cfg.local_bundle_path)
    (cfg.artifacts_dir / "training_summary.json").write_text(
        json.dumps(summary, indent=2, default=str), encoding="utf-8"
    )
    # Save reference dataset for Evidently drift monitoring
    train_df[ensure_feature_columns(train_df).columns].assign(
        eta_days=chosen_eta_model.predict(X_train),
        late_probability=chosen_late_model.predict_proba(X_train)[:, 1],
    ).to_parquet(cfg.artifacts_dir / "reference_data.parquet", index=False)

    return bundle, summary


def _log_and_register_mlflow(
    bundle: DeliveryModelBundle,
    summary: Dict[str, Any],
    cfg: Settings,
    promote_to_champion: bool,
) -> Tuple[str, str]:
    mlflow.set_tracking_uri(cfg.mlflow_tracking_uri)
    mlflow.set_experiment(cfg.mlflow_experiment_name)

    with mlflow.start_run(run_name=f"train-{summary['git_commit']}") as run:
        run_id = run.info.run_id
        mlflow.set_tags(
            {
                "git_commit": summary["git_commit"],
                "dvc_version": summary["dvc_version"],
                "eta_decision": summary["eta_decision"],
                "late_decision": summary["late_decision"],
            }
        )
        mlflow.log_params(
            {
                "chosen_eta_model": summary["chosen_eta_model"],
                "chosen_late_model": summary["chosen_late_model"],
                "alert_threshold": round(float(summary["alert_threshold"]), 6),
                "route_min_samples": cfg.route_min_samples,
                "alert_budget_rate": cfg.alert_budget_rate,
                "train_rows": summary["split_counts"]["train"],
                "val_rows": summary["split_counts"]["val"],
                "test_rows": summary["split_counts"]["test"],
            }
        )

        # Log validation metrics
        for name, m in summary["eta_val_metrics"].items():
            mlflow.log_metric(f"val_eta_mae_{name}", m["mae"])
            mlflow.log_metric(f"val_eta_p90_{name}", m["p90_abs_error"])
        for name, m in summary["late_val_metrics"].items():
            mlflow.log_metric(f"val_late_ap_{name}", m["ap"])
            mlflow.log_metric(f"val_late_precision_{name}", m["precision"])
            mlflow.log_metric(f"val_late_recall_{name}", m["recall"])
            mlflow.log_metric(f"val_late_caught_{name}", m["late_caught_tp"])

        # Log test metrics
        if summary.get("test_metrics"):
            mlflow.log_metric("test_eta_mae", summary["test_metrics"]["eta"]["mae"])
            mlflow.log_metric("test_eta_p90", summary["test_metrics"]["eta"]["p90_abs_error"])
            mlflow.log_metric("test_late_ap", summary["test_metrics"]["late"]["ap"])
            mlflow.log_metric("test_late_precision", summary["test_metrics"]["late"]["precision"])
            mlflow.log_metric("test_late_recall", summary["test_metrics"]["late"]["recall"])

        # Save bundle artifact & summary JSON
        bundle.metadata["mlflow_run_id"] = run_id
        tmp_bundle = cfg.artifacts_dir / f"bundle_{run_id}.joblib"
        joblib.dump(bundle, tmp_bundle)
        mlflow.log_artifact(str(tmp_bundle), artifact_path="bundle")

        tmp_summary = cfg.artifacts_dir / f"summary_{run_id}.json"
        tmp_summary.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
        mlflow.log_artifact(str(tmp_summary), artifact_path="reports")

        client = MlflowClient(tracking_uri=cfg.mlflow_tracking_uri)
        try:
            client.get_registered_model(cfg.registered_model_name)
        except Exception:
            client.create_registered_model(cfg.registered_model_name)

        mv = client.create_model_version(
            name=cfg.registered_model_name,
            source=f"runs:/{run_id}/bundle",
            run_id=run_id,
            description=f"{summary['eta_decision']} | {summary['late_decision']}",
        )
        version = str(mv.version)
        client.set_registered_model_alias(cfg.registered_model_name, "candidate", version)

        # Promote automatically if requested OR if no champion alias exists yet
        has_champion = False
        try:
            client.get_model_version_by_alias(cfg.registered_model_name, "champion")
            has_champion = True
        except Exception:
            has_champion = False

        if promote_to_champion or not has_champion:
            client.set_registered_model_alias(cfg.registered_model_name, "champion", version)

        return run_id, version
