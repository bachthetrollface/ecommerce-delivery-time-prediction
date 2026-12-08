"""Evidently AI drift report generator and retraining trigger evaluation (README Section 6.2 & 6.4)."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
from scipy.stats import ks_2samp

from src.config import Settings, get_settings
from src.serving.storage import PredictionStore

MONITORED_COLUMNS: List[str] = [
    "customer_state",
    "max_distance_km",
    "promised_days",
    "eta_days",
    "late_probability",
]


def _run_evidently_report(
    ref_df: pd.DataFrame,
    cur_df: pd.DataFrame,
    html_path: Path,
) -> Dict[str, Any]:
    """Generate Evidently DataDriftPreset HTML report with fallback for version differences."""
    try:
        from evidently.metric_preset import DataDriftPreset
        from evidently.report import Report

        report = Report(metrics=[DataDriftPreset()])
        report.run(reference_data=ref_df, current_data=cur_df)
        report.save_html(str(html_path))
        result_dict = report.as_dict()
        drift_metric = result_dict["metrics"][0]["result"]
        return {
            "engine": "evidently",
            "dataset_drift": bool(drift_metric.get("dataset_drift", False)),
            "share_of_drifted_columns": float(drift_metric.get("share_of_drifted_columns", 0.0)),
            "number_of_drifted_columns": int(drift_metric.get("number_of_drifted_columns", 0)),
        }
    except Exception:
        # Clean statistical fallback (KS test for numeric, TVD for categorical) + HTML summary
        drifted_cols = []
        details = {}
        for col in MONITORED_COLUMNS:
            if col not in ref_df.columns or col not in cur_df.columns:
                continue
            if pd.api.types.is_numeric_dtype(ref_df[col]):
                r_vals = ref_df[col].dropna().to_numpy(dtype=float)
                c_vals = cur_df[col].dropna().to_numpy(dtype=float)
                if len(r_vals) > 0 and len(c_vals) > 0:
                    stat, pval = ks_2samp(r_vals, c_vals)
                    is_drifted = bool(pval < 0.05)
                    details[col] = {"test": "ks_2samp", "stat": round(float(stat), 4), "p_value": round(float(pval), 6), "drifted": is_drifted}
                    if is_drifted:
                        drifted_cols.append(col)
            else:
                r_dist = ref_df[col].astype(str).value_counts(normalize=True)
                c_dist = cur_df[col].astype(str).value_counts(normalize=True)
                all_cats = set(r_dist.index) | set(c_dist.index)
                tvd = 0.5 * sum(abs(r_dist.get(k, 0.0) - c_dist.get(k, 0.0)) for k in all_cats)
                is_drifted = bool(tvd > 0.15)
                details[col] = {"test": "total_variation_distance", "stat": round(float(tvd), 4), "drifted": is_drifted}
                if is_drifted:
                    drifted_cols.append(col)

        share = len(drifted_cols) / max(len(details), 1)
        dataset_drift = share >= 0.5
        rows_html = "".join(
            f"<tr><td>{k}</td><td>{v['test']}</td><td>{v['stat']}</td><td>{'DRIFT' if v['drifted'] else 'OK'}</td></tr>"
            for k, v in details.items()
        )
        html_content = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>Delivery Drift Report</title></head>
<body style="font-family: sans-serif; padding: 20px;">
<h2>Data & Prediction Drift Report</h2>
<p>Reference rows: {len(ref_df)} | Current rows: {len(cur_df)} | Dataset Drift: <b>{dataset_drift}</b></p>
<table border="1" cellpadding="6" cellspacing="0">
<tr><th>Column</th><th>Test</th><th>Statistic</th><th>Status</th></tr>
{rows_html}
</table>
</body></html>"""
        html_path.write_text(html_content, encoding="utf-8")
        return {
            "engine": "scipy-fallback",
            "dataset_drift": dataset_drift,
            "share_of_drifted_columns": round(share, 4),
            "number_of_drifted_columns": len(drifted_cols),
            "column_details": details,
        }


def run_drift_and_performance_check(
    settings: Settings | None = None,
    min_window_samples: int = 30,
    mae_degradation_threshold: float = 6.5,
) -> Dict[str, Any]:
    """Evaluate input/prediction drift and check if two labeled weekly windows show degraded MAE."""
    cfg = settings or get_settings()
    cfg.ensure_dirs()

    ref_path = cfg.artifacts_dir / "reference_data.parquet"
    if not ref_path.exists():
        raise FileNotFoundError(f"Reference dataset not found at {ref_path}. Run training first.")

    ref_df = pd.read_parquet(ref_path)
    store = PredictionStore(cfg.sqlite_db_path)
    cur_full = store.load_joined_dataframe()

    if len(cur_full) < min_window_samples:
        summary = {
            "checked_at": datetime.now(timezone.utc).isoformat(),
            "status": "insufficient_samples",
            "current_samples": int(len(cur_full)),
            "min_window_samples": min_window_samples,
            "retrain_recommended": False,
            "reason": "Too few orders in current window; deferring to next period.",
        }
        (cfg.reports_dir / "drift_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return summary

    # Check data pipeline health first (README Section 6.4: check missing geo rate before retraining)
    missing_geo_rate = float(cur_full["missing_geo_flag"].mean())
    ref_missing_geo_rate = float(ref_df["missing_geo_flag"].mean()) if "missing_geo_flag" in ref_df.columns else 0.0
    geo_pipeline_alert = (missing_geo_rate - ref_missing_geo_rate) > 0.20

    html_path = cfg.reports_dir / "evidently_drift_report.html"
    drift_res = _run_evidently_report(
        ref_df[MONITORED_COLUMNS].copy(),
        cur_full[MONITORED_COLUMNS].copy(),
        html_path=html_path,
    )

    weekly = store.compute_weekly_metrics()
    qualified_weeks = [w for w in weekly if w["labeled_count"] >= 10 and w["mae"] is not None]
    degraded_weeks = [w for w in qualified_weeks if w["mae"] > mae_degradation_threshold]

    retrain_recommended = (not geo_pipeline_alert) and (len(degraded_weeks) >= 2)
    if geo_pipeline_alert:
        reason = "Data pipeline alert: missing_geo_flag spiked; inspect zip lookup table before retraining."
    elif retrain_recommended:
        reason = f"MAE exceeded {mae_degradation_threshold} days across {len(degraded_weeks)} labeled windows; retrain recommended."
    else:
        reason = "No retraining triggered yet (either drift only or < 2 degraded labeled windows)."

    summary = {
        "checked_at": datetime.now(timezone.utc).isoformat(),
        "status": "completed",
        "reference_samples": int(len(ref_df)),
        "current_samples": int(len(cur_full)),
        "missing_geo_rate": round(missing_geo_rate, 4),
        "geo_pipeline_alert": geo_pipeline_alert,
        "drift": drift_res,
        "html_report": str(html_path),
        "weekly_metrics": weekly,
        "retrain_recommended": retrain_recommended,
        "reason": reason,
    }
    (cfg.reports_dir / "drift_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Evidently drift and weekly performance check.")
    parser.add_argument("--min-samples", type=int, default=30)
    parser.add_argument("--mae-threshold", type=float, default=6.5)
    args = parser.parse_args()

    res = run_drift_and_performance_check(
        min_window_samples=args.min_samples,
        mae_degradation_threshold=args.mae_threshold,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
