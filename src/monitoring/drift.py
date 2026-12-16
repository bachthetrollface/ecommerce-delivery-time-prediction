"""Evidently AI drift report generator and retraining trigger evaluation (README Section 6.2 & 6.4)."""

from __future__ import annotations

import argparse
import html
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


def _build_fallback_drift_html(
    ref_count: int,
    cur_count: int,
    details: Dict[str, Dict[str, Any]],
    drifted_count: int,
    dataset_drift: bool,
) -> str:
    """Render a light-themed HTML drift report matching the Streamlit UI style."""
    row_parts: List[str] = []
    for col, info in details.items():
        p_val_str = f"{info['p_value']:.6f}" if "p_value" in info else "&mdash;"
        badge_cls = "badge-drift" if info["drifted"] else "badge-ok"
        status_text = "DRIFT" if info["drifted"] else "OK"
        row_parts.append(
            "<tr>"
            f"<td><code>{html.escape(str(col))}</code></td>"
            f"<td>{html.escape(str(info['test']))}</td>"
            f'<td class="num">{info["stat"]:.4f}</td>'
            f'<td class="num">{p_val_str}</td>'
            f'<td><span class="badge {badge_cls}">{status_text}</span></td>'
            "</tr>"
        )
    rows_html = "".join(row_parts)
    drift_badge_cls = "badge-drift" if dataset_drift else "badge-ok"
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Data &amp; Prediction Drift Report</title>
<style>
  :root {{
    color-scheme: light;
    --bg: #ffffff;
    --surface: #f8f9fb;
    --header-bg: #f0f2f6;
    --border: #e6eaf1;
    --text: #31333f;
    --muted: #555867;
    --drift-bg: #fef2f2;
    --drift-text: #b91c1c;
    --drift-border: #fecaca;
    --ok-bg: #ecfdf5;
    --ok-text: #047857;
    --ok-border: #a7f3d0;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    padding: 4px 2px 16px 2px;
    background: var(--bg);
    color: var(--text);
    font-family: "Source Sans Pro", -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
    font-size: 14px;
    line-height: 1.5;
  }}
  h2 {{
    margin: 0 0 14px 0;
    font-size: 1.5rem;
    font-weight: 600;
    color: var(--text);
    letter-spacing: -0.01em;
  }}
  .metrics-grid {{
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 12px;
    margin-bottom: 16px;
  }}
  @media (max-width: 640px) {{
    .metrics-grid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
  }}
  .metric-card {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 12px 14px;
  }}
  .metric-label {{
    font-size: 0.8125rem;
    color: var(--muted);
    margin-bottom: 4px;
  }}
  .metric-value {{
    font-size: 1.5rem;
    font-weight: 600;
    color: var(--text);
    line-height: 1.2;
  }}
  .table-wrap {{
    border: 1px solid var(--border);
    border-radius: 8px;
    overflow: hidden;
    background: var(--bg);
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    text-align: left;
  }}
  th {{
    background: var(--header-bg);
    color: var(--muted);
    font-size: 0.8125rem;
    font-weight: 600;
    padding: 10px 14px;
    border-bottom: 1px solid var(--border);
  }}
  td {{
    padding: 10px 14px;
    color: var(--text);
    border-bottom: 1px solid #eef1f6;
    vertical-align: middle;
  }}
  tr:last-child td {{ border-bottom: none; }}
  tbody tr:hover td {{ background: var(--surface); }}
  td.num {{ font-variant-numeric: tabular-nums; }}
  code {{
    font-family: "Source Code Pro", ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    font-size: 0.85em;
    background: var(--header-bg);
    padding: 2px 6px;
    border-radius: 4px;
    color: var(--text);
  }}
  .badge {{
    display: inline-block;
    font-size: 0.75rem;
    font-weight: 600;
    padding: 2px 10px;
    border-radius: 999px;
    border: 1px solid transparent;
  }}
  .badge-drift {{
    background: var(--drift-bg);
    color: var(--drift-text);
    border-color: var(--drift-border);
  }}
  .badge-ok {{
    background: var(--ok-bg);
    color: var(--ok-text);
    border-color: var(--ok-border);
  }}
</style>
</head>
<body data-report-kind="fallback">
  <h2>Data &amp; Prediction Drift Report</h2>
  <div class="metrics-grid">
    <div class="metric-card">
      <div class="metric-label">Reference rows</div>
      <div class="metric-value">{ref_count}</div>
    </div>
    <div class="metric-card">
      <div class="metric-label">Current rows</div>
      <div class="metric-value">{cur_count}</div>
    </div>
    <div class="metric-card">
      <div class="metric-label">Drifted columns</div>
      <div class="metric-value">{drifted_count} / {len(details)}</div>
    </div>
    <div class="metric-card">
      <div class="metric-label">Dataset Drift</div>
      <div class="metric-value"><span class="badge {drift_badge_cls}" style="font-size: 0.95rem; padding: 4px 12px;">{dataset_drift}</span></div>
    </div>
  </div>
  <div class="table-wrap">
    <table>
      <thead>
        <tr><th>Column</th><th>Test</th><th>Statistic</th><th>p-value</th><th>Status</th></tr>
      </thead>
      <tbody>
        {rows_html}
      </tbody>
    </table>
  </div>
</body>
</html>"""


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
        html_content = _build_fallback_drift_html(
            ref_count=len(ref_df),
            cur_count=len(cur_df),
            details=details,
            drifted_count=len(drifted_cols),
            dataset_drift=dataset_drift,
        )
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
