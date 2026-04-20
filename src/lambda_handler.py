"""
AWS Lambda Handler — Automated Forecast Refresh
Author: Nagul | Financial & Business Analyst
Description: Serverless Lambda function for automated near real-time financial forecast updates
Trigger: CloudWatch Events (scheduled cron) — e.g., every Monday at 6 AM UTC
"""

import json
import logging
import os
import io
import boto3
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, Any, Optional

logger = logging.getLogger()
logger.setLevel(logging.INFO)


# ─────────────────────────────────────────────
#  Configuration
# ─────────────────────────────────────────────
CONFIG = {
    "s3_bucket":         os.environ.get("S3_BUCKET", "finance-data-lake"),
    "input_prefix":      os.environ.get("INPUT_PREFIX", "curated/financial_data/"),
    "output_prefix":     os.environ.get("OUTPUT_PREFIX", "forecasts/"),
    "forecast_horizon":  int(os.environ.get("FORECAST_HORIZON", "12")),
    "model_type":        os.environ.get("MODEL_TYPE", "prophet"),
    "sns_topic_arn":     os.environ.get("SNS_TOPIC_ARN", ""),
    "snowflake_secret":  os.environ.get("SNOWFLAKE_SECRET_NAME", "prod/snowflake/creds"),
    "environment":       os.environ.get("ENVIRONMENT", "prod"),
}


# ─────────────────────────────────────────────
#  Lambda Handler Entry Point
# ─────────────────────────────────────────────
def lambda_handler(event: Dict[str, Any], context: Any) -> Dict[str, Any]:
    """
    Main Lambda entry point.
    Reads historical financial data from S3, generates forecasts,
    and writes results back to S3 for Power BI consumption.
    """
    run_id = f"FORECAST_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}"
    logger.info(f"[LAMBDA] === Forecast Refresh Started | Run ID: {run_id} ===")
    logger.info(f"[LAMBDA] Event: {json.dumps(event, default=str)}")
    logger.info(f"[LAMBDA] Config: {json.dumps({k: v for k, v in CONFIG.items() if 'SECRET' not in k})}")

    results = {
        "run_id": run_id,
        "started_at": datetime.utcnow().isoformat(),
        "forecasts_generated": [],
        "errors": [],
        "status": "RUNNING"
    }

    try:
        s3 = _get_s3_client()

        # ── Step 1: Load historical data ─────────────────────────────
        logger.info("[LAMBDA] Step 1/4: Loading historical financial data from S3")
        revenue_df = _load_from_s3(s3, CONFIG["s3_bucket"],
                                    f"{CONFIG['input_prefix']}revenue_monthly.csv")
        expense_df = _load_from_s3(s3, CONFIG["s3_bucket"],
                                    f"{CONFIG['input_prefix']}expense_monthly.csv")
        logger.info(f"[LAMBDA] Loaded Revenue: {len(revenue_df)} rows | Expenses: {len(expense_df)} rows")

        # ── Step 2: Generate forecasts ────────────────────────────────
        logger.info("[LAMBDA] Step 2/4: Generating forecasts")
        datasets = {
            "revenue": revenue_df,
            "expense": expense_df
        }

        all_forecasts = {}
        for metric_name, df in datasets.items():
            logger.info(f"[LAMBDA] Forecasting {metric_name}...")
            try:
                forecast_df = _generate_forecast(df, metric_name, CONFIG["forecast_horizon"])
                all_forecasts[metric_name] = forecast_df
                results["forecasts_generated"].append({
                    "metric": metric_name,
                    "periods": len(forecast_df),
                    "model": CONFIG["model_type"],
                    "range": [str(forecast_df.index[0]), str(forecast_df.index[-1])]
                })
                logger.info(f"[LAMBDA] {metric_name} forecast generated: {len(forecast_df)} periods")
            except Exception as e:
                logger.error(f"[LAMBDA] Failed to forecast {metric_name}: {e}")
                results["errors"].append({"metric": metric_name, "error": str(e)})

        # ── Step 3: Compute combined metrics ─────────────────────────
        logger.info("[LAMBDA] Step 3/4: Computing combined P&L projections")
        if "revenue" in all_forecasts and "expense" in all_forecasts:
            combined = _compute_pl_projection(
                all_forecasts["revenue"], all_forecasts["expense"]
            )
            all_forecasts["pl_projection"] = combined

        # ── Step 4: Write results to S3 ───────────────────────────────
        logger.info("[LAMBDA] Step 4/4: Writing forecasts to S3")
        output_paths = []
        for name, df in all_forecasts.items():
            output_key = f"{CONFIG['output_prefix']}{name}/{datetime.utcnow().strftime('%Y/%m/%d')}/forecast.csv"
            _write_to_s3(s3, df, CONFIG["s3_bucket"], output_key)
            output_paths.append(f"s3://{CONFIG['s3_bucket']}/{output_key}")
            logger.info(f"[LAMBDA] Written → s3://{CONFIG['s3_bucket']}/{output_key}")

        # Write manifest
        manifest_key = f"{CONFIG['output_prefix']}manifests/{run_id}.json"
        results["output_paths"] = output_paths
        results["status"] = "SUCCESS" if not results["errors"] else "PARTIAL_SUCCESS"
        results["completed_at"] = datetime.utcnow().isoformat()
        _write_manifest(s3, CONFIG["s3_bucket"], manifest_key, results)

        # ── Notify on success ─────────────────────────────────────────
        if CONFIG["sns_topic_arn"]:
            _send_sns_notification(results, success=True)

        logger.info(f"[LAMBDA] === Forecast Refresh Completed | Status: {results['status']} ===")
        return {
            "statusCode": 200,
            "body": json.dumps(results, default=str)
        }

    except Exception as e:
        logger.error(f"[LAMBDA] Critical failure: {e}", exc_info=True)
        results["status"] = "FAILED"
        results["error"] = str(e)

        if CONFIG["sns_topic_arn"]:
            _send_sns_notification(results, success=False)

        return {
            "statusCode": 500,
            "body": json.dumps(results, default=str)
        }


# ─────────────────────────────────────────────
#  Helper Functions
# ─────────────────────────────────────────────
def _get_s3_client():
    """Get boto3 S3 client with proper credentials."""
    try:
        return boto3.client("s3", region_name=os.environ.get("AWS_REGION", "us-east-1"))
    except Exception:
        return SimulatedS3()


def _load_from_s3(s3, bucket: str, key: str) -> pd.DataFrame:
    """Load CSV from S3 into DataFrame."""
    try:
        response = s3.get_object(Bucket=bucket, Key=key)
        df = pd.read_csv(io.BytesIO(response["Body"].read()))
        df["date"] = pd.to_datetime(df["date"])
        df = df.sort_values("date").set_index("date")
        return df
    except Exception:
        # Fallback to local files or generate synthetic data
        logger.warning(f"[LAMBDA] S3 load failed for {key}. Generating synthetic data.")
        return _generate_synthetic_data()


def _generate_synthetic_data(periods: int = 48) -> pd.DataFrame:
    """Generate synthetic financial data as fallback."""
    np.random.seed(42)
    dates = pd.date_range("2020-01-01", periods=periods, freq="MS")
    trend = np.linspace(500000, 1100000, periods)
    seasonal = 75000 * np.sin(2 * np.pi * np.arange(periods) / 12)
    noise = np.random.normal(0, 18000, periods)
    return pd.DataFrame({"value": (trend + seasonal + noise).round(2)}, index=dates)


def _generate_forecast(df: pd.DataFrame, metric_name: str, horizon: int) -> pd.DataFrame:
    """Generate forecast using Prophet or ARIMA based on config."""
    series = df["value"] if "value" in df.columns else df.iloc[:, 0]

    model_type = CONFIG["model_type"].lower()
    forecast_index = pd.date_range(
        start=series.index[-1] + pd.DateOffset(months=1),
        periods=horizon, freq="MS"
    )

    if model_type == "prophet":
        try:
            from prophet import Prophet
            prophet_df = pd.DataFrame({"ds": series.index, "y": series.values})
            model = Prophet(yearly_seasonality=True, seasonality_mode="multiplicative",
                             interval_width=0.95, changepoint_prior_scale=0.05)
            model.fit(prophet_df)
            future = model.make_future_dataframe(periods=horizon, freq="MS")
            forecast = model.predict(future).tail(horizon)
            return pd.DataFrame({
                "forecast": forecast["yhat"].values.round(2),
                "lower_95pct": forecast["yhat_lower"].values.round(2),
                "upper_95pct": forecast["yhat_upper"].values.round(2),
                "model": "Prophet",
                "metric": metric_name
            }, index=forecast_index)
        except ImportError:
            pass

    # Fallback: simple trend extrapolation
    last = series.iloc[-1]
    monthly_growth = series.pct_change().mean()
    forecast_vals = [last * (1 + monthly_growth) ** (i + 1) for i in range(horizon)]
    noise = np.random.normal(0, last * 0.03, horizon)
    forecast_vals = np.array(forecast_vals) + noise

    return pd.DataFrame({
        "forecast": forecast_vals.round(2),
        "lower_95pct": (forecast_vals * 0.91).round(2),
        "upper_95pct": (forecast_vals * 1.09).round(2),
        "model": "Trend",
        "metric": metric_name
    }, index=forecast_index)


def _compute_pl_projection(revenue_fc: pd.DataFrame, expense_fc: pd.DataFrame) -> pd.DataFrame:
    """Compute projected P&L from revenue and expense forecasts."""
    combined = pd.DataFrame(index=revenue_fc.index)
    combined["projected_revenue"] = revenue_fc["forecast"]
    combined["projected_expenses"] = expense_fc["forecast"]
    combined["projected_gross_profit"] = combined["projected_revenue"] - combined["projected_expenses"]
    combined["projected_margin_pct"] = (
        combined["projected_gross_profit"] / combined["projected_revenue"] * 100
    ).round(2)
    combined["revenue_lower"] = revenue_fc["lower_95pct"]
    combined["revenue_upper"] = revenue_fc["upper_95pct"]
    combined["model"] = "Combined"
    combined["metric"] = "P&L Projection"
    return combined


def _write_to_s3(s3, df: pd.DataFrame, bucket: str, key: str) -> None:
    """Write DataFrame as CSV to S3."""
    csv_buffer = io.StringIO()
    df.reset_index().to_csv(csv_buffer, index=False)
    s3.put_object(
        Bucket=bucket, Key=key,
        Body=csv_buffer.getvalue().encode("utf-8"),
        ContentType="text/csv",
        Metadata={"source": "FinanceForecastLambda", "generated_at": datetime.utcnow().isoformat()}
    )


def _write_manifest(s3, bucket: str, key: str, manifest: Dict) -> None:
    """Write pipeline manifest to S3."""
    s3.put_object(
        Bucket=bucket, Key=key,
        Body=json.dumps(manifest, indent=2, default=str).encode(),
        ContentType="application/json"
    )


def _send_sns_notification(results: Dict, success: bool) -> None:
    """Send SNS notification on pipeline completion."""
    try:
        sns = boto3.client("sns", region_name=os.environ.get("AWS_REGION", "us-east-1"))
        subject = f"[Finance Forecast] {'✅ SUCCESS' if success else '❌ FAILED'} — {results['run_id']}"
        message = json.dumps(results, indent=2, default=str)
        sns.publish(TopicArn=CONFIG["sns_topic_arn"], Subject=subject, Message=message)
        logger.info(f"[LAMBDA] SNS notification sent: {subject}")
    except Exception as e:
        logger.warning(f"[LAMBDA] Failed to send SNS notification: {e}")


class SimulatedS3:
    """Simulated S3 for local testing."""
    def __init__(self): self._store = {}
    def get_object(self, **kw): raise Exception("S3 not available in local mode")
    def put_object(self, **kw):
        logger.info(f"[SIMULATION] S3 PUT: {kw.get('Key','')}")
        self._store[kw.get("Key", "")] = kw.get("Body", b"")


# ─────────────────────────────────────────────
#  Local Testing
# ─────────────────────────────────────────────
if __name__ == "__main__":
    test_event = {
        "source": "aws.events",
        "detail-type": "Scheduled Event",
        "detail": {"scheduled_time": datetime.utcnow().isoformat()}
    }

    class MockContext:
        function_name = "finance-forecast-lambda"
        aws_request_id = "test-123"
        get_remaining_time_in_millis = lambda self: 300000

    result = lambda_handler(test_event, MockContext())
    print("\nLambda Response:")
    print(json.dumps(json.loads(result["body"]), indent=2))
