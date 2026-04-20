"""
ARIMA Financial Forecasting Model
Author: Nagul | Financial & Business Analyst
Description: Auto-optimized ARIMA/SARIMA model for revenue and expense forecasting
"""

import logging
import warnings
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from itertools import product
from typing import Tuple, Dict, List, Optional
from pathlib import Path
from datetime import datetime

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("ARIMAForecaster")


class ARIMAForecaster:
    """
    Auto-tuned ARIMA/SARIMA forecasting for financial time series.
    Includes grid search for optimal (p, d, q) parameters.
    """

    def __init__(self, metric_name: str = "Revenue"):
        self.metric_name = metric_name
        self.model = None
        self.best_params: Dict = {}
        self.train_data: Optional[pd.Series] = None
        self.test_data: Optional[pd.Series] = None
        self.forecast_df: Optional[pd.DataFrame] = None

    def grid_search(self, series: pd.Series,
                    p_range: range = range(0, 3),
                    d_range: range = range(0, 2),
                    q_range: range = range(0, 3),
                    seasonal: bool = True) -> Dict:
        """
        Grid search for optimal ARIMA parameters using AIC criterion.
        Returns best (p, d, q) parameters.
        """
        logger.info(f"[ARIMA] Starting grid search for {self.metric_name}...")
        try:
            from statsmodels.tsa.arima.model import ARIMA
            from statsmodels.tsa.statespace.sarimax import SARIMAX
        except ImportError:
            logger.warning("[ARIMA] statsmodels not installed. Using default params (1,1,1)")
            return {"order": (1, 1, 1), "aic": None, "seasonal_order": (1, 1, 1, 12)}

        best_aic = np.inf
        best_order = (1, 1, 1)
        best_seasonal_order = None
        results_log = []

        param_combinations = list(product(p_range, d_range, q_range))
        logger.info(f"[ARIMA] Testing {len(param_combinations)} parameter combinations...")

        for (p, d, q) in param_combinations:
            try:
                if seasonal:
                    model = SARIMAX(series, order=(p, d, q),
                                    seasonal_order=(1, 1, 1, 12),
                                    enforce_stationarity=False,
                                    enforce_invertibility=False)
                    result = model.fit(disp=False)
                    seasonal_order = (1, 1, 1, 12)
                else:
                    model = ARIMA(series, order=(p, d, q))
                    result = model.fit()
                    seasonal_order = None

                aic = result.aic
                results_log.append({"order": (p, d, q), "aic": round(aic, 2)})

                if aic < best_aic:
                    best_aic = aic
                    best_order = (p, d, q)
                    best_seasonal_order = seasonal_order

            except Exception:
                continue

        # Sort results and show top 5
        results_log.sort(key=lambda x: x["aic"])
        logger.info(f"[ARIMA] Top 5 models by AIC:")
        for r in results_log[:5]:
            logger.info(f"  ARIMA{r['order']} AIC={r['aic']}")

        self.best_params = {
            "order": best_order,
            "aic": round(best_aic, 2),
            "seasonal_order": best_seasonal_order
        }
        logger.info(f"[ARIMA] Best model: ARIMA{best_order} (AIC={best_aic:.2f})")
        return self.best_params

    def fit(self, train: pd.Series, auto_tune: bool = True) -> "ARIMAForecaster":
        """Fit ARIMA model on training data."""
        self.train_data = train
        logger.info(f"[ARIMA] Fitting model on {len(train)} training observations")

        if auto_tune:
            self.grid_search(train)
        else:
            self.best_params = {"order": (1, 1, 1), "seasonal_order": (1, 1, 1, 12)}

        try:
            from statsmodels.tsa.statespace.sarimax import SARIMAX
            self.model = SARIMAX(
                train,
                order=self.best_params["order"],
                seasonal_order=self.best_params.get("seasonal_order", (0, 0, 0, 0)),
                enforce_stationarity=False,
                enforce_invertibility=False
            ).fit(disp=False)
            logger.info(f"[ARIMA] Model fitted: SARIMA{self.best_params['order']}x{self.best_params.get('seasonal_order')}")
        except ImportError:
            logger.warning("[ARIMA] Running in simulation mode — statsmodels not installed")
            self.model = None

        return self

    def predict(self, periods: int = 12, confidence: float = 0.95) -> pd.DataFrame:
        """Generate point forecasts with confidence intervals."""
        logger.info(f"[ARIMA] Generating {periods}-period forecast...")

        forecast_index = pd.date_range(
            start=self.train_data.index[-1] + pd.DateOffset(months=1),
            periods=periods,
            freq="MS"
        )

        if self.model is not None:
            forecast = self.model.get_forecast(steps=periods)
            mean_forecast = forecast.predicted_mean
            conf_int = forecast.conf_int(alpha=1 - confidence)
            lower = conf_int.iloc[:, 0]
            upper = conf_int.iloc[:, 1]
        else:
            # Simulation fallback
            last_val = self.train_data.iloc[-1]
            mean_vals = np.linspace(last_val, last_val * 1.1, periods)
            mean_vals += np.random.normal(0, last_val * 0.03, periods)
            mean_forecast = pd.Series(mean_vals, index=forecast_index)
            uncertainty = last_val * 0.08
            lower = mean_forecast - uncertainty
            upper = mean_forecast + uncertainty

        self.forecast_df = pd.DataFrame({
            "date": forecast_index,
            "forecast": mean_forecast.values.round(2),
            f"lower_{int(confidence*100)}pct": lower.values.round(2),
            f"upper_{int(confidence*100)}pct": upper.values.round(2),
            "model": f"ARIMA{self.best_params.get('order', '(1,1,1)')}",
            "metric": self.metric_name,
            "generated_at": datetime.now()
        }).set_index("date")

        logger.info(f"[ARIMA] Forecast complete. Range: ${mean_forecast.min():,.0f} – ${mean_forecast.max():,.0f}")
        return self.forecast_df

    def evaluate(self, test: pd.Series) -> Dict:
        """Evaluate forecast accuracy on test set."""
        self.test_data = test
        if self.model is None:
            return {"mae": None, "rmse": None, "mape": None}

        test_forecast = self.model.get_forecast(steps=len(test))
        predictions = test_forecast.predicted_mean

        actuals = test.values
        preds = predictions.values

        mae = np.mean(np.abs(actuals - preds))
        rmse = np.sqrt(np.mean((actuals - preds) ** 2))
        mape = np.mean(np.abs((actuals - preds) / actuals)) * 100
        directional_acc = np.mean(np.sign(np.diff(actuals)) == np.sign(np.diff(preds))) * 100

        metrics = {
            "metric": self.metric_name,
            "model": f"ARIMA{self.best_params.get('order')}",
            "test_periods": len(test),
            "mae": round(mae, 2),
            "rmse": round(rmse, 2),
            "mape_pct": round(mape, 2),
            "directional_accuracy_pct": round(directional_acc, 2),
            "r_squared": round(1 - (np.var(actuals - preds) / np.var(actuals)), 4)
        }

        logger.info(f"[ARIMA] Evaluation Results:")
        logger.info(f"  MAE:   ${mae:,.2f}")
        logger.info(f"  RMSE:  ${rmse:,.2f}")
        logger.info(f"  MAPE:  {mape:.2f}%")
        logger.info(f"  Dir.Acc: {directional_acc:.1f}%")
        return metrics

    def plot(self, output_path: Optional[str] = None, show: bool = False) -> None:
        """Plot historical data, test actuals, and forecast with confidence intervals."""
        if self.forecast_df is None:
            logger.warning("[ARIMA] No forecast to plot. Run predict() first.")
            return

        fig, ax = plt.subplots(figsize=(14, 6))
        ax.plot(self.train_data.index, self.train_data.values,
                color="#2196F3", linewidth=2, label="Historical (Train)", zorder=3)

        if self.test_data is not None:
            ax.plot(self.test_data.index, self.test_data.values,
                    color="#4CAF50", linewidth=2, linestyle="--", label="Actual (Test)", zorder=3)

        fc_vals = self.forecast_df["forecast"]
        lower_col = [c for c in self.forecast_df.columns if "lower" in c][0]
        upper_col = [c for c in self.forecast_df.columns if "upper" in c][0]

        ax.plot(self.forecast_df.index, fc_vals,
                color="#FF5722", linewidth=2.5, linestyle="-.", label="ARIMA Forecast", zorder=3)
        ax.fill_between(self.forecast_df.index,
                        self.forecast_df[lower_col], self.forecast_df[upper_col],
                        alpha=0.15, color="#FF5722", label="95% Confidence Interval")

        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
        plt.xticks(rotation=45)
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"${x:,.0f}"))
        ax.set_title(f"ARIMA Forecast — {self.metric_name}", fontsize=16, fontweight="bold", pad=15)
        ax.set_xlabel("Date")
        ax.set_ylabel("Amount (USD)")
        ax.legend(loc="upper left", framealpha=0.9)
        ax.grid(True, alpha=0.3)
        plt.tight_layout()

        if output_path:
            plt.savefig(output_path, dpi=150, bbox_inches="tight")
            logger.info(f"[ARIMA] Plot saved to {output_path}")
        if show:
            plt.show()
        plt.close()


if __name__ == "__main__":
    from data_preprocessing import FinancialDataPreprocessor

    prep = FinancialDataPreprocessor()
    rev_df, _ = prep.generate_sample_data(periods=60)
    train, test = prep.train_test_split(rev_df, test_periods=12)

    forecaster = ARIMAForecaster(metric_name="Monthly Revenue")
    forecaster.fit(train["value"], auto_tune=False)
    forecast = forecaster.predict(periods=12)
    metrics = forecaster.evaluate(test["value"])

    print("\nForecast (next 12 months):")
    print(forecast[["forecast", "lower_95pct", "upper_95pct"]].to_string())
    print("\nModel Metrics:")
    print(json.dumps(metrics, indent=2))

    forecaster.plot(output_path="arima_forecast.png")
    print("\nPlot saved to arima_forecast.png")
