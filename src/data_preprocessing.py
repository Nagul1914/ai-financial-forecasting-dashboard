"""
Financial Data Preprocessing
Author: Nagul | Financial & Business Analyst
Description: Cleans, transforms, and engineers features for financial time series forecasting
"""

import logging
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Tuple, Optional, Dict, List
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("FinancialPreprocessor")


class FinancialDataPreprocessor:
    """
    Preprocessing pipeline for financial time series data.
    Handles outliers, missing values, stationarity, and feature engineering.
    """

    def __init__(self, freq: str = "MS"):
        self.freq = freq  # MS = Month Start
        self.scalers: Dict = {}
        self.feature_stats: Dict = {}

    def load_and_prepare(self, filepath: str, date_col: str = "date",
                          value_col: str = "value") -> pd.DataFrame:
        """Load CSV and prepare time series DataFrame."""
        logger.info(f"[PREPROCESS] Loading data from: {filepath}")
        df = pd.read_csv(filepath)
        df[date_col] = pd.to_datetime(df[date_col])
        df = df.sort_values(date_col).reset_index(drop=True)
        df = df.set_index(date_col)
        df.index = pd.DatetimeIndex(df.index.values, freq=pd.infer_freq(df.index))
        logger.info(f"[PREPROCESS] Loaded {len(df)} records from {df.index.min()} to {df.index.max()}")
        return df

    def handle_missing_values(self, df: pd.DataFrame, method: str = "interpolate") -> pd.DataFrame:
        """Handle missing values using interpolation or forward fill."""
        missing = df.isnull().sum().sum()
        if missing == 0:
            logger.info("[PREPROCESS] No missing values found")
            return df

        df = df.copy()
        if method == "interpolate":
            df = df.interpolate(method="time")
        elif method == "ffill":
            df = df.ffill()
        elif method == "mean":
            df = df.fillna(df.mean())

        remaining = df.isnull().sum().sum()
        logger.info(f"[PREPROCESS] Handled {missing} missing values ({remaining} remaining)")
        return df.dropna()

    def remove_outliers(self, df: pd.DataFrame, col: str,
                         method: str = "iqr", factor: float = 1.5) -> pd.DataFrame:
        """Remove or cap outliers using IQR or Z-score methods."""
        df = df.copy()
        original_len = len(df)

        if method == "iqr":
            Q1 = df[col].quantile(0.25)
            Q3 = df[col].quantile(0.75)
            IQR = Q3 - Q1
            lower = Q1 - factor * IQR
            upper = Q3 + factor * IQR
            df[col] = df[col].clip(lower=lower, upper=upper)
        elif method == "zscore":
            z_scores = np.abs((df[col] - df[col].mean()) / df[col].std())
            df = df[z_scores < 3]

        logger.info(f"[PREPROCESS] Outlier treatment ({method}): {original_len} → {len(df)} rows")
        return df

    def add_time_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add calendar and lagged features for time series modeling."""
        df = df.copy()
        df["month"] = df.index.month
        df["quarter"] = df.index.quarter
        df["year"] = df.index.year
        df["month_sin"] = np.sin(2 * np.pi * df.index.month / 12)
        df["month_cos"] = np.cos(2 * np.pi * df.index.month / 12)
        df["is_q4"] = (df.index.quarter == 4).astype(int)
        df["is_year_end"] = (df.index.month == 12).astype(int)

        # Lag features
        for lag in [1, 3, 6, 12]:
            df[f"lag_{lag}m"] = df.iloc[:, 0].shift(lag)

        # Rolling statistics
        df["rolling_3m_mean"] = df.iloc[:, 0].rolling(3).mean()
        df["rolling_6m_mean"] = df.iloc[:, 0].rolling(6).mean()
        df["rolling_3m_std"] = df.iloc[:, 0].rolling(3).std()

        # Growth rates
        df["mom_growth"] = df.iloc[:, 0].pct_change(1) * 100
        df["yoy_growth"] = df.iloc[:, 0].pct_change(12) * 100

        logger.info(f"[PREPROCESS] Added time features: {list(df.columns)}")
        return df.dropna()

    def check_stationarity(self, series: pd.Series) -> Dict:
        """Perform Augmented Dickey-Fuller test for stationarity."""
        try:
            from statsmodels.tsa.stattools import adfuller
            result = adfuller(series.dropna(), autolag="AIC")
            is_stationary = result[1] < 0.05
            return {
                "adf_statistic": round(result[0], 4),
                "p_value": round(result[1], 4),
                "is_stationary": is_stationary,
                "critical_values": {k: round(v, 4) for k, v in result[4].items()},
                "recommendation": "Use ARIMA(d=0)" if is_stationary else "Apply differencing (d>=1)"
            }
        except ImportError:
            logger.warning("[PREPROCESS] statsmodels not installed. Skipping stationarity test.")
            return {"is_stationary": None, "p_value": None}

    def train_test_split(self, df: pd.DataFrame,
                          test_periods: int = 12) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Split time series into train and test sets."""
        train = df.iloc[:-test_periods]
        test = df.iloc[-test_periods:]
        logger.info(f"[PREPROCESS] Train: {len(train)} rows | Test: {len(test)} rows")
        return train, test

    def generate_sample_data(self, periods: int = 60, seed: int = 42) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Generate synthetic monthly revenue and expense data for demonstration."""
        np.random.seed(seed)
        dates = pd.date_range("2020-01-01", periods=periods, freq="MS")

        # Revenue: trend + seasonality + noise
        trend = np.linspace(500000, 1200000, periods)
        seasonality = 80000 * np.sin(2 * np.pi * np.arange(periods) / 12)
        q4_boost = np.array([50000 if (i % 12) in [9, 10, 11] else 0 for i in range(periods)])
        noise = np.random.normal(0, 20000, periods)
        revenue = trend + seasonality + q4_boost + noise

        revenue_df = pd.DataFrame({"value": revenue.round(2)}, index=dates)
        revenue_df.index.name = "date"

        # Expenses: correlated with revenue + fixed base + noise
        expense_base = 300000
        expense_variable = revenue * 0.55
        expense_noise = np.random.normal(0, 15000, periods)
        expenses = expense_base + expense_variable + expense_noise

        expense_df = pd.DataFrame({"value": expenses.round(2)}, index=dates)
        expense_df.index.name = "date"

        # Save to CSV
        data_dir = Path(__file__).parent.parent / "data"
        data_dir.mkdir(exist_ok=True)
        revenue_df.reset_index().to_csv(data_dir / "revenue_data.csv", index=False)
        expense_df.reset_index().to_csv(data_dir / "expense_data.csv", index=False)

        logger.info(f"[PREPROCESS] Generated {periods} months of synthetic data")
        logger.info(f"[PREPROCESS] Revenue range: ${revenue.min():,.0f} – ${revenue.max():,.0f}")
        logger.info(f"[PREPROCESS] Expense range: ${expenses.min():,.0f} – ${expenses.max():,.0f}")

        return revenue_df, expense_df

    def compute_variance_analysis(self, actuals: pd.Series,
                                   forecast: pd.Series,
                                   budget: Optional[pd.Series] = None) -> pd.DataFrame:
        """Compute forecast vs actual vs budget variance analysis."""
        result = pd.DataFrame({"actual": actuals, "forecast": forecast})
        result["forecast_variance"] = result["actual"] - result["forecast"]
        result["forecast_variance_pct"] = (result["forecast_variance"] / result["actual"].abs() * 100).round(2)

        if budget is not None:
            result["budget"] = budget
            result["budget_variance"] = result["actual"] - result["budget"]
            result["budget_variance_pct"] = (result["budget_variance"] / result["budget"].abs() * 100).round(2)

        result["flag"] = result["forecast_variance_pct"].abs().apply(
            lambda x: "🔴 High Variance" if x > 10 else ("🟡 Medium" if x > 5 else "🟢 On Track")
        )
        return result


if __name__ == "__main__":
    preprocessor = FinancialDataPreprocessor()
    rev_df, exp_df = preprocessor.generate_sample_data(periods=60)
    rev_features = preprocessor.add_time_features(rev_df)
    train, test = preprocessor.train_test_split(rev_df, test_periods=12)

    stat_result = preprocessor.check_stationarity(rev_df["value"])
    print(f"\nStationarity Test: {stat_result}")
    print(f"\nRevenue Features Shape: {rev_features.shape}")
    print(f"Train: {len(train)} rows | Test: {len(test)} rows")
    print("\nSample revenue data:")
    print(rev_df.tail(5))
