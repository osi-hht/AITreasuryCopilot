# services/forecast.py
from __future__ import annotations
import pandas as pd
from prophet import Prophet
from typing import Tuple

# ------------------------------
# Data prep
# ------------------------------


def _prep_series(df: pd.DataFrame, kind: str) -> pd.DataFrame:
    """
    Normalize AR/AP DataFrame to Prophet format ['ds','y'].
    kind = "ar" or "ap".
    """
    if df.empty:
        return pd.DataFrame(columns=["ds", "y"])

    df = df.copy()
    # unify date col
    for c in ["due_date", "date", "payment_date"]:
        if c in df.columns:
            df.rename(columns={c: "ds"}, inplace=True)
            break

    # unify amount col
    if "amount" not in df.columns:
        if kind == "ar":
            for alt in ["ar_inflow", "inflows", "cash_in"]:
                if alt in df.columns:
                    df.rename(columns={alt: "amount"}, inplace=True)
                    break
        elif kind == "ap":
            for alt in ["ap_outflow", "outflows", "cash_out"]:
                if alt in df.columns:
                    df.rename(columns={alt: "amount"}, inplace=True)
                    break

    if "amount" not in df.columns:
        raise ValueError(
            f"Could not find amount column in {kind.upper()} DataFrame. Columns: {df.columns.tolist()}")

    df["ds"] = pd.to_datetime(df["ds"])
    df = df.rename(columns={"amount": "y"})
    return df[["ds", "y"]].sort_values("ds")


# ------------------------------
# Prophet model
# ------------------------------

def _fit_prophet(ts_df: pd.DataFrame) -> Prophet:
    """Fit Prophet model on time series."""
    m = Prophet(
        daily_seasonality=True,
        weekly_seasonality=True,
        yearly_seasonality=False,
        interval_width=0.9,
    )
    m.fit(ts_df)
    return m


def _forecast_prophet(m: Prophet, horizon_days: int, last_date: pd.Timestamp) -> pd.DataFrame:
    """Forecast horizon with Prophet."""
    future = m.make_future_dataframe(
        periods=horizon_days, freq="D", include_history=False)
    fc = m.predict(future)
    return fc[["ds", "yhat", "yhat_lower", "yhat_upper"]]


def _train_and_forecast(ts_df: pd.DataFrame, horizon_days: int) -> Tuple[str, pd.DataFrame]:
    """
    Train Prophet on ts_df and forecast horizon_days.
    Returns ("prophet", forecast_df with ['ds','yhat','yhat_lower','yhat_upper']).
    """
    if ts_df.empty:
        return ("prophet", pd.DataFrame(columns=["ds", "yhat", "yhat_lower", "yhat_upper"]))

    last_date = ts_df["ds"].max()
    m = _fit_prophet(ts_df)
    fc = _forecast_prophet(m, horizon_days, last_date)
    return ("prophet", fc)


# ------------------------------
# Evaluation
# ------------------------------

def _backtest(ts_df: pd.DataFrame, horizon_days: int = 30, lookback_days: int = 180) -> dict:
    """
    Backtest Prophet on the last lookback_days, forecast horizon_days,
    compute MAPE vs actual.
    """
    if ts_df.empty:
        return {"mape": None, "actual": pd.DataFrame(), "forecast": pd.DataFrame()}

    cutoff = ts_df["ds"].max() - pd.Timedelta(days=lookback_days)
    hist = ts_df[ts_df["ds"] >= cutoff]

    train = hist.iloc[:-horizon_days]
    test = hist.iloc[-horizon_days:]

    if train.empty or test.empty:
        return {"mape": None, "actual": test, "forecast": pd.DataFrame()}

    _, fc = _train_and_forecast(train, horizon_days)

    merged = pd.merge(test, fc, on="ds", how="inner")
    if merged.empty:
        return {"mape": None, "actual": test, "forecast": fc}

    merged["ape"] = (merged["y"] - merged["yhat"]).abs() / \
        merged["y"].replace(0, 1e-6)
    mape = float(merged["ape"].mean())

    return {"mape": mape, "actual": test, "forecast": fc}


# ------------------------------
# Public API
# ------------------------------

def forecast_flows(
    ar_df: pd.DataFrame,
    ap_df: pd.DataFrame,
    horizon_days: int = 30,
    lookback_days: int = 180,
) -> dict:
    """
    Forecast AR and AP flows using Prophet.
    Returns dict with AR/AP forecasts and MAPE.
    """
    ar_ts = _prep_series(ar_df, "ar")
    ap_ts = _prep_series(ap_df, "ap")

    # Forecast
    _, ar_fc = _train_and_forecast(ar_ts, horizon_days)
    _, ap_fc = _train_and_forecast(ap_ts, horizon_days)

    # Backtest
    ar_bt = _backtest(ar_ts, horizon_days, lookback_days)
    ap_bt = _backtest(ap_ts, horizon_days, lookback_days)

    return {
        "ar": {"forecast": ar_fc, "backtest": ar_bt},
        "ap": {"forecast": ap_fc, "backtest": ap_bt},
    }
