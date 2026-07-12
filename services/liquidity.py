# services/liquidity.py
from __future__ import annotations
import pandas as pd
import numpy as np


# ------------------------------
# Helpers
# ------------------------------

def _to_datetime(df: pd.DataFrame, cols) -> pd.DataFrame:
    """Convert candidate cols to datetime if they exist."""
    for c in cols:
        if c in df.columns:
            df[c] = pd.to_datetime(df[c])
    return df


def _normalize_flows(df: pd.DataFrame, kind: str) -> pd.DataFrame:
    """
    Normalize inflow/outflow DataFrame to have ['date', 'amount'].
    kind = "ar" or "ap".
    """
    if df.empty:
        return pd.DataFrame(columns=["date", "amount"])

    df = df.copy()

    # ensure required columns exist
    required_cols = {"date", "amount"}
    if not required_cols.issubset(df.columns):
        raise ValueError(
            f"{kind.upper()} DataFrame must have columns {required_cols}. Got {df.columns.tolist()}"
        )

    df = _to_datetime(df, ["date"])
    df = df.sort_values("date").reset_index(drop=True)

    return df[["date", "amount"]]


def _date_range(start_date: pd.Timestamp, horizon_days: int) -> pd.DatetimeIndex:
    return pd.date_range(start=start_date, periods=horizon_days, freq="D")


# ------------------------------
# Main Projection
# ------------------------------

# def project_liquidity(
#     balances: pd.DataFrame,
#     ar: pd.DataFrame,
#     ap: pd.DataFrame,
#     start_date: str | pd.Timestamp | None = None,
#     horizon_days: int = 30,
#     buffer_multiplier: float = 1.2,
# ) -> pd.DataFrame:
#     """
#     Roll-forward cash projection using balances, AR (inflows), and AP (outflows).

#     balances: [date, balance]
#     ar:       [date, amount]   (cash inflows)
#     ap:       [date, amount]   (cash outflows)
#     """

#     # Normalize balances
#     if not balances.empty:
#         balances = balances.copy()
#         balances = _to_datetime(balances, ["date", "as_of_date"])
#         if "as_of_date" in balances.columns:
#             balances.rename(columns={"as_of_date": "date"}, inplace=True)

#     # Normalize AR/AP
#     ar = _normalize_flows(ar, "ar") if not ar.empty else pd.DataFrame(
#         columns=["date", "amount"])
#     ap = _normalize_flows(ap, "ap") if not ap.empty else pd.DataFrame(
#         columns=["date", "amount"])

#     # Decide start date
#     if start_date is None:
#         if not balances.empty:
#             start_date = balances["date"].max()
#         elif not ar.empty:
#             start_date = ar["date"].min()
#         elif not ap.empty:
#             start_date = ap["date"].min()
#         else:
#             start_date = pd.Timestamp.today().normalize()

#     start_date = pd.to_datetime(start_date)
#     dates = _date_range(start_date, horizon_days)

#     # Aggregate inflows/outflows
#     inflows = ar.groupby("date")["amount"].sum(
#     ) if not ar.empty else pd.Series(dtype=float)
#     outflows = ap.groupby("date")["amount"].sum(
#     ) if not ap.empty else pd.Series(dtype=float)

#     inflows = inflows.reindex(dates, fill_value=0.0)
#     outflows = outflows.reindex(dates, fill_value=0.0)

#     # Opening balance as of start_date
#     if not balances.empty:
#         bals = balances.loc[balances["date"] <= start_date, "balance"]
#         opening = float(bals.iloc[-1]) if not bals.empty else 0.0
#     else:
#         opening = 0.0

#     # Compute roll-forward
#     net_flow = inflows - outflows
#     closing = opening + net_flow.cumsum()

#     mean_daily_outflow = float(outflows.mean()) if len(outflows) > 0 else 0.0
#     weekly_outflow = 7.0 * mean_daily_outflow
#     target_cash = max(buffer_multiplier * weekly_outflow, 1.0)

#     proj = pd.DataFrame({
#         "date": dates,
#         "opening_balance": opening,
#         "inflows": inflows.values,
#         "outflows": outflows.values,
#         "closing_balance": closing.values,
#         "target_cash": target_cash,
#     })
#     proj["liquidity_buffer"] = proj["closing_balance"] / \
#         proj["target_cash"].replace({0: np.nan})

#     return proj


# # ------------------------------
# # Shortfall report
# # ------------------------------

# def next_7_day_gaps(proj: pd.DataFrame, start_date: str | pd.Timestamp | None = None) -> pd.DataFrame:
#     """Return table for the next 7 days highlighting shortfalls vs target_cash."""
#     if proj.empty:
#         return proj

#     proj = proj.copy()
#     proj["date"] = pd.to_datetime(proj["date"])

#     if start_date is None:
#         start_date = proj["date"].min()
#     start_date = pd.to_datetime(start_date)
#     end_date = start_date + pd.Timedelta(days=6)

#     window = proj[(proj["date"] >= start_date) &
#                   (proj["date"] <= end_date)].copy()
#     window["shortfall"] = (window["target_cash"] -
#                            window["closing_balance"]).clip(lower=0)

#     return window[[
#         "date", "closing_balance", "target_cash", "shortfall", "liquidity_buffer"
#     ]]
def project_liquidity(
    balances: pd.DataFrame,
    ar: pd.DataFrame,
    ap: pd.DataFrame,
    start_date: str | pd.Timestamp | None = None,
    horizon_days: int = 30,
    buffer_multiplier: float = 1.2,
    baseline_min: float = 10_000.0,
    baseline_pct: float = 0.05,   # 5% of opening balance baseline
    max_buffer_ratio: float = 3.0  # cap liquidity buffer at 300%
) -> pd.DataFrame:
    """
    Roll-forward cash projection using balances, AR (inflows), and AP (outflows).
    Produces dynamic closing balances, target cash, and derived metrics.
    """

    # -----------------------------
    # Normalization
    # -----------------------------
    if not balances.empty:
        balances = balances.copy()
        balances = _to_datetime(balances, ["date", "as_of_date"])
        if "as_of_date" in balances.columns:
            balances.rename(columns={"as_of_date": "date"}, inplace=True)

    ar = _normalize_flows(ar, "ar") if not ar.empty else pd.DataFrame(
        columns=["date", "amount"])
    ap = _normalize_flows(ap, "ap") if not ap.empty else pd.DataFrame(
        columns=["date", "amount"])

    # -----------------------------
    # Dates
    # -----------------------------
    if start_date is None:
        candidates = []
        if not balances.empty:
            candidates.append(balances["date"].min())
        if not ar.empty:
            candidates.append(ar["date"].min())
        if not ap.empty:
            candidates.append(ap["date"].min())
        start_date = min(
            candidates) if candidates else pd.Timestamp.today().normalize()

    start_date = pd.to_datetime(start_date)
    dates = _date_range(start_date, horizon_days)

    # -----------------------------
    # Flows
    # -----------------------------
    inflows = ar.groupby("date")["amount"].sum().reindex(dates, fill_value=0.0)
    outflows = ap.groupby("date")["amount"].sum().reindex(
        dates, fill_value=0.0)

    # Opening balance
    if not balances.empty:
        bals = balances.loc[balances["date"] <= start_date, "balance"]
        opening = float(bals.iloc[-1]) if not bals.empty else 0.0
    else:
        opening = 0.0

    # Closing balances
    net_flow = inflows - outflows
    closing = opening + net_flow.cumsum()

    # -----------------------------
    # Targets
    # -----------------------------
    dyn_baseline = max(baseline_min, opening * baseline_pct)
    rolling_weekly_outflow = outflows.rolling(7, min_periods=1).sum()
    target_cash = (rolling_weekly_outflow *
                   buffer_multiplier).clip(lower=dyn_baseline)

    # -----------------------------
    # Projection DF
    # -----------------------------
    proj = pd.DataFrame({
        "date": dates,
        "opening_balance": opening,
        "inflows": inflows.values,
        "outflows": outflows.values,
        "closing_balance": closing.values,
        "target_cash": target_cash.values,
    })

    # Liquidity buffer ratio (capped)
    buffer_ratio = proj["closing_balance"] / \
        proj["target_cash"].replace({0: np.nan})
    proj["liquidity_buffer"] = buffer_ratio.clip(upper=max_buffer_ratio)

    # -----------------------------
    # Dashboard Metrics
    # -----------------------------

    # 1. Buffer % (last day, capped)
    last_buf = proj["liquidity_buffer"].iloc[-1] * 100

    # 2. Next 7-day Min Gap
    next7 = proj.head(7)
    min_gap_val = (next7["closing_balance"] - next7["target_cash"]).min()

    def _fmt_gap(v: float) -> str:
        if abs(v) >= 1_000_000:
            return f"{v/1_000_000:.2f}M"
        elif abs(v) >= 1_000:
            return f"{v/1_000:.2f}K"
        return f"{v:.0f}"

    min_gap_fmt = _fmt_gap(min_gap_val)

    # 3. MAPE between proj vs target (bounded)
    proj_nonzero = proj[proj["target_cash"] > 0]
    if not proj_nonzero.empty:
        mape = np.mean(
            np.abs((proj_nonzero["closing_balance"] - proj_nonzero["target_cash"]) /
                   proj_nonzero["target_cash"])
        ) * 100
        mape = min(mape, 500.0)  # clip at 500% for sanity
    else:
        mape = np.nan

    proj.attrs["metrics"] = {
        "buffer_pct_last": round(last_buf, 2),
        "next7_min_gap": min_gap_fmt,
        "mape": round(mape, 2) if not np.isnan(mape) else None
    }

    return proj
