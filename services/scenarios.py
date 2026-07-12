# services/scenarios.py
from __future__ import annotations
import pandas as pd
from typing import Any, Dict, Optional


# -------------------------
# Utilities
# -------------------------
def _empty_fc() -> pd.DataFrame:
    return pd.DataFrame(columns=["ds", "yhat", "yhat_lower", "yhat_upper"])


def _ensure_fc(df: Optional[pd.DataFrame]) -> pd.DataFrame:
    """
    Normalize an input forecast DataFrame to canonical columns:
      ['ds' (datetime), 'yhat', 'yhat_lower', 'yhat_upper'].
    Accepts common alternatives: 'date' -> 'ds', 'y'|'amount' -> 'yhat'.
    If CI columns missing, synthesize a simple +/-10% band.
    """
    if df is None:
        return _empty_fc()
    if df.empty:
        return _empty_fc()

    df = df.copy()
    if "date" in df.columns and "ds" not in df.columns:
        df = df.rename(columns={"date": "ds"})
    if "y" in df.columns and "yhat" not in df.columns:
        df = df.rename(columns={"y": "yhat"})
    if "amount" in df.columns and "yhat" not in df.columns:
        df = df.rename(columns={"amount": "yhat"})

    if "ds" not in df.columns or "yhat" not in df.columns:
        # Can't normalize — return empty to avoid breaking the pipeline
        return _empty_fc()

    df["ds"] = pd.to_datetime(df["ds"])
    df["yhat"] = pd.to_numeric(df["yhat"], errors="coerce").fillna(0.0)

    if "yhat_lower" not in df.columns:
        df["yhat_lower"] = df["yhat"] * 0.9
    if "yhat_upper" not in df.columns:
        df["yhat_upper"] = df["yhat"] * 1.1

    df = df[["ds", "yhat", "yhat_lower", "yhat_upper"]
            ].sort_values("ds").reset_index(drop=True)
    return df


# -------------------------
# Scenario transformers
# -------------------------
def shift_ar_dso(fc: pd.DataFrame, days: int = 5) -> pd.DataFrame:
    """
    Shift AR forecast forward by `days` days (simulate DSO increase).
    If multiple rows collide on same date after shift, sums are aggregated.
    """
    df = _ensure_fc(fc)
    if df.empty or days == 0:
        return df

    df = df.copy()
    df["ds"] = df["ds"] + pd.Timedelta(days=days)

    out = df.groupby("ds", as_index=False).agg({
        "yhat": "sum",
        "yhat_lower": "sum",
        "yhat_upper": "sum",
    }).sort_values("ds").reset_index(drop=True)
    return out


def supplier_prepay(fc: pd.DataFrame, pct: float = 0.10, allocate_to: Optional[pd.Timestamp] = None) -> pd.DataFrame:
    """
    Prepay `pct` fraction of AP amounts earlier.
    Simple POC rule:
      - Reduce every day's yhat by (1 - pct).
      - Sum the removed amount and add it to `allocate_to` (default earliest fc date).
    """
    df = _ensure_fc(fc)
    if df.empty or pct <= 0:
        return df

    df = df.copy()
    # total amount to prepay
    total_prepay = (df["yhat"] * pct).sum()

    # scale down daily amounts
    df[["yhat", "yhat_lower", "yhat_upper"]] = df[[
        "yhat", "yhat_lower", "yhat_upper"]] * (1.0 - pct)

    # pick allocation date (earliest forecast date by default)
    if allocate_to is None:
        allocate_to = df["ds"].min()

    # add prepay amount to allocation date
    if allocate_to in set(df["ds"]):
        mask = df["ds"] == allocate_to
        df.loc[mask, ["yhat", "yhat_lower", "yhat_upper"]] = df.loc[mask, [
            "yhat", "yhat_lower", "yhat_upper"]].sum() + total_prepay
        # Note: previous line conservatively adds to all three columns; acceptable for POC.
    else:
        # append row
        new = pd.DataFrame([{
            "ds": pd.to_datetime(allocate_to),
            "yhat": total_prepay,
            "yhat_lower": total_prepay,
            "yhat_upper": total_prepay,
        }])
        df = pd.concat([df, new], ignore_index=True)

    out = df.groupby("ds", as_index=False).agg({
        "yhat": "sum",
        "yhat_lower": "sum",
        "yhat_upper": "sum",
    }).sort_values("ds").reset_index(drop=True)
    return out


def apply_rate_shock_to_proj(proj: pd.DataFrame, bps: float = 25.0) -> pd.DataFrame:
    """
    Apply a rate shock (bps) as a simple proportional increase to 'target_cash':
      new_target_cash = target_cash * (1 + bps / 10000)
    Then recompute liquidity_buffer = closing_balance / new_target_cash.
    Expects proj to contain 'target_cash' and 'closing_balance' columns.
    """
    if proj is None or proj.empty:
        return proj.copy() if proj is not None else proj

    if "target_cash" not in proj.columns or "closing_balance" not in proj.columns:
        raise ValueError(
            "Projection DataFrame must contain 'target_cash' and 'closing_balance' to apply rate shock.")

    df = proj.copy()
    factor = 1.0 + (float(bps) / 10000.0)
    df["target_cash"] = df["target_cash"] * factor
    df["liquidity_buffer"] = df["closing_balance"] / \
        df["target_cash"].replace({0: pd.NA})
    return df


# -------------------------
# Main apply_scenarios (flexible signature)
# -------------------------
def apply_scenarios(baseline: Any, adjustments: Optional[Dict[str, Any]] = None, proj_df: Optional[pd.DataFrame] = None) -> Dict[str, pd.DataFrame]:
    """
    Flexible entrypoint.

    baseline: either
      - the dict returned by forecast_flows() (expected keys 'ar' and 'ap' each containing a 'forecast' DataFrame),
      - OR a tuple/list (ar_fc, ap_fc),
      - OR a DataFrame (assumed to be AR forecast) — but prefer the dict form.

    adjustments: dict with optional keys:
      - "dso_shift": int (days) or truthy (defaults to 5)
      - "supplier_prepay": float (0.10 means 10%) or truthy (defaults to 0.10)
      - "rate_shock": numeric (bps) or truthy (defaults to 25)

    proj_df: optional deterministic projection DataFrame (if you want rate shock applied to projection)

    Returns dict: {"ar": ar_scenario_df, "ap": ap_scenario_df, "proj": proj_scenario_df (only if proj_df provided)}
    """
    adjustments = adjustments or {}

    # --- extract AR/AP forecast DataFrames ---
    ar_fc = None
    ap_fc = None

    # case: baseline is output of forecast_flows()
    if isinstance(baseline, dict) and "ar" in baseline and "ap" in baseline:
        # ar/ap could be dicts containing 'forecast' or DataFrames directly
        ar_entry = baseline["ar"]
        ap_entry = baseline["ap"]
        if isinstance(ar_entry, dict) and "forecast" in ar_entry:
            ar_fc = ar_entry["forecast"]
        elif isinstance(ar_entry, pd.DataFrame):
            ar_fc = ar_entry

        if isinstance(ap_entry, dict) and "forecast" in ap_entry:
            ap_fc = ap_entry["forecast"]
        elif isinstance(ap_entry, pd.DataFrame):
            ap_fc = ap_entry

    # case: baseline is a tuple/list (ar_fc, ap_fc)
    elif isinstance(baseline, (list, tuple)) and len(baseline) >= 2:
        ar_fc, ap_fc = baseline[0], baseline[1]

    # case: baseline is a single DataFrame -> treat as AR forecast (AP empty)
    elif isinstance(baseline, pd.DataFrame):
        ar_fc = baseline
        ap_fc = pd.DataFrame()

    # normalize
    ar_fc = _ensure_fc(ar_fc)
    ap_fc = _ensure_fc(ap_fc)

    # parse adjustments
    dso_val = adjustments.get(
        "dso_shift", 5 if adjustments.get("dso_shift") else 0)
    # allow boolean true meaning default 5 days
    if isinstance(dso_val, bool):
        dso_val = 5 if dso_val else 0
    supplier_pct = adjustments.get(
        "supplier_prepay", 0.10 if adjustments.get("supplier_prepay") else 0.0)
    # if boolean true -> default 10%
    if isinstance(supplier_pct, bool):
        supplier_pct = 0.10 if supplier_pct else 0.0
    rate_bps = adjustments.get(
        "rate_shock", 25.0 if adjustments.get("rate_shock") else 0.0)
    if isinstance(rate_bps, bool):
        rate_bps = 25.0 if rate_bps else 0.0

    # --- apply transforms ---
    ar_s = ar_fc.copy()
    ap_s = ap_fc.copy()
    if dso_val and dso_val > 0:
        ar_s = shift_ar_dso(ar_s, int(dso_val))
    if supplier_pct and supplier_pct > 0:
        ap_s = supplier_prepay(ap_s, float(supplier_pct))

    out: Dict[str, pd.DataFrame] = {"ar": ar_s, "ap": ap_s}

    if proj_df is not None:
        if rate_bps and rate_bps != 0:
            out["proj"] = apply_rate_shock_to_proj(proj_df, rate_bps)
        else:
            out["proj"] = proj_df.copy()

    return out
