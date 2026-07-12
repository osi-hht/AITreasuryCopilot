# agents/draft_fs.py
from typing import Dict, Any, Tuple
import pandas as pd
import yaml
from pathlib import Path


def _load_chart(chart_path: str = "policies/chart.yml") -> Dict[str, Any]:
    p = Path(chart_path)
    if not p.exists():
        raise FileNotFoundError(f"Chart file not found: {chart_path}")
    with p.open("r", encoding="utf8") as fh:
        return yaml.safe_load(fh)


def _build_account_map(chart: Dict[str, Any]) -> Dict[str, Tuple[str, str]]:
    """
    Flatten the YAML mapping into account_code -> (statement_type, bucket)
    e.g. "4000" -> ("pnl", "revenue")
    """
    amap = {}
    # P&L
    pnl = chart.get("pnl", {})
    for bucket, codes in pnl.items():
        for c in codes:
            amap[str(c)] = ("pnl", bucket)
    # Balance sheet
    bs = chart.get("balance_sheet", {})
    for top, groups in bs.items():
        # groups can be nested (e.g. assets: cash: [codes])
        if isinstance(groups, dict):
            for sub, codes in groups.items():
                for c in codes:
                    amap[str(c)] = ("bs", f"{top}.{sub}")
        else:
            for c in groups:
                amap[str(c)] = ("bs", top)
    # Cash flow
    cf = chart.get("cash_flow", {})
    for bucket, codes in cf.items():
        for c in codes:
            amap[str(c)] = ("cf", bucket)
    return amap


def _ensure_amounts(gl: pd.DataFrame) -> pd.DataFrame:
    """
    Ensure 'amount' column exists (debit - credit) and 'date' is datetime.
    """
    df = gl.copy()
    if "amount" not in df.columns:
        # safe get for debit/credit; missing -> 0
        debit = pd.to_numeric(df.get("debit", 0)).fillna(0)
        credit = pd.to_numeric(df.get("credit", 0)).fillna(0)
        df["amount"] = debit - credit
    # date parsing
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        df["period"] = df["date"].dt.to_period("M").astype(str)
    else:
        # if no date, create dummy period
        df["period"] = "unknown"
    # ensure account_code is string
    if "account_code" in df.columns:
        df["account_code"] = df["account_code"].astype(str)
    else:
        df["account_code"] = ""
    return df


def _aggregate_by_bucket(df: pd.DataFrame, account_map: Dict[str, Tuple[str, str]]) -> Dict[str, pd.Series]:
    """
    Return dictionary with keys like 'pnl.revenue' -> Series of amounts (period indexed)
    """
    buckets = {}
    # create a bucket column

    def map_bucket(ac):
        if ac in account_map:
            stype, bucket = account_map[ac]
            return f"{stype}.{bucket}"
        return "other.unmapped"

    df = df.copy()
    df["bucket"] = df["account_code"].apply(map_bucket)
    # aggregate by period & bucket
    grp = df.groupby(["period", "bucket"])["amount"].sum().reset_index()
    for (period, bucket), g in grp.groupby(["period", "bucket"]):
        # build nested mapping
        buckets.setdefault(bucket, {})[period] = float(g["amount"].sum())
    # convert to series per bucket
    for k in list(buckets.keys()):
        buckets[k] = pd.Series(buckets[k]).sort_index()
    return buckets


def generate_statements(gl: pd.DataFrame, chart_path: str = "policies/chart.yml") -> Dict[str, Any]:
    """
    Basic statement generator.

    Returns:
      {
        "pnl": pd.DataFrame (rows: buckets, cols: [prior, current]),
        "bs": pd.DataFrame,
        "cf": pd.DataFrame,
        "notes": [str, ...],
        "material_flags": [str, ...],
        "periods": {"current": str, "prior": str}
      }
    """
    chart = _load_chart(chart_path)
    account_map = _build_account_map(chart)
    gl2 = _ensure_amounts(gl)

    # identify current and prior period
    periods = sorted([p for p in gl2["period"].unique() if p and p != "nan"])
    if not periods:
        current, prior = "unknown", "unknown"
    elif len(periods) == 1:
        current, prior = periods[-1], periods[-1]
    else:
        current = periods[-1]
        # prior as previous period if available, else last-1
        prior = periods[-2]

    buckets = _aggregate_by_bucket(gl2, account_map)

    # Helper to fetch value for a bucket & period
    def val(bucket_key, period_key):
        s = buckets.get(bucket_key)
        if isinstance(s, pd.Series):
            return float(s.get(period_key, 0.0))
        return 0.0

    # Build P&L rows from chart pnl buckets (in order)
    pnl_rows = []
    for bucket in chart.get("pnl", {}).keys():
        k = f"pnl.{bucket}"
        cur = val(k, current)
        pre = val(k, prior)
        pnl_rows.append((bucket, pre, cur))

    pnl_df = pd.DataFrame(
        pnl_rows, columns=["line", "prior", "current"]).set_index("line")
    # compute net income = sum current P&L (revenue positive) - expenses (we assume signs in GL)
    pnl_df["variance"] = pnl_df["current"] - pnl_df["prior"]

    # Balance sheet
    bs_rows = []
    bs_map = chart.get("balance_sheet", {})
    # iterate same way as mapping builder
    for top, groups in bs_map.items():
        if isinstance(groups, dict):
            for sub, codes in groups.items():
                key = f"bs.{top}.{sub}"
                cur = val(key, current)
                pre = val(key, prior)
                bs_rows.append((f"{top}.{sub}", pre, cur))
        else:
            key = f"bs.{top}"
            cur = val(key, current)
            pre = val(key, prior)
            bs_rows.append((top, pre, cur))
    bs_df = pd.DataFrame(
        bs_rows, columns=["line", "prior", "current"]).set_index("line")
    bs_df["variance"] = bs_df["current"] - bs_df["prior"]

    # Cash flow
    cf_rows = []
    for bucket in chart.get("cash_flow", {}).keys():
        key = f"cf.{bucket}"
        cur = val(key, current)
        pre = val(key, prior)
        cf_rows.append((bucket, pre, cur))
    cf_df = pd.DataFrame(
        cf_rows, columns=["line", "prior", "current"]).set_index("line")
    cf_df["variance"] = cf_df["current"] - cf_df["prior"]

    # Notes: top 3 drivers in P&L by absolute variance
    p = pnl_df.copy()
    if not p.empty:
        p_sorted = p.reindex(
            p["variance"].abs().sort_values(ascending=False).index)
        notes = []
        material_flags = []
        # thresholds: relative > 10% of prior OR absolute > 10k
        for idx, row in p_sorted.head(3).iterrows():
            prior_val = float(row["prior"])
            cur_val = float(row["current"])
            var = float(row["variance"])
            pct = (var / prior_val * 100) if prior_val != 0 else None
            if pct is None:
                notes.append(
                    f"{idx}: changed by {var:,.2f} (no prior amount to compute %).")
            else:
                notes.append(
                    f"{idx}: {prior_val:,.2f} → {cur_val:,.2f} (Δ {var:,.2f}, {pct:.1f}%).")
            # materiality
            if (prior_val != 0 and abs(pct) >= 10.0) or (abs(var) >= 10000):
                material_flags.append(
                    f"Material movement on {idx}: Δ {var:,.2f} ({'%.1f%%' % pct if pct is not None else 'N/A'})")

    else:
        notes = ["No P&L lines mapped / no data."]
        material_flags = []

    return {
        "pnl": pnl_df,
        "bs": bs_df,
        "cf": cf_df,
        "notes": notes,
        "material_flags": material_flags,
        "periods": {"current": current, "prior": prior},
    }
