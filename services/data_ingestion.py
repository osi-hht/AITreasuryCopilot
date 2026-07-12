
from pathlib import Path
import pandas as pd
import yfinance as yf
import re
import sys

THIS_FILE = Path(__file__).resolve()


def find_project_root(start: Path = THIS_FILE.parent, markers=("pyproject.toml", ".git")) -> Path:
    """
    Walks up from start to find a directory containing one of the marker files.
    If none found within 5 levels, fall back to start.parent (assumes services/ is inside project).
    """
    cur = start
    for _ in range(6):
        for m in markers:
            if (cur / m).exists():
                return cur
        if cur.parent == cur:
            break
        cur = cur.parent
    try:
        return THIS_FILE.parents[1]  # fallback: PROJECT/services/this_file
    except Exception:
        return THIS_FILE.parent


PROJECT_ROOT = find_project_root()
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

# Raw filenames (expected)
RAW_BALANCES = RAW_DIR / "balances.csv"
RAW_INVOICES = RAW_DIR / "invoices.csv"

# Output filenames
OUT_FX = PROCESSED_DIR / "fx_rates.csv"
OUT_BALANCES = PROCESSED_DIR / "balances_cleaned.csv"
OUT_INVOICES = PROCESSED_DIR / "invoices_cleaned.csv"
OUT_AR_SCHEDULE = PROCESSED_DIR / "ar_daily_schedule.csv"
OUT_DAILY_CASHFLOW = PROCESSED_DIR / "daily_cashflow.csv"
OUT_AP_SCHEDULE = PROCESSED_DIR / "ap_daily_schedule.csv"


def overwrite_csv(path: Path, df: pd.DataFrame):
    """Delete existing file if present, then save fresh."""
    if path.exists():
        path.unlink()
        print(f"[INFO] overwrote old file: {path.relative_to(PROJECT_ROOT)}")
    df.to_csv(path, index=False)


def safe_read_csv(path: Path, parse_dates=None) -> pd.DataFrame:
    if not path.exists():
        print(f"[WARN] file not found: {path}")
        return pd.DataFrame()
    try:
        df = pd.read_csv(path, parse_dates=parse_dates)
        print(
            f"[INFO] loaded {path.relative_to(PROJECT_ROOT)} -> {df.shape[0]} rows, {df.shape[1]} cols")
        return df
    except Exception as e:
        print(f"[ERROR] reading {path}: {e}")
        return pd.DataFrame()


def clean_column_names(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [re.sub(r"[^\w]+", "_", str(c).strip()
                         ).lower().strip("_") for c in df.columns]
    return df


def find_col(df: pd.DataFrame, keywords):
    kws = [k.lower() for k in keywords]
    for c in df.columns:
        lc = c.lower()
        if all(k in lc for k in kws):
            return c
    return None


def fetch_fx_rates(tickers=None, period="1y"):
    """
    Fetch FX rates from Yahoo Finance and normalize into long format.

    Args:
        tickers (list[str]): List of FX tickers, default ["USDPKR=X", "EURPKR=X", "GBPPKR=X"].
        period (str): Period to fetch (e.g., '1y', '6mo').

    Returns:
        pd.DataFrame: FX rates with columns [date, pair, rate].
    """
    tickers = tickers or ["USDPKR=X", "EURPKR=X", "GBPPKR=X"]
    print(f"[ACTION] fetching FX tickers: {tickers} (period={period})")
    try:
        raw = yf.download(tickers, period=period,
                          progress=False, auto_adjust=True)

        if raw.empty:
            print("[WARN] FX data is empty")
            return pd.DataFrame()

        # Step 1: ensure "Date" column always exists
        raw = raw.reset_index()
        raw = raw.rename(columns={raw.columns[0]: "Date"})

        # Step 2: handle MultiIndex columns
        if isinstance(raw.columns, pd.MultiIndex):
            if "Adj Close" in raw.columns.get_level_values(0):
                close = raw["Adj Close"].copy()
            elif "Close" in raw.columns.get_level_values(0):
                close = raw["Close"].copy()
            else:
                raise ValueError("No 'Adj Close' or 'Close' in FX data")
            close.insert(0, "Date", raw["Date"])   # keep Date!
        else:
            close = raw.copy()

        # Step 3: reshape into long format
        df = close.melt(
            id_vars=["Date"],  # guaranteed to exist now
            var_name="ticker",
            value_name="rate"
        )

        # Step 4: normalize tickers like USDPKR=X -> USD/PKR
        def ticker_to_pair(t):
            t = str(t).replace("=X", "")
            if "/" in t:
                return t
            if len(t) >= 6:
                return t[:3] + "/" + t[3:6]
            return t

        df["pair"] = df["ticker"].apply(ticker_to_pair)
        df = df.rename(columns={"Date": "date"})[["date", "pair", "rate"]]

        # Step 5: save
        df.to_csv(OUT_FX, index=False)
        print(f"[INFO] overwrote old file: {OUT_FX.relative_to(PROJECT_ROOT)}")
        return df

    except Exception as e:
        print(f"[ERROR] fetching FX: {e}")
        return pd.DataFrame()


def load_and_normalize_invoices():
    df = safe_read_csv(RAW_INVOICES)
    if df.empty:
        return df
    df = clean_column_names(df)
    invoice_num = find_col(df, ["invoice", "number"]
                           ) or find_col(df, ["invoice"])
    invoice_date = find_col(df, ["invoice", "date"]) or find_col(
        df, ["paperlessdate"])
    due_date = find_col(df, ["due", "date"]) or find_col(df, ["duedate"])
    settled_date = find_col(df, ["settled", "date"]
                            ) or find_col(df, ["settleddate"])
    amount_col = find_col(df, ["amount"]) or find_col(df, ["invoiceamount"])
    customer_col = find_col(df, ["customer"]) or find_col(df, ["customerid"])
    out = pd.DataFrame()
    out["invoice_id"] = df[invoice_num].astype(
        str) if invoice_num else df.index.astype(str)
    out["customer_id"] = df[customer_col].astype(str) if customer_col else None
    out["invoice_date"] = pd.to_datetime(
        df[invoice_date], errors="coerce") if invoice_date else pd.NaT
    out["due_date"] = pd.to_datetime(
        df[due_date], errors="coerce") if due_date else pd.NaT
    out["settled_date"] = pd.to_datetime(
        df[settled_date], errors="coerce") if settled_date else pd.NaT
    if amount_col:
        out["amount"] = pd.to_numeric(df[amount_col].astype(
            str).str.replace(r"[^\d\.\-]", "", regex=True), errors="coerce")
    else:
        out["amount"] = pd.NA
    out["source_file"] = RAW_INVOICES.name
    if "settled_date" in out.columns and out["settled_date"].notna().any() and out["due_date"].notna().any():
        out["days_late"] = (out["settled_date"] - out["due_date"]).dt.days
    overwrite_csv(OUT_INVOICES, out)
    print(
        f"[INFO] invoices normalized -> {OUT_INVOICES.relative_to(PROJECT_ROOT)} ({out.shape[0]} rows)")
    return out


def load_and_normalize_balances():
    df = safe_read_csv(RAW_BALANCES)
    if df.empty:
        return df
    df = clean_column_names(df)
    date_col = find_col(df, ["date"]) or find_col(df, ["value", "date"]) or find_col(
        df, ["trans", "date"]) or find_col(df, ["value_date"])
    balance_col = find_col(df, ["cumulative", "balance"]) or find_col(
        df, ["balance_amt"]) or find_col(df, ["balance"])
    deposit_col = find_col(df, ["deposit"])
    withdrawal_col = find_col(
        df, ["withdrawal", "withdrawal_amt", "withdrawalamt"])
    out = pd.DataFrame()
    out["date"] = pd.to_datetime(
        df[date_col], errors="coerce") if date_col else pd.NaT
    if balance_col and balance_col in df.columns:
        out["balance"] = pd.to_numeric(df[balance_col].astype(
            str).str.replace(r"[^\d\.\-]", "", regex=True), errors="coerce")
    else:
        dep = pd.to_numeric(df[deposit_col].astype(str).str.replace(
            r"[^\d\.\-]", "", regex=True), errors="coerce") if deposit_col else 0
        wdr = pd.to_numeric(df[withdrawal_col].astype(str).str.replace(
            r"[^\d\.\-]", "", regex=True), errors="coerce") if withdrawal_col else 0
        net = dep.fillna(0) - wdr.fillna(0)
        tmp = pd.DataFrame({"date": out["date"], "net_flow": net})
        daily = tmp.groupby("date", as_index=False).sum().sort_values("date")
        daily["balance"] = daily["net_flow"].cumsum()
        out = daily[["date", "balance", "net_flow"]]
    out = out.dropna(subset=["date"]).sort_values(
        "date").reset_index(drop=True)
    overwrite_csv(OUT_BALANCES, out)
    print(
        f"[INFO] balances normalized -> {OUT_BALANCES.relative_to(PROJECT_ROOT)} ({out.shape[0]} rows)")
    return out


def build_ar_schedule(invoices_df: pd.DataFrame):
    if invoices_df.empty:
        print("[WARN] no invoices to build AR schedule")
        return pd.DataFrame()
    mask = invoices_df["due_date"].notna() & invoices_df["amount"].notna()
    ar = invoices_df.loc[mask, ["due_date", "amount"]].copy()
    ar = ar.rename(columns={"due_date": "date"})
    ar = ar.groupby("date", as_index=False).sum().sort_values("date")
    overwrite_csv(OUT_AR_SCHEDULE, ar)
    print(
        f"[INFO] AR schedule saved -> {OUT_AR_SCHEDULE.relative_to(PROJECT_ROOT)} ({ar.shape[0]} rows)")
    return ar


def build_ap_schedule(invoices_df: pd.DataFrame):
    """
    Extract Accounts Payable (AP) schedule: date + amount.
    For now, assumes negative amounts or a supplier/payable flag in invoices.
    """
    if invoices_df.empty:
        print("[WARN] no invoices to build AP schedule")
        return pd.DataFrame()

    # Heuristic: treat rows with negative amount as AP (outflows)
    mask = invoices_df["due_date"].notna() & invoices_df["amount"].notna() & (
        invoices_df["amount"] < 0)
    ap = invoices_df.loc[mask, ["due_date", "amount"]].copy()
    ap["amount"] = ap["amount"].abs()   # keep positive numbers for clarity
    ap = ap.rename(columns={"due_date": "date"})
    ap = ap.groupby("date", as_index=False).sum().sort_values("date")

    overwrite_csv(OUT_AP_SCHEDULE, ap)
    print(
        f"[INFO] AP schedule saved -> {OUT_AP_SCHEDULE.relative_to(PROJECT_ROOT)} ({ap.shape[0]} rows)")
    return ap


def build_daily_cashflow(balances_df: pd.DataFrame, ar_df: pd.DataFrame, horizon_days: int = 0):
    dates = []
    if not balances_df.empty:
        dates.append(balances_df["date"].min())
        dates.append(balances_df["date"].max())
    if not ar_df.empty:
        dates.append(ar_df["date"].min())
        dates.append(ar_df["date"].max())
    if not dates:
        print("[WARN] no dates found in balances or AR schedule")
        return pd.DataFrame()
    start = min([d for d in dates if pd.notna(d)])
    end = max([d for d in dates if pd.notna(d)])
    if horizon_days and isinstance(horizon_days, int) and horizon_days > 0:
        end = pd.to_datetime(end) + pd.Timedelta(days=horizon_days)
    full_idx = pd.date_range(start=start, end=end, freq="D")
    df = pd.DataFrame({"date": full_idx})
    if "balance" in balances_df.columns:
        bal = balances_df[["date", "balance"]].drop_duplicates()
        df = df.merge(bal, on="date", how="left")
        df["balance"] = df["balance"].ffill().fillna(0.0)
    else:
        df["balance"] = 0.0
    if not ar_df.empty:
        ar = ar_df.rename(columns={"date": "date", "amount": "ar_inflow"})
        df = df.merge(ar[["date", "ar_inflow"]], on="date", how="left")
        df["ar_inflow"] = df["ar_inflow"].fillna(0.0)
    else:
        df["ar_inflow"] = 0.0
    df["balance_shift"] = df["balance"].shift(1).fillna(df["balance"].iloc[0])
    df["balance_change"] = df["balance"] - df["balance_shift"]
    df["net_flow_estimate"] = df["ar_inflow"] + df["balance_change"]
    out = df[["date", "balance", "ar_inflow",
              "balance_change", "net_flow_estimate"]]
    overwrite_csv(OUT_DAILY_CASHFLOW, out)
    print(
        f"[INFO] daily cashflow saved -> {OUT_DAILY_CASHFLOW.relative_to(PROJECT_ROOT)} ({out.shape[0]} rows)")
    return out


def run_pipeline():
    print("=== INGESTION + PROCESSING START ===")
    print(f"[DEBUG] PROJECT_ROOT = {PROJECT_ROOT}")
    fx = fetch_fx_rates()
    invoices = load_and_normalize_invoices()
    balances = load_and_normalize_balances()
    ar = build_ar_schedule(invoices)
    ap = build_ap_schedule(invoices)   # NEW STEP
    daily = build_daily_cashflow(balances, ar, horizon_days=0)
    print("=== INGESTION + PROCESSING COMPLETE ===")
    return {
        "fx": fx,
        "invoices": invoices,
        "balances": balances,
        "ar_schedule": ar,
        "ap_schedule": ap,    # include in return
        "daily_cashflow": daily,
    }


if __name__ == "__main__":
    run_pipeline()
