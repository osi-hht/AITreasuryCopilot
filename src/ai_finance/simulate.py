from pathlib import Path
import numpy as np
import pandas as pd

# Write to top-level data/ (parallel to src/)
RAW_PATH = Path("data/sim/raw/cash_flows.csv")
PROCESSED_PATH = Path("data/sim/processed/cash_flows_processed.csv")


def generate_realistic_cashflow(n_days: int = 180, seed: int = 42) -> pd.DataFrame:
    np.random.seed(seed)
    dates = pd.date_range(start="2024-01-01", periods=n_days, freq="D")

    inflows, outflows = [], []

    for d in dates:
        # base inflow (daily sales)
        inflow = np.random.randint(500, 2500)
        # month start/end invoice spikes
        if d.day in (1, 30, 31):
            inflow += np.random.randint(5000, 15000)
        # seasonal boosts (Mar, Jun, Dec)
        if d.month in (3, 6, 12):
            inflow += np.random.randint(2000, 6000)
        inflows.append(inflow)

        # base outflow (ops)
        outflow = np.random.randint(400, 2000)
        # salaries on 1st
        if d.day == 1:
            outflow += np.random.randint(8000, 15000)
        # supplier payments mid-month
        if d.day == 15:
            outflow += np.random.randint(5000, 10000)
        # quarterly taxes (Mar/Jun/Sep/Dec 30th)
        if d.month in (3, 6, 9, 12) and d.day == 30:
            outflow += np.random.randint(20000, 40000)
        outflows.append(outflow)

    df = pd.DataFrame(
        {"date": dates, "inflows": inflows, "outflows": outflows})
    df["net_flow"] = df["inflows"] - df["outflows"]
    df["cumulative_balance"] = df["net_flow"].cumsum()
    return df


if __name__ == "__main__":
    df = generate_realistic_cashflow()

    RAW_PATH.parent.mkdir(parents=True, exist_ok=True)
    PROCESSED_PATH.parent.mkdir(parents=True, exist_ok=True)

    df.to_csv(RAW_PATH, index=False)
    df.to_csv(PROCESSED_PATH, index=False)

    print(f"saved raw -> {RAW_PATH}")
    print(f"saved processed -> {PROCESSED_PATH}")
