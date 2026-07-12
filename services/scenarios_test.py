import pandas as pd
from services.forecast import forecast_flows
from services.scenarios import apply_scenarios

ar = pd.read_csv("data/processed/ar_daily_schedule.csv")
ap = pd.read_csv("data/processed/ap_daily_schedule.csv")  # ensure exists
baseline = forecast_flows(ar, ap, lookback_days=180, horizon_days=30)

adjustments = {"dso_shift": 5, "supplier_prepay": 0.10, "rate_shock": 25}
out = apply_scenarios(baseline, adjustments)

print("AR shape:", out["ar"].shape)
print("AP shape:", out["ap"].shape)
if "proj" in out:
    print("Proj shape:", out["proj"].shape)
