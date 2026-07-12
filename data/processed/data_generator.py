import pandas as pd
import numpy as np

ar = pd.read_csv("data/processed/ar_daily_schedule.csv")
ap = pd.read_csv("data/processed/ap_daily_schedule.csv")

# Convert dates
ar['date'] = pd.to_datetime(ar['date'])
ap['date'] = pd.to_datetime(ap['date'])

# Full date range
full_dates = pd.date_range(start=ar['date'].min(), end=ar['date'].max())

# Reindex AR and AP
ar = ar.set_index('date').reindex(
    full_dates, fill_value=0).rename_axis('date').reset_index()
ap = ap.set_index('date').reindex(full_dates).rename_axis('date').reset_index()

# Fill missing AP with random realistic values
missing_mask = ap['amount'].isna()
ap.loc[missing_mask, 'amount'] = np.random.uniform(
    low=50, high=500, size=missing_mask.sum())

# Save aligned CSVs
ar.to_csv("data/processed/ar_daily_schedule_aligned.csv", index=False)
ap.to_csv("data/processed/ap_daily_schedule_aligned.csv", index=False)
