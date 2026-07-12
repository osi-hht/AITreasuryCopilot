import pandas as pd
import os

# Base path where all processed files are stored
base_path = r"C:\Users\osama\Desktop\ai-finance\data\processed"

# List of processed CSV files
files = [
    "ar_daily_schedule.csv",
    "balances_cleaned.csv",
    "cash_flows_processed.csv",
    "daily_cashflow.csv",
    "fx_rates.csv",
    "invoices_cleaned.csv"
]

# Loop through each file, load it into a DataFrame, and print preview
for file in files:
    file_path = os.path.join(base_path, file)

    try:
        df = pd.read_csv(file_path)
        print(f"\n--- {file} ---")
        print("Shape:", df.shape)
        print("Columns:", df.columns.tolist())
        print(df.head())  # show first 5 rows
    except Exception as e:
        print(f"Error reading {file}: {e}")
