import pandas as pd
import pathlib as path

# Paths
DIR = path.Path("C:/Users/osama/Desktop/ai-finance/data/raw")
banks_file = DIR / "bank.xlsx"
cash_flows_file = DIR / "cash_flows.csv"
invoices_file = DIR / "invoices.csv"


# banks_df = pd.read_excel(banks_file)
# cash_flows_df = pd.read_csv(cash_flows_file)
invoices_df = pd.read_csv(invoices_file)

# Inspect first few rows and columns
# print("=== Banks Data ===")
# print(banks_df.head())
# print(banks_df.columns)

# print("\n=== Cash Flows Data ===")
# print(cash_flows_df.head())
# print(cash_flows_df.columns)

print("=== invoices ===")
print(invoices_df.head())
print(invoices_df.columns)
