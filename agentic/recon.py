# agents/recon.py
import pandas as pd
from dataclasses import dataclass
from datetime import timedelta


@dataclass
class ExceptionItem:
    gl_ref: str
    entity: str
    account_code: str
    amount: float
    category: str
    status: str = "open"


class ReconAgent:
    def __init__(self, date_tolerance_days=0, amount_tolerance=1e-2):
        self.date_tolerance_days = date_tolerance_days
        self.amount_tolerance = amount_tolerance
        self.exceptions = []

    def run_reconciliation(self, gl: pd.DataFrame, ar: pd.DataFrame, ap: pd.DataFrame, payroll: pd.DataFrame):
        exceptions = []

        # Normalize dates
        for df in [gl, ar, ap, payroll]:
            if "date" in df.columns:
                df["date"] = pd.to_datetime(df["date"])

        for _, row in gl.iterrows():
            ref = str(row.get("subledger_ref", ""))
            amt = row["debit"] - row["credit"]
            gl_date = pd.to_datetime(row["date"]) if "date" in row else None

            matched = False

            if ref.startswith("INV"):  # Try matching against AR/AP by date+amount
                if self._match_date_amount(gl_date, amt, ar) or self._match_date_amount(gl_date, amt, ap):
                    matched = True
                else:
                    exceptions.append(ExceptionItem(
                        gl_ref=ref,
                        entity=row.get("entity", ""),
                        account_code=row.get("account_code", ""),
                        amount=amt,
                        category="Unmatched Invoice"
                    ))

            elif ref.startswith("PAY"):  # Try matching payroll by date+amount
                if self._match_date_amount(gl_date, amt, payroll):
                    matched = True
                else:
                    exceptions.append(ExceptionItem(
                        gl_ref=ref,
                        entity=row.get("entity", ""),
                        account_code=row.get("account_code", ""),
                        amount=amt,
                        category="Unmatched Payroll"
                    ))

        self.exceptions = exceptions
        return exceptions

    def _match_date_amount(self, gl_date, gl_amt, df):
        """Check if GL entry matches any row in subledger df by date tolerance + amount tolerance."""
        if df.empty or gl_date is None:
            return False
        for _, r in df.iterrows():
            if abs(r["amount"] - gl_amt) <= self.amount_tolerance:
                if abs((r["date"] - gl_date).days) <= self.date_tolerance_days:
                    return True
        return False

    def completion_percent(self):
        if not self.exceptions:
            return 100.0
        resolved = sum(1 for e in self.exceptions if e.status == "resolved")
        return 100.0 * resolved / len(self.exceptions)

    def resolve_exception(self, gl_ref: str):
        for e in self.exceptions:
            if e.gl_ref == gl_ref:
                e.status = "resolved"
                break
