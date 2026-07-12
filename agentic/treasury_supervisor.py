# agentic/treasury_supervisor.py
from typing import Dict, Any, Optional
from agentic.registry import ToolRegistry
from services import optimizer as optimizer_service
from services import audit as audit_service
from agentic.oversight import evaluate_plan
from services.forecast import forecast_flows
from services.liquidity import project_liquidity
import pandas as pd
import datetime


class TreasurySupervisor:
    """
    Orchestrates: forecast -> optimizer -> projection -> oversight -> audit
    Exposes run_cycle(...) to run the pipeline and return a result bundle.
    """

    def __init__(self, registry: Optional[ToolRegistry] = None):
        self.registry = registry or ToolRegistry()
        # register basic tools for discoverability
        self.registry.register("get_ar_ap", self._get_ar_ap, schema={
            "description": "Load AR/AP CSVs (path args)"})
        self.registry.register("get_fx_rates", self._get_fx_rates_stub, schema={
            "description": "FX rates (stub)"})
        self.registry.register("optimize_liquidity", optimizer_service.optimize_liquidity, schema={
            "description": "Optimizer"})
        self.registry.register("policy_check", evaluate_plan, schema={
            "description": "Policy oversight checker"})
        self.registry.register("write_audit_log", audit_service.append_audit, schema={
            "description": "Audit append"})

    def _get_ar_ap(self, ar_df: pd.DataFrame, ap_df: pd.DataFrame):
        # simple pass-through for tests; in real setup you may transform
        return {"ar": ar_df, "ap": ap_df}

    def _get_fx_rates_stub(self):
        # stub function returning empty dict (no fx conversions)
        return {}

    def run_cycle(
        self,
        balances: pd.DataFrame,
        ar: pd.DataFrame,
        ap: pd.DataFrame,
        start_date: pd.Timestamp,
        horizon_days: int = 30,
        buffer_multiplier: float = 1.0,
        limits_path: str = "policies/limits.yml",
        user: str = "system",
    ) -> Dict[str, Any]:
        """
        Run the whole pipeline and return a bundle:
        {timestamp, projection, forecast, plan, oversight_result, audit_entry}
        """
        ts = datetime.datetime.utcnow().isoformat() + "Z"
        bundle: Dict[str, Any] = {"ts": ts}

        # 1) Forecasts
        fc = forecast_flows(ar, ap, lookback_days=180,
                            horizon_days=horizon_days)
        bundle["forecast"] = fc

        # 2) Projection using project_liquidity (baseline deterministic)
        proj = project_liquidity(
            balances=balances,
            ar=ar,
            ap=ap,
            start_date=start_date,
            horizon_days=horizon_days,
            buffer_multiplier=buffer_multiplier,
        )

        # --- Patch: inject a target_cash curve if missing or zeroed ---
        if "target_cash" not in proj.columns or proj["target_cash"].fillna(0).sum() == 0:
            # heuristic: use avg daily AP as baseline, else fall back to balances
            avg_ap = abs(ap["amount"]).mean() if "amount" in ap.columns else 0
            baseline = avg_ap if avg_ap > 0 else proj["closing_balance"].mean(
            ) * 0.5
            proj["target_cash"] = baseline * buffer_multiplier

        bundle["projection"] = proj

        # 3) Optimizer -> generate plan using the registered tool
        plan = self.registry.call(
            "optimize_liquidity", proj, horizon_days, buffer_multiplier)
        bundle["plan"] = plan

        # 4) Policy check
        oversight = self.registry.call("policy_check", plan, proj, limits_path)
        bundle["oversight"] = oversight

        # 5) Audit: record this proposed plan and oversight summary
        payload = {
            "ts": ts,
            "plan_summary": {
                "n_transfers": len(plan.get("transfers", [])),
                "n_hedges": len(plan.get("hedges", []))
            },
            "oversight_report": oversight.report if hasattr(oversight, "report") else str(oversight),
        }
        audit_entry = audit_service.append_audit(
            "treasury_cycle_proposal", user, payload)
        bundle["audit"] = audit_entry

        return bundle
