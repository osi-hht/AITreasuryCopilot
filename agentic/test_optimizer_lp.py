# agents/test_optimizer_lp.py

import pandas as pd
import numpy as np
from agentic.optimizer_lp import optimizer_v2_lp, Plan


def make_proj_df(case="feasible"):
    if case == "feasible":
        data = [
            # A has surplus, B has deficit
            {"date": pd.Timestamp("2025-01-01"), "entity_id": "A", "ccy": "USD",
             "closing_balance": 100.0, "target_cash": 10.0},
            {"date": pd.Timestamp("2025-01-01"), "entity_id": "B", "ccy": "USD",
             "closing_balance": 0.0, "target_cash": 50.0},
        ]
    elif case == "infeasible":
        data = [
            {"date": pd.Timestamp("2025-01-01"), "entity_id": "A", "ccy": "USD",
             "closing_balance": 0.0, "target_cash": 0.0},
            {"date": pd.Timestamp("2025-01-01"), "entity_id": "B", "ccy": "USD",
             "closing_balance": 0.0, "target_cash": 200.0},  # impossible to meet
        ]
    elif case == "fx":
        data = [
            {"date": pd.Timestamp("2025-01-01"), "entity_id": "A", "ccy": "EUR",
             "closing_balance": 100.0, "target_cash": 10.0},
            {"date": pd.Timestamp("2025-01-01"), "entity_id": "B", "ccy": "USD",
             "closing_balance": 0.0, "target_cash": 50.0},
        ]
    else:
        raise ValueError("unknown case")

    return pd.DataFrame(data)


def test_feasible_case():
    proj_df = make_proj_df("feasible")
    plan = optimizer_v2_lp(proj_df, window_days=30)

    assert isinstance(plan, Plan)
    assert plan.metadata["lp_status"] == "Optimal"
    # transfers or hedges may both be empty, but not None
    assert plan.transfers is not None and plan.hedges is not None
    print("Feasible case:", plan.transfers, plan.hedges)


def test_infeasible_case():
    proj_df = make_proj_df("infeasible")
    plan = optimizer_v2_lp(proj_df, window_days=30)

    assert isinstance(plan, Plan)
    # infeasible → LP should either fall back or give empty
    assert plan.transfers == [] and plan.hedges == []
    print("Infeasible case:", plan.metadata)


def test_fx_case():
    proj_df = make_proj_df("fx")
    fx_rates = {("EUR", "USD"): 1.1, ("USD", "EUR"): 0.9}
    plan = optimizer_v2_lp(proj_df, window_days=30, fx_rates=fx_rates)

    assert isinstance(plan, Plan)
    assert plan.metadata["lp_status"] == "Optimal"
    # at least one transfer must be cross-currency
    assert any(t["from_ccy"] != t["to_ccy"] for t in plan.transfers), \
        "Expected cross-ccy transfer in FX case"
    print("FX case transfers:", plan.transfers)


if __name__ == "__main__":
    test_feasible_case()
    test_infeasible_case()
    test_fx_case()
