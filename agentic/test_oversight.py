# tests/test_oversight.py
import pandas as pd
import pytest
from agentic import oversight


def make_proj_df():
    """Helper to build a projection dataframe."""
    data = [
        {"date": "2025-09-01", "entity_id": "A", "ccy": "USD",
            "closing_balance": 100, "target_cash": 200},
        {"date": "2025-09-02", "entity_id": "A", "ccy": "USD",
            "closing_balance": 80, "target_cash": 200},
        {"date": "2025-09-01", "entity_id": "B", "ccy": "USD",
            "closing_balance": 300, "target_cash": 100},
    ]
    return pd.DataFrame(data)


def test_load_limits(tmp_path):
    yaml_content = """
min_reserve:
  A:USD: 50
  B:
    USD: 200
max_hedge_pct:
  USD: 0.5
transfer_max_per_tx: 150
authorized_instruments: ["internal_transfer", "fx_forward"]
"""
    p = tmp_path / "limits.yml"
    p.write_text(yaml_content)

    limits = oversight.load_limits(str(p))
    assert limits["min_reserve"][("A", "USD")] == 50.0
    assert limits["min_reserve"][("B", "USD")] == 200.0
    assert limits["max_hedge_pct"]["USD"] == 0.5
    assert limits["transfer_max_per_tx"] == 150


def test_aggregate_proj_min():
    df = make_proj_df()
    agg = oversight.aggregate_proj_min(df)
    assert ("A", "USD") in agg.index
    assert agg.loc[("A", "USD"), "pre_min_balance"] == 80
    assert agg.loc[("A", "USD"), "target_cash"] == 200


def test_transfer_and_reserve_check():
    proj = make_proj_df()
    pre = oversight.aggregate_proj_min(proj)

    transfers = [
        {"from_entity": "A", "to_entity": "B", "ccy": "USD", "amount": 90}
    ]
    limits = {"min_reserve": {("A", "USD"): 20, ("B", "USD"): 200}}

    post = oversight._apply_transfers_and_compute_post_balances(pre, transfers)
    flags = oversight.check_transfers_against_policy(
        pre, post, transfers, limits)

    assert any(f.code == "post_transfer_below_min_reserve" for f in flags)


def test_hedge_check():
    proj = make_proj_df()
    pre = oversight.aggregate_proj_min(proj)

    hedges = [{"entity": "A", "ccy": "USD", "notional": 200}]
    limits = {"max_hedge_pct": {"USD": 0.5}}

    flags = oversight.check_hedges_against_policy(pre, hedges, limits)
    assert any(f.code == "hedge_exceeds_cap" for f in flags)


def test_evaluate_plan_full():
    proj = make_proj_df()
    plan = {
        "transfers": [{"from_entity": "A", "to_entity": "B", "ccy": "USD", "amount": 120}],
        "hedges": [{"entity": "A", "ccy": "USD", "notional": 150}],
    }
    limits = {
        "min_reserve": {
            "A": {"USD": 50}
        },
        "max_hedge_pct": {"USD": 0.3},
        "transfer_max_per_tx": 100,
        "authorized_instruments": ["internal_transfer", "fx_forward"],
    }

    import tempfile
    import yaml
    with tempfile.NamedTemporaryFile("w+", suffix=".yml", delete=False) as fh:
        yaml.safe_dump(limits, fh)
        limits_path = fh.name

    result = oversight.evaluate_plan(plan, proj, limits_path=limits_path)
    assert isinstance(result, oversight.OversightResult)
    assert result.flags  # Should detect violations
    assert any(f.severity in ("error", "warning") for f in result.flags)
