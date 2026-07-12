from collections import defaultdict
from typing import List
import pandas as pd
from services.types import Plan


def optimizer_v1_heuristic(
    proj_df: pd.DataFrame,
    horizon_days: int = 30,
    buffer_multiplier: float = 1.2,
    policies=None
) -> Plan:
    """
    Heuristic liquidity optimizer (v1).
    Suggests internal transfers first, then hedges for persistent deficits.

    Args:
        proj_df: DataFrame with columns ["entity", "ccy", "closing_balance"]
        horizon_days: planning horizon (days)
        buffer_multiplier: multiplier for average balance as target
        policies: (optional) dict of policy limits to check

    Returns:
        Plan: with transfers, hedges, metadata
    """
    # --- 1. Normalize input ---
    if not all(c in proj_df.columns for c in ["entity", "ccy", "closing_balance"]):
        raise ValueError(
            "proj_df must have columns: entity, ccy, closing_balance")
    proj_df = proj_df.dropna(subset=["entity", "ccy", "closing_balance"])

    # --- 2. Compute per-(entity,ccy) balances ---
    deficits, surpluses = [], []
    grouped = proj_df.groupby(["entity", "ccy"])
    for (entity, ccy), g in grouped:
        min_balance = g["closing_balance"].min()
        target_cash = buffer_multiplier * g["closing_balance"].mean()

        gap = min_balance - target_cash
        surplus = max(min_balance - target_cash, 0)

        if gap < 0:
            deficits.append({"entity": entity, "ccy": ccy, "shortfall": -gap})
        elif surplus > 0:
            surpluses.append(
                {"entity": entity, "ccy": ccy, "surplus": surplus})

    # --- 3. Greedy transfer matching ---
    transfers = []
    deficits.sort(key=lambda x: x["shortfall"], reverse=True)
    surpluses.sort(key=lambda x: x["surplus"], reverse=True)

    for d in deficits:
        for s in surpluses:
            if s["ccy"] != d["ccy"] or s["surplus"] <= 0:
                continue
            transfer_amt = min(d["shortfall"], s["surplus"])
            if transfer_amt <= 0:
                continue

            transfers.append({
                "from": s["entity"],
                "to": d["entity"],
                "ccy": d["ccy"],
                "amount": transfer_amt,
                "rationale": f"{d['entity']} short by {d['shortfall']}, "
                f"{s['entity']} surplus {s['surplus']} → transfer {transfer_amt}"
            })
            d["shortfall"] -= transfer_amt
            s["surplus"] -= transfer_amt
            if d["shortfall"] <= 0:
                break

    # --- 4. Hedge suggestions for residual deficits ---
    hedges = []
    for d in deficits:
        if d["shortfall"] > 0:
            hedge_amt = 0.5 * d["shortfall"]  # 50% default coverage
            hedges.append({
                "entity": d["entity"],
                "ccy": d["ccy"],
                "notional": hedge_amt,
                "tenor": "30d",
                "rationale": f"Remaining deficit {d['shortfall']} → hedge 50% = {hedge_amt}"
            })

    # --- 5. Return Plan ---
    return Plan(
        transfers=transfers,
        hedges=hedges,
        metadata={"horizon_days": horizon_days}
    )
