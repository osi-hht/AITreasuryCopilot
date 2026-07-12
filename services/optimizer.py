# services/optimizer.py
from typing import Dict, Any, List
import pandas as pd


def optimize_liquidity(proj_df: pd.DataFrame, horizon_days: int = 30, buffer_multiplier: float = 1.0) -> Dict[str, List[Dict[str, Any]]]:
    """
    Very small heuristic optimizer:
      - aggregate current pre_min by entity/ccy
      - find entities below the mean target and entities with surplus
      - propose internal transfers from surplus -> deficit until deficits covered or surpluses exhausted
    Returns plan dict: {"transfers": [...], "hedges": [...]}
    This is a stub / starting point — replace with your optimizer later.
    """
    out = {"transfers": [], "hedges": []}
    if proj_df is None or proj_df.empty:
        return out

    # reuse simple aggregation: group by entity/ccy using provided projection
    df = proj_df.copy()
    # ensure needed columns
    for c in ["entity_id", "ccy", "closing_balance", "target_cash", "date"]:
        if c not in df.columns:
            df[c] = 0.0 if c in ("closing_balance", "target_cash") else None

    # latest snapshot per entity/ccy: take last closing_balance
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    last = df.sort_values("date").groupby(
        ["entity_id", "ccy"], as_index=False).last()

    # compute deficit = max(target_cash - closing_balance, 0)
    last["deficit"] = (last["target_cash"] -
                       last["closing_balance"]).clip(lower=0.0)
    last["surplus"] = (last["closing_balance"] -
                       last["target_cash"]).clip(lower=0.0)

    # loop per currency to avoid FX in stub
    for ccy, group in last.groupby("ccy"):
        receivers = group[group["deficit"] > 0.0].sort_values(
            "deficit", ascending=False)
        givers = group[group["surplus"] > 0.0].sort_values(
            "surplus", ascending=False)

        gi = 0
        for _, recv in receivers.iterrows():
            need = float(recv["deficit"])
            while need > 1e-6 and gi < len(givers):
                giver = givers.iloc[gi]
                give_amt = float(giver["surplus"])
                if give_amt <= 1e-6:
                    gi += 1
                    continue
                transfer_amt = min(need, give_amt)
                out["transfers"].append({
                    "from_entity": str(giver["entity_id"]),
                    "to_entity": str(recv["entity_id"]),
                    "ccy": str(ccy),
                    "amount": float(round(transfer_amt, 2))
                })
                # decrement local values
                givers.at[givers.index[gi],
                          "surplus"] = give_amt - transfer_amt
                need -= transfer_amt
                if givers.at[givers.index[gi], "surplus"] <= 1e-6:
                    gi += 1

    # simple hedge suggestion: if any entity has deficit in non-USD, propose an fx_forward equal to half the deficit
    for _, row in last.iterrows():
        if row["deficit"] > 0 and row["ccy"] != "USD":
            out["hedges"].append({
                "entity": row["entity_id"],
                "ccy": row["ccy"],
                "notional": float(round(row["deficit"] * 0.5, 2)),
                "type": "fx_forward"
            })

    return out
