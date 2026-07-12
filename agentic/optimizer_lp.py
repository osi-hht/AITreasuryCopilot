# agents/optimizer_lp.py
from __future__ import annotations
from dataclasses import dataclass
from typing import List, Dict, Tuple, Optional
import pandas as pd
import numpy as np
import pulp as pl


@dataclass
class Transfer:
    from_entity: str
    to_entity: str
    from_ccy: str
    to_ccy: str
    amount: float
    rationale: str


@dataclass
class Hedge:
    entity: str
    ccy: str
    tenor: str  # "30d" or "90d"
    notional: float
    rationale: str


@dataclass
class Plan:
    transfers: List[Dict]
    hedges: List[Dict]
    metadata: Dict


def _agg_proj_simple(proj_df: pd.DataFrame, window_days: Optional[int] = None) -> pd.DataFrame:
    """
    Aggregate projection into per-(entity_id, ccy) summary over a window.
    proj_df expected columns: ['date','entity_id','ccy','closing_balance','target_cash']
    Returns DataFrame with index (entity_id,ccy) and cols: opening, min_closing, avg_closing, max_closing, target_cash
    """
    if proj_df is None or proj_df.empty:
        return pd.DataFrame()

    df = proj_df.copy()
    # If a window is provided (number of days from max date), filter
    if window_days:
        max_d = df["date"].max()
        cutoff = max_d - pd.Timedelta(days=window_days - 1)
        df = df[df["date"] >= cutoff]

    # Ensure numeric
    df["closing_balance"] = pd.to_numeric(
        df["closing_balance"], errors="coerce").fillna(0.0)
    df["target_cash"] = pd.to_numeric(
        df["target_cash"], errors="coerce").fillna(0.0)

    agg = (
        df.groupby(["entity_id", "ccy"], as_index=False)
        .agg(
            opening_balance=("closing_balance", "first"),
            min_closing=("closing_balance", "min"),
            avg_closing=("closing_balance", "mean"),
            max_closing=("closing_balance", "max"),
            # assume target stable across days
            target_cash=("target_cash", "mean"),
        )
    )
    agg = agg.set_index(["entity_id", "ccy"])
    return agg


def optimizer_v2_lp(
    proj_df: pd.DataFrame,
    window_days: int = 30,
    coverage_pct_default: float = 0.5,
    shortfall_penalty: float = 10_000.0,
    transfer_cost_pct: float = 0.0005,
    hedge_cost_pct: float = 0.001,
    max_hedge_pct: float = 0.8,
    tenors: Tuple[int, int] = (30, 90),
    fx_rates: Optional[Dict[Tuple[str, str], float]] = None,
    solver_msg: bool = False,
) -> Plan:
    """LP optimizer with FX support (aggregated horizon)."""

    # Fallback if no data
    if proj_df is None or proj_df.empty:
        try:
            from agentic.optimizer import optimizer_v1_heuristic
            return optimizer_v1_heuristic(proj_df, horizon_days=window_days)
        except Exception:
            return Plan(transfers=[], hedges=[], metadata={"reason": "no data"})

    # Aggregate
    agg = _agg_proj_simple(proj_df, window_days=window_days)
    if agg.empty:
        return Plan(transfers=[], hedges=[], metadata={"reason": "aggregated empty"})

    entities_ccy = list(agg.index)
    entities = sorted({e for e, _ in entities_ccy})
    ccys = sorted({c for _, c in entities_ccy})

    # compute surpluses/deficits (min_closing used as worst-case)
    rows = []
    for (entity, ccy), r in agg.iterrows():
        target = float(r["target_cash"])
        min_bal = float(r["min_closing"])
        surplus = max(min_bal - target, 0.0) if min_bal > target else 0.0
        deficit = max(target - min_bal, 0.0)
        rows.append(
            dict(
                entity=entity,
                ccy=ccy,
                min_closing=min_bal,
                target_cash=target,
                surplus=surplus,
                deficit=deficit,
            )
        )
    summary = pd.DataFrame(rows).set_index(["entity", "ccy"])

    # Build LP
    model = pl.LpProblem("liquidity_lp_fx", pl.LpMinimize)

    # Transfers with FX support: allow transfers between any entity pairs if same ccy or fx rate exists
    T = {}
    for (e_from, ccy_from) in entities_ccy:
        for (e_to, ccy_to) in entities_ccy:
            # skip trivial (same entity same ccy)
            if e_from == e_to and ccy_from == ccy_to:
                continue
            # allow if same ccy or fx rate provided
            if (ccy_from == ccy_to) or (fx_rates and (ccy_from, ccy_to) in fx_rates):
                var_name = f"T_{e_from}_{ccy_from}_to_{e_to}_{ccy_to}"
                # make variable name safe
                var_name = var_name.replace(" ", "_")
                T[(e_from, ccy_from, e_to, ccy_to)] = pl.LpVariable(
                    var_name, lowBound=0)

    # Hedges per entity/ccy/tenor
    H = {}
    for (entity, ccy) in entities_ccy:
        for tenor in tenors:
            var = pl.LpVariable(f"H_{entity}_{ccy}_{tenor}", lowBound=0)
            H[(entity, ccy, tenor)] = var

    # Slack shortfall variables per entity/ccy (to allow feasibility, penalized heavily)
    S = {}
    for (entity, ccy) in entities_ccy:
        S[(entity, ccy)] = pl.LpVariable(f"S_{entity}_{ccy}", lowBound=0)

    # Objective: penalize shortfall, add small transfer/hedge costs
    obj = (
        pl.lpSum([shortfall_penalty * S[k] for k in S])
        + transfer_cost_pct * pl.lpSum([T[k] for k in T])
        + hedge_cost_pct * pl.lpSum([H[k] for k in H])
    )
    model += obj

    # Constraints
    # For each entity/ccy: after incoming/outgoing transfers (converted into holder ccy) plus existing surplus,
    # we must cover the required deficit. Shortfall variable S covers any remaining gap and is penalized.
    for (entity, ccy) in entities_ccy:
        incoming_terms = []
        outgoing_terms = []
        for (e_from, ccy_from, e_to, ccy_to), var in T.items():
            if (e_to == entity) and (ccy_to == ccy):
                # incoming amount to (entity, ccy) expressed in ccy units
                if ccy_from == ccy_to:
                    rate = 1.0
                else:
                    rate = fx_rates.get((ccy_from, ccy_to), None)
                    if rate is None:
                        # shouldn't happen because we only built allowed T keys, but guard anyway
                        continue
                incoming_terms.append(var * rate)
            if (e_from == entity) and (ccy_from == ccy):
                # outgoing amount expressed in donor's ccy (no conversion)
                outgoing_terms.append(var)

        incoming_sum = pl.lpSum(incoming_terms) if incoming_terms else 0
        outgoing_sum = pl.lpSum(outgoing_terms) if outgoing_terms else 0

        deficit = float(summary.loc[(entity, ccy), "deficit"])
        surplus = float(summary.loc[(entity, ccy), "surplus"])
        # required cover is deficit (we already used surplus in computing deficit/surplus)
        required_cover = max(deficit - surplus, 0.0)

        # incoming (in local ccy) minus outgoing (in local ccy) + slack >= required_cover
        model += incoming_sum - outgoing_sum + \
            S[(entity, ccy)] >= required_cover, f"cover_{entity}_{ccy}"

    # Donor cap: each donor cannot send more than its surplus (in donor ccy)
    for (donor, ccy) in entities_ccy:
        donor_surplus = float(summary.loc[(donor, ccy), "surplus"])
        outgoing_vars = []
        for (e_from, ccy_from, e_to, ccy_to), var in T.items():
            if e_from == donor and ccy_from == ccy:
                outgoing_vars.append(var)
        outgoing_sum = pl.lpSum(outgoing_vars) if outgoing_vars else 0
        model += outgoing_sum <= donor_surplus, f"donor_cap_{donor}_{ccy}"

    # Hedge caps: don't allow hedges greater than max_hedge_pct * exposure proxy
    for (entity, ccy) in entities_ccy:
        exposure = float(summary.loc[(entity, ccy), "deficit"])
        hsum = pl.lpSum([H[(entity, ccy, tenor)] for tenor in tenors])
        model += hsum <= max_hedge_pct * exposure, f"hedge_cap_{entity}_{ccy}"

    # Solve
    try:
        solver = pl.PULP_CBC_CMD(msg=1 if solver_msg else 0)
        model.solve(solver)
    except Exception as e:
        # fallback to heuristic if available
        try:
            from agentic.optimizer import optimizer_v1_heuristic
            return optimizer_v1_heuristic(proj_df, horizon_days=window_days)
        except Exception:
            return Plan(transfers=[], hedges=[], metadata={"reason": "solver_exception", "error": str(e)})

    status = pl.LpStatus.get(model.status, "Unknown")
    if status != "Optimal":
        # fallback to heuristics
        try:
            from agentic.optimizer import optimizer_v1_heuristic
            plan_h = optimizer_v1_heuristic(proj_df, horizon_days=window_days)
            # keep metadata about fallback
            plan_h.metadata.update(
                {"fallback": "heuristic_lp_failed", "lp_status": status})
            return plan_h
        except Exception:
            return Plan(transfers=[], hedges=[], metadata={"reason": "lp_not_optimal", "lp_status": status})

    # Extract solution
    transfers_out: List[Dict] = []
    hedges_out: List[Dict] = []
    eps = 1e-9

    for (i, ccy_from, j, ccy_to), var in T.items():
        val = var.value()
        if val is None:
            continue
        amt = float(val)
        if amt > eps:
            transfers_out.append(
                Transfer(
                    from_entity=i,
                    to_entity=j,
                    from_ccy=ccy_from,
                    to_ccy=ccy_to,
                    amount=amt,
                    rationale=f"LP transfer {ccy_from}->{ccy_to} to cover {j}/{ccy_to} deficit",
                ).__dict__
            )

    for (entity, ccy, tenor), var in H.items():
        val = var.value()
        if val is None:
            continue
        amt = float(val)
        if amt > eps:
            hedges_out.append(
                Hedge(
                    entity=entity,
                    ccy=ccy,
                    tenor=f"{tenor}d",
                    notional=amt,
                    rationale=f"Hedge chosen by LP (tenor {tenor}d)",
                ).__dict__
            )

    metadata = {
        "horizon_days": window_days,
        "lp_status": status,
        "objective": float(pl.value(model.objective)),
    }

    # convert numpy numbers to native
    def _norm_list_of_dicts(lst):
        for d in lst:
            for k, v in list(d.items()):
                if isinstance(v, (np.floating, np.integer)):
                    d[k] = float(v)

    _norm_list_of_dicts(transfers_out)
    _norm_list_of_dicts(hedges_out)

    return Plan(transfers=transfers_out, hedges=hedges_out, metadata=metadata)
