# agents/oversight.py

from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import Union, Dict, List, Optional, Tuple, Any
import yaml
import pandas as pd

# Try to import RAG helper (optional)
try:
    from services import policy_rag
    _HAS_RAG = True
except Exception:
    policy_rag = None
    _HAS_RAG = False


# ----------------------
# Data classes
# ----------------------

@dataclass
class PolicyFlag:
    code: str
    severity: str  # "error" | "warning" | "info"
    message: str
    entities: List[Tuple[str, str]]  # list of (entity_id, ccy) affected
    detail: Dict[str, Any] = None


@dataclass
class OversightResult:
    flags: List[PolicyFlag]
    entity_summary: pd.DataFrame
    report: str
    rag_snippets: Optional[str] = None


# ----------------------
# Limits loader + normalizer
# ----------------------

def load_limits(path: Optional[str] = None, defaults: Optional[Dict] = None) -> Dict:
    out = {
        "min_reserve": {},
        "max_hedge_pct": {},
        "transfer_max_per_tx": None,
        "authorized_instruments": ["internal_transfer", "fx_forward"],
    }
    if defaults:
        out.update(defaults)
    if path is None:
        return out

    p = Path(path)
    if not p.exists():
        return out

    with p.open("r", encoding="utf8") as fh:
        raw = yaml.safe_load(fh) or {}

    # min_reserve
    min_res = {}
    raw_min = raw.get("min_reserve", {})
    if isinstance(raw_min, dict):
        for k, v in raw_min.items():
            if isinstance(v, dict):
                for ccy, amt in v.items():
                    min_res[(str(k), str(ccy))] = float(amt)
            else:
                kstr = str(k)
                if ":" in kstr:
                    e, c = kstr.split(":", 1)
                    min_res[(e.strip(), c.strip())] = float(v)
                else:
                    min_res[(kstr.strip(), "*")] = float(v)
    elif isinstance(raw_min, (int, float)):
        min_res[("*", "*")] = float(raw_min)
    out["min_reserve"] = min_res

    # max_hedge_pct
    raw_max_h = raw.get("max_hedge_pct", {})
    max_h = {}
    if isinstance(raw_max_h, dict):
        for k, v in raw_max_h.items():
            max_h[str(k).upper() if isinstance(k, str) else str(k)] = float(v)
    elif isinstance(raw_max_h, (int, float)):
        max_h["*"] = float(raw_max_h)
    out["max_hedge_pct"] = max_h

    out["transfer_max_per_tx"] = raw.get(
        "transfer_max_per_tx", out["transfer_max_per_tx"])
    out["authorized_instruments"] = raw.get(
        "authorized_instruments", out["authorized_instruments"])
    return out


# ----------------------
# Projection normalization + aggregation
# ----------------------

def _find_col(df: pd.DataFrame, candidates: List[str]) -> Optional[str]:
    for c in candidates:
        if c in df.columns:
            return c
    return None


def aggregate_proj_min(
    proj_input: Union[pd.DataFrame, Dict[str, pd.DataFrame]],
    window_days: Optional[int] = None
) -> pd.DataFrame:
    if proj_input is None:
        return pd.DataFrame()

    if isinstance(proj_input, dict):
        frames = [df.copy() for df in proj_input.values()
                  if isinstance(df, pd.DataFrame) and not df.empty]
        df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    elif isinstance(proj_input, pd.DataFrame):
        df = proj_input.copy()
    else:
        return pd.DataFrame()

    if df.empty:
        return pd.DataFrame()

    # column detection
    date_col = _find_col(df, ["date", "ds", "timestamp", "time"])
    entity_col = _find_col(df, ["entity_id", "entity", "entityId", "account"])
    ccy_col = _find_col(df, ["ccy", "currency", "currency_code", "curr"])
    closing_col = _find_col(
        df, ["closing_balance", "closing", "balance", "amount", "cash"])
    target_col = _find_col(
        df, ["target_cash", "target", "required_cash", "required_balance"])

    if date_col is None:
        df["date"] = pd.Timestamp.today().normalize()
        date_col = "date"
    else:
        df[date_col] = pd.to_datetime(df[date_col], errors="coerce")

    if entity_col is None:
        df["entity_id"] = "DEFAULT"
        entity_col = "entity_id"
    if ccy_col is None:
        df["ccy"] = "USD"
        ccy_col = "ccy"

    if closing_col is None:
        df["closing_balance"] = 0.0
        closing_col = "closing_balance"
    if target_col is None:
        df["target_cash"] = 0.0
        target_col = "target_cash"

    df[closing_col] = pd.to_numeric(
        df[closing_col], errors="coerce").fillna(0.0)
    df[target_col] = pd.to_numeric(df[target_col], errors="coerce").fillna(0.0)

    if window_days:
        max_d = df[date_col].max()
        if not pd.isna(max_d):
            cutoff = max_d - pd.Timedelta(days=window_days - 1)
            df = df[df[date_col] >= cutoff]

    if df.empty:
        return pd.DataFrame()

    df = df.rename(columns={
        entity_col: "entity_id",
        ccy_col: "ccy",
        closing_col: "closing_balance",
        target_col: "target_cash",
        date_col: "date",
    })

    agg = (
        df.groupby(["entity_id", "ccy"], as_index=True)
        .agg(
            pre_opening=("closing_balance", "first"),
            pre_min_balance=("closing_balance", "min"),
            pre_avg_balance=("closing_balance", "mean"),
            target_cash=("target_cash", "mean"),
        )
    )

    for col in ["pre_opening", "pre_min_balance", "pre_avg_balance", "target_cash"]:
        if col in agg.columns:
            agg[col] = pd.to_numeric(agg[col], errors="coerce").fillna(0.0)

    return agg


# ----------------------
# Core checks + helpers
# ----------------------

def _apply_transfers_and_compute_post_balances(
    summary: pd.DataFrame,
    transfers: List[Dict],
    fx_rates: Optional[Dict[Tuple[str, str], float]] = None
) -> pd.DataFrame:
    if summary is None or summary.empty:
        return pd.DataFrame()

    df = summary.reset_index().copy()
    if "pre_min_balance" in df.columns:
        df["pre_balance"] = pd.to_numeric(
            df["pre_min_balance"], errors="coerce").fillna(0.0)
    elif "pre_opening" in df.columns:
        df["pre_balance"] = pd.to_numeric(
            df["pre_opening"], errors="coerce").fillna(0.0)
    elif "pre_balance" in df.columns:
        df["pre_balance"] = pd.to_numeric(
            df["pre_balance"], errors="coerce").fillna(0.0)
    else:
        df["pre_balance"] = 0.0

    df["post_balance"] = df["pre_balance"].astype(float)
    idx_map = {(str(r["entity_id"]), str(r["ccy"])): i for i, r in df.iterrows()}

    for tr in transfers or []:
        from_e = tr.get("from_entity") or tr.get("from")
        to_e = tr.get("to_entity") or tr.get("to")
        from_ccy = tr.get("from_ccy") or tr.get("ccy") or tr.get("ccy_from")
        to_ccy = tr.get("to_ccy") or tr.get("ccy") or tr.get("ccy_to")
        amt = float(tr.get("amount") or 0.0)
        if from_e is None or to_e is None:
            continue

        from_key = (str(from_e), str(from_ccy))
        if from_key in idx_map:
            df.at[idx_map[from_key], "post_balance"] -= amt
        else:
            new_row = pd.DataFrame([{
                "entity_id": from_e, "ccy": from_ccy,
                "pre_balance": 0.0, "post_balance": -amt,
                "pre_opening": 0.0, "pre_avg_balance": 0.0, "target_cash": 0.0
            }])
            df = pd.concat([df, new_row], ignore_index=True)
            idx_map[from_key] = len(df) - 1

        if from_ccy == to_ccy or to_ccy is None:
            add_amt = amt
        else:
            add_amt = amt * \
                float(fx_rates.get((from_ccy, to_ccy), 1.0)) if fx_rates else amt

        to_key = (str(to_e), str(to_ccy))
        if to_key in idx_map:
            df.at[idx_map[to_key], "post_balance"] += add_amt
        else:
            new_row = pd.DataFrame([{
                "entity_id": to_e, "ccy": to_ccy,
                "pre_balance": 0.0, "post_balance": add_amt,
                "pre_opening": 0.0, "pre_avg_balance": 0.0, "target_cash": 0.0
            }])
            df = pd.concat([df, new_row], ignore_index=True)
            idx_map[to_key] = len(df) - 1

    return df.set_index(["entity_id", "ccy"])


def check_authorized_instruments(plan: Dict, limits: Dict) -> List[PolicyFlag]:
    flags: List[PolicyFlag] = []
    allowed = set(limits.get("authorized_instruments", []))
    instruments = set()

    for tr in plan.get("transfers", []) or []:
        instruments.add("internal_transfer")
        if tr.get("from_ccy") and tr.get("to_ccy") and tr.get("from_ccy") != tr.get("to_ccy"):
            instruments.add("cross_ccy_transfer")
    for h in plan.get("hedges", []) or []:
        instruments.add("fx_forward")

    for inst in instruments:
        if inst not in allowed:
            flags.append(PolicyFlag(
                code="unauthorized_instrument",
                severity="error",
                message=f"Instrument '{inst}' is not authorized by policy",
                entities=[], detail={"instrument": inst}
            ))
    return flags


def check_hedges_against_policy(summary: pd.DataFrame, hedges: List[Dict], limits: Dict) -> List[PolicyFlag]:
    flags: List[PolicyFlag] = []
    if summary is None or summary.empty:
        return flags

    for (entity, ccy), row in summary.iterrows():
        target = float(row.get("target_cash", 0.0))
        pre_min = float(row.get("pre_min_balance",
                        row.get("pre_balance", 0.0)))
        exposure = max(target - pre_min, 0.0)
        max_pct = limits.get("max_hedge_pct", {}).get(
            ccy, limits.get("max_hedge_pct", {}).get("*"))
        hed_sum = sum(float(h.get("notional", h.get("amount", 0.0))) for h in hedges or [
        ] if h.get("entity") == entity and h.get("ccy") == ccy)

        if max_pct is not None:
            allowed = max_pct * exposure
            if hed_sum > allowed + 1e-9:
                flags.append(PolicyFlag(
                    code="hedge_exceeds_cap", severity="error",
                    message=f"Hedge notional {hed_sum:.2f} exceeds allowed {allowed:.2f} ({max_pct*100:.0f}% of exposure {exposure:.2f})",
                    entities=[(entity, ccy)], detail={
                        "hedge_total": hed_sum, "allowed": allowed, "exposure": exposure, "max_pct": max_pct}
                ))
    return flags


def check_transfers_against_policy(pre_summary: pd.DataFrame, post_summary: pd.DataFrame, transfers: List[Dict], limits: Dict) -> List[PolicyFlag]:
    flags: List[PolicyFlag] = []
    max_tx = limits.get("transfer_max_per_tx") or float("inf")
    for tr in transfers or []:
        amt = float(tr.get("amount", 0.0))
        if amt > max_tx:
            flags.append(PolicyFlag(
                code="transfer_exceeds_max_tx", severity="warning",
                message=f"Transfer amount {amt:.2f} exceeds per-transaction limit {max_tx:.2f}",
                entities=[(tr.get("from_entity"), tr.get("from_ccy") or tr.get("ccy"))], detail={"transfer": tr}
            ))

    min_res = limits.get("min_reserve", {})
    if post_summary is None or post_summary.empty:
        return flags

    for (entity, ccy), row in post_summary.iterrows():
        post = float(row.get("post_balance", 0.0))
        mr = min_res.get((entity, ccy)) or min_res.get(
            (entity, "*")) or min_res.get(("*", ccy)) or min_res.get(("*", "*")) or 0.0
        if post < mr - 1e-9:
            flags.append(PolicyFlag(
                code="post_transfer_below_min_reserve", severity="error",
                message=f"Post-transfer balance {post:.2f} for {entity}/{ccy} below min_reserve {mr:.2f}",
                entities=[(entity, ccy)], detail={
                    "post_balance": post, "min_reserve": mr}
            ))
    return flags


# ----------------------
# Main entrypoint
# ----------------------

def evaluate_plan(
    plan: Dict,
    proj_df: Union[pd.DataFrame, Dict[str, pd.DataFrame]],
    limits_path: Optional[str] = "policies/limits.yml",
    fx_rates: Optional[Dict[Tuple[str, str], float]] = None,
    window_days: Optional[int] = None,
    rag_query: Optional[str] = None,
) -> OversightResult:
    if plan is None:
        p = {"transfers": [], "hedges": []}
    elif hasattr(plan, "transfers") and hasattr(plan, "hedges"):
        p = {"transfers": list(getattr(plan, "transfers") or []), "hedges": list(
            getattr(plan, "hedges") or [])}
    elif isinstance(plan, dict):
        p = {"transfers": list(plan.get("transfers") or []),
             "hedges": list(plan.get("hedges") or [])}
    else:
        p = {"transfers": [], "hedges": []}

    limits = load_limits(limits_path)
    pre = aggregate_proj_min(proj_df, window_days=window_days)

    if pre is None or pre.empty:
        flags = [PolicyFlag(code="no_projection", severity="info",
                            message="No projection data to evaluate", entities=[], detail={})]
        return OversightResult(flags=flags, entity_summary=pd.DataFrame(), report="No projection data", rag_snippets=None)

    if "pre_min_balance" not in pre.columns and "pre_balance" in pre.columns:
        pre = pre.rename(columns={"pre_balance": "pre_min_balance"})

    post = _apply_transfers_and_compute_post_balances(
        pre, p["transfers"], fx_rates=fx_rates)

    flags: List[PolicyFlag] = []
    flags += check_authorized_instruments(p, limits)
    flags += check_hedges_against_policy(pre, p["hedges"], limits)
    flags += check_transfers_against_policy(pre, post, p["transfers"], limits)

    entity_summary = post.copy()
    for col in ["pre_balance", "post_balance", "target_cash"]:
        if col not in entity_summary.columns:
            entity_summary[col] = 0.0

    if not flags:
        report = f"No policy violations detected for {len(entity_summary)} entity/ccy rows."
    else:
        n_errors = sum(1 for f in flags if f.severity == "error")
        n_warns = sum(1 for f in flags if f.severity == "warning")
        report = f"{len(flags)} policy flags detected ({n_errors} errors, {n_warns} warnings)."

    rag_snippets = None
    if _HAS_RAG and rag_query:
        try:
            rag_snippets = policy_rag.explain_plan(rag_query)
        except Exception:
            rag_snippets = None

    return OversightResult(flags=flags, entity_summary=entity_summary, report=report, rag_snippets=rag_snippets)
