# agentic/liquidity_agent.py
from __future__ import annotations
from typing import Optional, Dict, Any
import json
import pandas as pd
from openai import OpenAI
from services import liquidity


class LiquidityAgent:
    """
    LLM-driven liquidity agent (function-calling flow).
    - Exposes .project(...) which returns {"projection": [...rows...], "explanation": "..."}
    - The LLM may choose to call the 'project_liquidity' tool (we implement it server-side).
    """

    def __init__(
        self,
        base_url: str = "http://localhost:11434/v1",
        model: str = "deepseek-r1:7b",
        llm_timeout_seconds: int = 100,
    ):
        self.model = model
        self.client: Optional[OpenAI] = None
        try:
            self.client = OpenAI(base_url=base_url)
        except Exception:
            # keep None: agent will still return projection without LLM analysis
            self.client = None
        self.llm_timeout_seconds = llm_timeout_seconds

    # --- Public method (compatible with your Streamlit wiring) ---
    def project(
        self,
        balances_df: pd.DataFrame,
        ar_df: pd.DataFrame,
        ap_df: pd.DataFrame,
        start_date: Optional[pd.Timestamp | str] = None,
        horizon_days: int = 30,
        buffer_multiplier: float = 1.2,
        explain: bool = True,
    ) -> Dict[str, Any]:
        """
        Runs projection (always) and, if possible, runs an LLM-driven agent flow.
        Returns: {"projection": [rows], "explanation": str}
        """
        # defensive normalization
        balances = balances_df.copy() if isinstance(
            balances_df, pd.DataFrame) else pd.DataFrame(balances_df or [])
        ar = ar_df.copy() if isinstance(ar_df, pd.DataFrame) else pd.DataFrame(ar_df or [])
        ap = ap_df.copy() if isinstance(ap_df, pd.DataFrame) else pd.DataFrame(ap_df or [])

        for df in (balances, ar, ap):
            if not df.empty and "date" in df.columns:
                try:
                    df["date"] = pd.to_datetime(df["date"])
                except Exception:
                    pass

        # Always compute projection locally (so we always have numeric results)
        proj_df = liquidity.project_liquidity(
            balances=balances,
            ar=ar,
            ap=ap,
            start_date=start_date,
            horizon_days=horizon_days,
            buffer_multiplier=buffer_multiplier,
        )

        out: Dict[str, Any] = {"projection": proj_df.to_dict(orient="records")}

        # If LLM not available or explain=False -> do a simple heuristic explanation
        if not explain or self.client is None:
            out["explanation"] = self._heuristic_explanation(proj_df)
            return out

        # --- LLM Agent function-calling flow ---
        # We expose one tool: project_liquidity (the model may call it).
        functions = [
            {
                "name": "project_liquidity",
                "description": "Run deterministic projection on the provided datasets (server-side). "
                               "When called, the agent will run the projection and return summary stats.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "start_date": {"type": "string"},
                        "horizon_days": {"type": "integer"},
                        "buffer_multiplier": {"type": "number"},
                    },
                    "required": [],
                },
            }
        ]

        system_msg = (
            "You are a concise treasury assistant. You may call the function 'project_liquidity' "
            "to run the actual projection (server-side) using the provided datasets. "
            "If you call it, do so with optional parameters (start_date, horizon_days, buffer_multiplier). "
            "After the function returns, produce a short (2-4 sentence) explanation of the projection and a one-line recommendation."
        )

        # Provide the model with a brief summary of the data (not the full tables to avoid token blow-up)
        data_summary = self._brief_data_summary(balances, ar, ap, horizon_days)

        user_msg = (
            f"Data summary:\n{data_summary}\n\n"
            f"Use the project_liquidity tool if you want the numeric projection. "
            "If you call it, you may pass start_date, horizon_days, and buffer_multiplier. "
            "Otherwise you may still provide high-level guidance."
        )

        try:
            # initial call, allow function call
            resp = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_msg},
                    {"role": "user", "content": user_msg},
                ],
                functions=functions,
                function_call="auto",
                max_tokens=400,
            )
        except Exception as e:
            out["explanation"] = f"LLM call failed: {e}. Returning deterministic projection and heuristic explanation."
            out["projection"] = proj_df.to_dict(orient="records")
            out["llm_error"] = str(e)
            return out

        # Parse response
        choice = resp.choices[0] if getattr(resp, "choices", None) else None

        # If the model didn't ask to call a function, use its text as explanation but still include the projection
        if not choice or not getattr(choice, "message", None) or not getattr(choice.message, "get", None):
            out["explanation"] = self._heuristic_explanation(proj_df)
            return out

        msg = choice.message
        # Function call branch
        if msg.get("function_call"):
            func_call = msg["function_call"]
            fname = func_call.get("name")
            args_text = func_call.get("arguments") or "{}"
            try:
                args = json.loads(args_text)
            except Exception:
                args = {}

            # Run the requested function server-side (we only support project_liquidity)
            if fname == "project_liquidity":
                # use provided args or defaults
                sd = args.get("start_date", start_date)
                hd = int(args.get("horizon_days", horizon_days))
                bm = float(args.get("buffer_multiplier", buffer_multiplier))
                try:
                    proj_df2 = liquidity.project_liquidity(
                        balances=balances,
                        ar=ar,
                        ap=ap,
                        start_date=sd,
                        horizon_days=hd,
                        buffer_multiplier=bm,
                    )
                except Exception as e:
                    func_result = {"error": f"projection failed: {e}"}
                else:
                    # produce compact summary for the model (not full table)
                    func_result = {
                        "n_rows": int(proj_df2.shape[0]),
                        "min_closing_balance": float(proj_df2["closing_balance"].min()) if "closing_balance" in proj_df2.columns else None,
                        "min_target_cash": float(proj_df2["target_cash"].min()) if "target_cash" in proj_df2.columns else None,
                        "days_below_target": int((proj_df2["closing_balance"] < proj_df2["target_cash"]).sum()) if {"closing_balance", "target_cash"}.issubset(proj_df2.columns) else None,
                    }

                    # update our primary projection to reflect the function-run (so downstream UI sees the same)
                    proj_df = proj_df2
                    out["projection"] = proj_df.to_dict(orient="records")

                # Now tell the model the function result (second-turn)
                try:
                    followup = self.client.chat.completions.create(
                        model=self.model,
                        messages=[
                            {"role": "system", "content": system_msg},
                            {"role": "user", "content": user_msg},
                            {"role": "assistant", "content": None,
                                "function_call": func_call},
                            {"role": "function", "name": fname,
                                "content": json.dumps(func_result)},
                        ],
                        max_tokens=400,
                    )
                except Exception as e:
                    out["explanation"] = f"LLM follow-up failed: {e}"
                    return out

                follow_choice = followup.choices[0] if getattr(
                    followup, "choices", None) else None
                explanation = None
                if follow_choice and getattr(follow_choice, "message", None):
                    explanation = follow_choice.message.get("content") or None

                out["explanation"] = explanation or self._heuristic_explanation(
                    proj_df)
                return out

        # If we get here, the model answered directly (no function call)
        explanation_text = msg.get("content") or ""
        out["explanation"] = explanation_text if explanation_text else self._heuristic_explanation(
            proj_df)
        return out

    # ---------- helpers ----------
    def _heuristic_explanation(self, proj_df: pd.DataFrame) -> str:
        """Fallback explanation generated deterministically without LLM."""
        if proj_df.empty:
            return "Projection is empty — no data available."

        try:
            min_closing = float(proj_df["closing_balance"].min(
            )) if "closing_balance" in proj_df.columns else 0.0
            min_target = float(proj_df["target_cash"].min(
            )) if "target_cash" in proj_df.columns else 0.0
            days_below = int((proj_df["closing_balance"] < proj_df["target_cash"]).sum()) if {
                "closing_balance", "target_cash"}.issubset(proj_df.columns) else 0

            explanation = f"Projection min closing balance: {min_closing:.2f}. Min target cash: {min_target:.2f}. Days below target in horizon: {days_below}."
            recommendation = "If days below > 0 consider delaying non-critical payments or accelerating collections."
            return explanation + " " + recommendation
        except Exception:
            return "Projection computed but explanation generation failed."
    # ----- inside LiquidityAgent class -----

    def explain_projection(self, question: str, proj_df: pd.DataFrame) -> str:
        """
        Answer a user's question about a deterministic liquidity projection.
        Uses LLM if available; otherwise fallback to heuristic text.
        """
        if proj_df.empty:
            return "Projection is empty — no data to explain."

        # Basic stats summary
        min_closing = float(proj_df["closing_balance"].min(
        )) if "closing_balance" in proj_df.columns else None
        max_closing = float(proj_df["closing_balance"].max(
        )) if "closing_balance" in proj_df.columns else None
        min_target = float(proj_df["target_cash"].min(
        )) if "target_cash" in proj_df.columns else None
        days_below = int((proj_df["closing_balance"] < proj_df["target_cash"]).sum()) if {
            "closing_balance", "target_cash"}.issubset(proj_df.columns) else 0

        context = (
            f"Projection stats:\n"
            f"- Min closing balance: {min_closing}\n"
            f"- Max closing balance: {max_closing}\n"
            f"- Min target cash: {min_target}\n"
            f"- Days below target: {days_below}\n"
            f"Answer this question based on the projection: {question}"
        )

        # If LLM client is not available, use a simple deterministic explanation
        if not self.client:
            return f"[Heuristic Answer] Based on the projection stats:\n{context}"

        # LLM call
        try:
            resp = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": "You are a concise treasury assistant."},
                    {"role": "user", "content": context}
                ],
                max_tokens=200
            )
            answer = resp.choices[0].message.get(
                "content") if getattr(resp, "choices", None) else None
            return answer or f"[Fallback] Based on projection stats:\n{context}"
        except Exception as e:
            return f"LLM call failed: {e}\nUsing stats:\n{context}"

    def _brief_data_summary(self, balances: pd.DataFrame, ar: pd.DataFrame, ap: pd.DataFrame, horizon_days: int) -> str:
        """Short numeric summary to give the LLM context without sending raw tables."""
        def safe_info(df, name):
            if df.empty:
                return f"{name}: empty"
            n = int(df.shape[0])
            s = 0.0
            try:
                s = float(df["amount"].sum()
                          ) if "amount" in df.columns else 0.0
            except Exception:
                s = 0.0
            return f"{name}: rows={n}, sum_amount={s:.2f}"

        parts = [
            safe_info(balances, "balances"),
            safe_info(ar, "ar (inflows)"),
            safe_info(ap, "ap (outflows)"),
            f"horizon_days: {horizon_days}",
        ]
        return "\n".join(parts)
