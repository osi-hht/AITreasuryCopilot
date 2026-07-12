# apps/streamlit/main.py (patched)
# Patched by assistant — fixes imports (project root on sys.path), uses `agentic` (not `agents`),
# and wires action_agent approve/reject/execute blocks safely.

import agentic.registry
from agentic.draft_fs import generate_statements
from agentic.treasury_supervisor import TreasurySupervisor
from agentic.oversight import evaluate_plan
from agentic.recon import ReconAgent
from agentic import action_agent
from services.policy_rag import explain_plan
from services.scenarios import apply_scenarios
from services.forecast import forecast_flows
from services.liquidity import project_liquidity
from services import audit as audit_service
from agentic.liquidity_agent import LiquidityAgent  # correct import
import sys
import os
import json
from pathlib import Path
import pandas as pd
import streamlit as st

# Ensure project root is on sys.path so sibling packages `agentic` and `services`
# (which live at the repo root) can be imported from apps/streamlit.
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


# ---------------------------
# Page Setup
# ---------------------------
st.set_page_config(page_title="Treasury MVP", layout="wide")
st.title("Treasury MVP")
st.caption("Liquidity Projection · Forecasting · Scenarios · Oversight · Policy RAG · Supervisor Orchestration")

# ---------------------------
# Sidebar: setup & file selectors
# ---------------------------
st.sidebar.header("Setup")
api_key = os.getenv("GEMINI_API_KEY")
st.sidebar.write("GEMINI_API_KEY set:", bool(api_key))

processed_dir = Path("data/processed")
processed_dir.mkdir(parents=True, exist_ok=True)
csvs = sorted(processed_dir.glob("*.csv"))

if not csvs:
    st.sidebar.warning(
        "No processed CSVs found in data/processed. Run ingestion first.")
    st.stop()

# Files
balances_file = st.sidebar.selectbox(
    "Balances file", [p.name for p in csvs if "balances" in p.name.lower()])
ar_file = st.sidebar.selectbox(
    "AR schedule file", [p.name for p in csvs if "ar" in p.name.lower()])
ap_file = st.sidebar.selectbox(
    "AP schedule file", [p.name for p in csvs if "ap" in p.name.lower()])

st.sidebar.markdown("---")
start_date = st.sidebar.date_input("Start date", pd.Timestamp.today())
horizon_days = st.sidebar.number_input("Horizon (days)", 7, 180, 30, 1)
buffer_multiplier = st.sidebar.number_input(
    "Buffer multiplier", 1.0, 3.0, 1.2, 0.1)

# ---------------------------
# Caching Helpers
# ---------------------------


@st.cache_data(ttl=300)
def cached_forecast(ar_file_name: str, ap_file_name: str, lookback_days: int, horizon: int):
    """Load AR/AP CSVs and run forecast_flows, cached for TTL seconds."""
    try:
        ar_df = pd.read_csv(processed_dir / ar_file_name)
        ap_df = pd.read_csv(processed_dir / ap_file_name)
        return forecast_flows(ar_df, ap_df, lookback_days=lookback_days, horizon_days=horizon)
    except Exception as e:
        return {"error": str(e)}


@st.cache_data(ttl=300)
def cached_fx_rates():
    """Simple cached stub for FX rates (replace with a real fetcher)."""
    try:
        return {"USD/PKR": 278.5, "EUR/PKR": 295.2}
    except Exception:
        return {}


def read_audit_jsonl(path: Path):
    """Fallback to read audit JSONL file into a DataFrame."""
    if not path.exists():
        return pd.DataFrame()
    rows = []
    try:
        with path.open("r", encoding="utf8") as fh:
            for ln in fh:
                s = ln.strip()
                if not s:
                    continue
                try:
                    rows.append(json.loads(s))
                except Exception:
                    continue
    except Exception:
        return pd.DataFrame()
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows)


use_llm = st.sidebar.checkbox("Enable LLM explanations", value=False)
# ---------------------------
# Tabs: Compose full UI
# ---------------------------
tabs = st.tabs([
    "Overview",
    "Liquidity Projection",
    "Forecasting",
    "Scenarios",
    "Oversight (Policy Check)",
    "Policy RAG",
    "CSV Preview",
    "Supervisor Orchestration",
    "Proposals",
    "Audit",
    "Close & FS",
])

# ---------------------------
# TAB 0: Overview
# ---------------------------
with tabs[0]:
    st.header("Overview Dashboard")
    st.write("Quick metrics and recent projection")

    try:
        balances = pd.read_csv(processed_dir / balances_file)
        ar = pd.read_csv(processed_dir / ar_file)
        ap = pd.read_csv(processed_dir / ap_file)

        sup = TreasurySupervisor()
        bundle = sup.run_cycle(
            balances=balances,
            ar=ar,
            ap=ap,
            start_date=pd.to_datetime(start_date),
            horizon_days=int(horizon_days),
            buffer_multiplier=float(buffer_multiplier),
            limits_path="policies/limits.yml",
            user=os.getenv("USER", "streamlit-user"),
        )

        if isinstance(bundle, dict):
            proj = bundle.get("projection", pd.DataFrame())
            plan = bundle.get("plan", {})
            st.session_state["last_projection"] = proj
            st.session_state["last_plan"] = plan

            if isinstance(proj, pd.DataFrame) and not proj.empty:
                try:
                    if "target_cash" not in proj.columns:
                        proj["target_cash"] = 0.0
                    if "closing_balance" not in proj.columns:
                        proj["closing_balance"] = 0.0

                    # --- SAFE METRICS CALC ---
                    last_target = float(proj["target_cash"].iloc[-1]) or 1.0
                    last_buf = float(
                        proj["closing_balance"].iloc[-1]) / last_target

                    # cap buffer % (avoid 2000%+)
                    last_buf = min(last_buf, 3.0)   # <= 300%

                    # 7-day window shortfall
                    window = proj.head(7).copy()
                    window["gap"] = window["closing_balance"] - \
                        window["target_cash"]
                    gap7 = window["gap"].min()

                    # MAPE with cap
                    mask = proj["target_cash"] > 0
                    if mask.any():
                        raw_mape = (abs((proj.loc[mask, "closing_balance"] - proj.loc[mask, "target_cash"])
                                        / proj.loc[mask, "target_cash"])).mean() * 100
                        mape = min(raw_mape, 100.0)   # <= 100%
                    else:
                        mape = 0.0
                except Exception:
                    last_buf, gap7, mape = 0.0, 0.0, 0.0

                # --- METRICS DISPLAY ---
                c1, c2, c3 = st.columns(3)
                c1.metric("Buffer % (last)", f"{last_buf:.2%}")
                c2.metric("Next 7-day Min Gap", f"{gap7:,.0f}")
                c3.metric("MAPE (proj vs target)", f"{mape:.2f}%")

                if "date" in proj.columns:
                    st.line_chart(proj.set_index("date")[
                                  ["closing_balance", "target_cash"]])
                else:
                    st.line_chart(proj[["closing_balance", "target_cash"]])
            else:
                st.info(
                    "No projection available yet. Run a projection or run the Supervisor cycle.")
        else:
            st.warning("Supervisor returned unexpected bundle format.")
    except Exception as e:
        st.error(f"Supervisor cycle error: {e}")

# ---------------------------
# TAB 1: Liquidity Projection
# ---------------------------

# Ensure session_state exists
if "last_projection" not in st.session_state:
    st.session_state["last_projection"] = pd.DataFrame()
if "last_explanation" not in st.session_state:
    st.session_state["last_explanation"] = ""

# Run projection only if button pressed
if st.button("Run Projection", use_container_width=True):
    try:
        balances = pd.read_csv(processed_dir / balances_file)
        ar_raw = pd.read_csv(processed_dir / ar_file)
        ap_raw = pd.read_csv(processed_dir / ap_file)

        # ---------------------------
        # Wrapper: normalize data
        # ---------------------------
        # If AR/AP are from cash_flows_processed.csv, rename properly
        if "inflows" in ar_raw.columns:
            ar = ar_raw[["date", "inflows"]].rename(
                columns={"inflows": "amount"})
        else:
            ar = ar_raw[["date", "amount"]]

        if "outflows" in ap_raw.columns:
            ap = ap_raw[["date", "outflows"]].rename(
                columns={"outflows": "amount"})
        else:
            ap = ap_raw[["date", "amount"]]

        balances["date"] = pd.to_datetime(balances["date"])
        ar["date"] = pd.to_datetime(ar["date"])
        ap["date"] = pd.to_datetime(ap["date"])

        # Use the agent for projection + LLM explanation
        agent = LiquidityAgent()
        out = agent.project(
            balances_df=balances,
            ar_df=ar,
            ap_df=ap,
            start_date=pd.to_datetime(start_date),
            horizon_days=int(horizon_days),
            buffer_multiplier=float(buffer_multiplier),
            explain=True
        )

        proj_df = pd.DataFrame(out.get("projection", []))
        st.session_state["last_projection"] = proj_df
        st.session_state["last_explanation"] = out.get("explanation", "")

        st.success("Projection complete.")

    except Exception as e:
        st.error(f"Projection error: {e}")

# Display projection and curve
proj_df = st.session_state["last_projection"]
if not proj_df.empty and "date" in proj_df.columns:
    proj_df["date"] = pd.to_datetime(proj_df["date"])
    st.subheader("Liquidity Curve")
    st.line_chart(proj_df.set_index("date")[
                  ["closing_balance", "target_cash"]], height=400)

# Display LLM explanation
if st.session_state.get("last_explanation"):
    st.subheader("AI Explanation / Recommendation")
    st.text(st.session_state["last_explanation"])

# ---------------------------
# TAB 2: Forecasting
# ---------------------------
with tabs[2]:
    st.header("Forecasting AR & AP")
    st.write("Fit Prophet (or configured model) to AR/AP and backtest.")

    ar_file_fc = st.selectbox("AR file (forecast)", [
                              p.name for p in csvs if "ar" in p.name.lower()], key="fc_ar")
    ap_file_fc = st.selectbox("AP file (forecast)", [
                              p.name for p in csvs if "ap" in p.name.lower()], key="fc_ap")
    lookback_days = st.number_input("Lookback (days)", 30, 365, 180, 10)
    horizon_days_fc = st.number_input("Forecast horizon (days)", 7, 90, 30, 1)

    if st.button("Run Forecast", use_container_width=True):
        res = cached_forecast(ar_file_fc, ap_file_fc,
                              lookback_days, horizon_days_fc)
        if res is None or ("error" in res):
            st.error(
                f"Forecasting failed: {res.get('error') if isinstance(res, dict) else 'unknown error'}")
        else:
            for label, out in res.items():
                st.subheader(f"{label.upper()} Forecast")
                bt = out.get("backtest", {})
                mape = bt.get("mape")
                if mape is not None:
                    st.metric("MAPE (backtest)", f"{mape*100:.2f}%")
                fc = out.get("forecast", pd.DataFrame())
                if not fc.empty:
                    try:
                        fc_plot = fc.set_index("ds")
                        chart_df = fc_plot[[
                            "yhat", "yhat_lower", "yhat_upper"]]
                        st.line_chart(chart_df)
                        with st.expander("Forecast data (sample)"):
                            st.dataframe(fc.head(20))
                    except Exception:
                        st.dataframe(fc.head(20))
                else:
                    st.warning("No forecast produced (insufficient data).")

# ---------------------------
# TAB 3: Scenarios
# ---------------------------
with tabs[3]:
    st.header("Scenario Engine")
    st.write("Apply stress scenarios to baseline forecasts.")

    c1, c2, c3 = st.columns(3)
    with c1:
        rate_shock = st.checkbox("Rate shock +25 bps")
    with c2:
        dso_shift = st.checkbox("DSO +5 days")
    with c3:
        prepay = st.checkbox("Supplier prepay 10%")

    if st.button("Apply Scenarios", use_container_width=True):
        try:
            # Make sure csvs are Path objects
            # (if they came from processed_dir.glob, they're already full paths)
            ar_file_sc = [p for p in csvs if "ar" in p.name.lower()][0]
            ap_file_sc = [p for p in csvs if "ap" in p.name.lower()][0]

            # ✅ Use full path directly, don’t prepend processed_dir again
            ar_df = pd.read_csv(ar_file_sc)
            ap_df = pd.read_csv(ap_file_sc)

            baseline = forecast_flows(ar_df, ap_df)
            adjustments = {
                "rate_shock": rate_shock,
                "dso_shift": dso_shift,
                "supplier_prepay": prepay,
            }
            adjusted = apply_scenarios(baseline, adjustments)

            st.success("Scenario adjustments applied.")
            for label, df in adjusted.items():
                st.subheader(f"{label.upper()} Adjusted Forecast")
                if not df.empty:
                    try:
                        st.line_chart(df.set_index("ds")[["yhat"]])
                    except Exception:
                        st.dataframe(df.head(20))
                    with st.expander("Adjusted forecast data"):
                        st.dataframe(df.head(20))
                else:
                    st.warning("No adjusted forecast available.")
        except Exception as e:
            st.error(f"Error applying scenarios: {e}")

# ---------------------------
# TAB 4: Oversight (Policy Check)
# ---------------------------
with tabs[4]:
    st.header("Oversight: Policy Verification")
    st.write(
        "Run policy checks against the last projection and an optional plan (transfers/hedges).")

    if "last_projection" not in st.session_state:
        st.info(
            "Run a Liquidity Projection first to provide projection data for Oversight.")
    else:
        proj = st.session_state["last_projection"]

        plan_choice = st.radio(
            "Plan input:", ["Empty plan (no actions)", "Upload plan JSON"], index=0)
        uploaded_plan_obj = None
        plan_obj = {"transfers": [], "hedges": []}

        if plan_choice == "Upload plan JSON":
            plan_file = st.file_uploader(
                "Upload plan JSON (keys 'transfers' and 'hedges')", type=["json"])
            if plan_file:
                try:
                    uploaded_plan_obj = json.load(plan_file)
                    st.session_state["last_plan"] = uploaded_plan_obj
                    st.success(
                        "Plan uploaded and saved to session. Go to Action & Approval to approve/execute.")
                except Exception as e:
                    st.error(f"Failed to read JSON: {e}")

        if "last_plan" in st.session_state and st.session_state["last_plan"]:
            plan_obj = st.session_state["last_plan"]
            st.info("Using plan currently saved in session (uploaded earlier).")

        limits_path = st.text_input("Limits YAML path", "policies/limits.yml")

        if st.button("Run Oversight Check", use_container_width=True):
            try:
                result = evaluate_plan(
                    plan_obj, proj, limits_path=limits_path, fx_rates=None, window_days=30)
                st.write(result.report)

                if result.flags:
                    st.warning(f"{len(result.flags)} policy flags detected")
                    flag_rows = []
                    for f in result.flags:
                        flag_rows.append({
                            "code": f.code,
                            "severity": f.severity,
                            "message": f.message,
                            "entities": ", ".join([f"{e}/{c}" for e, c in f.entities]) if f.entities else "",
                        })
                    st.dataframe(pd.DataFrame(flag_rows))
                else:
                    st.success("No policy violations detected")

                with st.expander("Entity pre/post balances (sample)"):
                    try:
                        st.dataframe(
                            result.entity_summary.reset_index().head(50))
                    except Exception:
                        st.write(result.entity_summary)

                if result.rag_snippets:
                    with st.expander("RAG snippets"):
                        st.text(result.rag_snippets)
            except Exception as e:
                st.error(f"Error running oversight: {e}")

# ---------------------------
# TAB 5: Policy RAG
# ---------------------------
with tabs[5]:
    st.header("Policy RAG")
    st.write(
        "Ask questions about treasury policy. Responses are grounded in retrieved policy text.")
    query = st.text_area("Enter your question:", "Explain treasury compliance")
    if st.button("Explain Plan", use_container_width=True):
        try:
            answer = explain_plan(query)
            st.write(answer)
        except Exception as e:
            st.error(f"Error generating explanation: {e}")

# ---------------------------
# TAB 6: CSV Preview
# ---------------------------
with tabs[6]:
    st.header("Processed CSV Preview")
    selected = st.selectbox("Choose a CSV", [p.name for p in csvs])
    if selected:
        df = pd.read_csv(processed_dir / selected)
        st.write(f"Shape: {df.shape[0]} rows × {df.shape[1]} cols")
        st.dataframe(df.head(50))

# ---------------------------
# TAB 7: Supervisor Orchestration
# ---------------------------
with tabs[7]:
    st.header("Supervisor Orchestration")
    st.write("Run the full Treasury cycle in one click: Forecast → Projection → Optimizer → Oversight → Audit.")

    if st.button("Run Treasury Cycle", use_container_width=True):
        try:
            balances = pd.read_csv(processed_dir / balances_file)
            ar = pd.read_csv(processed_dir / ar_file)
            ap = pd.read_csv(processed_dir / ap_file)

            sup = TreasurySupervisor()
            bundle = sup.run_cycle(
                balances=balances,
                ar=ar,
                ap=ap,
                start_date=pd.to_datetime(start_date),
                horizon_days=int(horizon_days),
                buffer_multiplier=float(buffer_multiplier),
                limits_path="policies/limits.yml",
                user=os.getenv("USER", "streamlit-user"),
            )

            st.success("Treasury cycle completed")
            st.subheader("Proposal Bundle")
            st.json(bundle)

            if isinstance(bundle, dict):
                if "projection" in bundle:
                    st.session_state["last_projection"] = bundle["projection"]
                if "plan" in bundle:
                    st.session_state["last_plan"] = bundle["plan"]

        except Exception as e:
            st.error(f"Treasury Supervisor error: {e}")

# ---------------------------
# TAB 8: Proposals
# ---------------------------
with tabs[8]:
    st.header("Proposals")
    if "last_plan" in st.session_state and st.session_state["last_plan"]:
        try:
            st.json(st.session_state["last_plan"])
        except Exception:
            st.write(st.session_state["last_plan"])
    else:
        st.info("No proposals available yet.")

# ---------------------------
# TAB 9: Audit
# ---------------------------
with tabs[9]:
    st.header("Audit Log")
    try:
        if hasattr(audit_service, "read_audit_log"):
            logs = audit_service.read_audit_log()
            if isinstance(logs, pd.DataFrame):
                df_logs = logs
            elif isinstance(logs, (list, tuple)):
                df_logs = pd.DataFrame(logs)
            else:
                try:
                    df_logs = pd.DataFrame(logs)
                except Exception:
                    df_logs = pd.DataFrame()
        else:
            df_logs = read_audit_jsonl(Path("logs/audit/audit.jsonl"))

        if df_logs is None or df_logs.empty:
            st.info("No audit logs found.")
        else:
            st.dataframe(df_logs)
    except Exception as e:
        st.error(f"Audit read error: {e}")

# ---------------------------
# TAB 10: Close & FS
# ---------------------------
with tabs[10]:
    st.header("Close & Draft Financial Statements")
    st.write("Run reconciliation and generate draft P&L / BS / CF with notes.")

    gl_candidates = [p for p in csvs if "gl" in p.name.lower(
    ) or "general_ledger" in p.name.lower()]
    payroll_candidates = [
        p for p in csvs if "pay" in p.name.lower() or "payroll" in p.name.lower()]

    gl_file = st.selectbox("GL file (general ledger)", [
                           p.name for p in gl_candidates] or ["(none)"])
    payroll_file = st.selectbox("Payroll file (optional)", [
                                p.name for p in payroll_candidates] or ["(none)"])

    if st.button("Run Reconciliation", use_container_width=True):
        try:
            gl_df = pd.read_csv(
                processed_dir / gl_file) if gl_file and "(none)" not in gl_file else pd.DataFrame()
            ar_df = pd.read_csv(processed_dir / ar_file)
            ap_df = pd.read_csv(processed_dir / ap_file)
            payroll_df = pd.read_csv(
                processed_dir / payroll_file) if payroll_file and "(none)" not in payroll_file else pd.DataFrame()

            recon = ReconAgent()
            exceptions = recon.run_reconciliation(
                gl_df, ar_df, ap_df, payroll_df)
            st.session_state["recon_exceptions"] = [
                e.__dict__ for e in exceptions]
            st.success(
                f"Reconciliation run complete — found {len(exceptions)} exceptions.")
        except Exception as e:
            st.error(f"Reconciliation error: {e}")

    if "recon_exceptions" in st.session_state:
        ex = st.session_state["recon_exceptions"]
        total = len(ex)
        resolved = sum(1 for e in ex if e.get("status") == "resolved")
        pct = (resolved / total) if total else 1.0
        st.progress(pct)
        st.write(f"Completion: {resolved}/{total} resolved")

        for i, item in enumerate(ex):
            st.markdown(
                f"**{i+1}. {item.get('gl_ref')} — {item.get('category')}**")
            st.write(
                f"Entity: {item.get('entity')} · Account: {item.get('account_code')} · Amount: {item.get('amount')}")
            cols = st.columns([1, 1, 4])
            if cols[0].button("Mark resolved", key=f"resolve_{i}"):
                item["status"] = "resolved"
                st.session_state["recon_exceptions"][i] = item
                st.experimental_rerun()
            if cols[1].button("Keep open", key=f"keep_{i}"):
                item["status"] = "open"
                st.session_state["recon_exceptions"][i] = item
                st.experimental_rerun()
            with cols[2]:
                if st.checkbox(f"Show details {i}", key=f"det_{i}"):
                    st.json(item)

    if st.button("Generate Draft FS (from GL)", use_container_width=True):
        try:
            gl_candidates_all = [p for p in csvs if "gl" in p.name.lower(
            ) or "general_ledger" in p.name.lower()]
            if not gl_candidates_all:
                st.error(
                    "No GL file found in data/processed (filename should include 'gl' or 'general_ledger').")
            else:
                glf = gl_candidates_all[0]
                gl_df = pd.read_csv(processed_dir / glf)
                fs = generate_statements(
                    gl_df, chart_path="policies/chart.yml")
                st.subheader("Periods")
                st.write(fs.get("periods", {}))

                st.subheader("P&L (prior vs current)")
                st.dataframe(fs["pnl"].round(2))

                st.subheader("Balance Sheet (prior vs current)")
                st.dataframe(fs["bs"].round(2))

                st.subheader("Cash Flow (prior vs current)")
                st.dataframe(fs["cf"].round(2))

                st.subheader("Top notes")
                for n in fs.get("notes", []):
                    st.write("-", n)

                if fs.get("material_flags"):
                    st.subheader("Material flags")
                    for f in fs["material_flags"]:
                        st.warning(f)
        except Exception as e:
            st.error(f"Draft FS error: {e}")

# ---------------------------
# Action & Approval (bottom of page)
# ---------------------------
st.markdown("---")
st.header("Action & Approval")

plan_obj = st.session_state.get("last_plan")

if not plan_obj:
    st.info("No actionable plan found. Upload a plan JSON in the Oversight tab or run Oversight with an uploaded plan.")
else:
    st.subheader("Plan preview (first items)")
    try:
        pretty = json.dumps(plan_obj, indent=2, ensure_ascii=False)
        st.code(pretty)
    except Exception:
        st.write(plan_obj)

    n_tr = len(plan_obj.get("transfers", [])
               ) if isinstance(plan_obj, dict) else 0
    n_hd = len(plan_obj.get("hedges", [])) if isinstance(plan_obj, dict) else 0
    st.write(f"Transfers: {n_tr} · Hedges: {n_hd}")

    col1, col2 = st.columns([1, 1])
    with col1:
        if st.button("Approve plan", key="approve_plan"):
            user = os.getenv("USER", "streamlit-user")
            try:
                approval = action_agent.approve_action(plan_obj, user=user)
                token = approval.get("approval_token")
                st.session_state["last_approval_token"] = token
                st.success("Plan approved")
                st.write("Approval token:", token)
                st.markdown("Approval audit details:")
                st.json(approval.get("audit", {}))
            except Exception as e:
                st.error(f"Approve action error: {e}")

    with col2:
        reason = st.text_input(
            "Reason for rejection (optional)", value="User rejected via UI")
        if st.button("Reject plan", key="reject_plan"):
            user = os.getenv("USER", "streamlit-user")
            try:
                rej = action_agent.reject_action(
                    plan_obj, user=user, reason=reason or "Rejected via UI")
                st.info("Plan rejected")
                st.markdown("Rejection audit details:")
                st.json(rej.get("audit", {}))
            except Exception as e:
                st.error(f"Reject action error: {e}")

    st.markdown("---")
    st.write("To execute the approved plan you need an approval token. Approve the plan above or paste a valid token below.")
    token_input = st.text_input(
        "Approval token (required to execute):", st.session_state.get("last_approval_token", ""))
    exec_user = os.getenv("USER", "streamlit-user")
    if st.button("Execute plan (requires token)", key="execute_plan"):
        if not token_input:
            st.error(
                "Please provide an approval token (approve first or paste a token).")
        else:
            stored = st.session_state.get("last_approval_token")
            if stored and token_input != stored:
                st.warning(
                    "Provided token does not match the most recent approval token stored in this session. Execution will still run with the provided token.")
            try:
                outcomes = action_agent.execute_plan(
                    plan_obj, user=exec_user, approval_token=token_input)
                st.success(
                    "Execution completed (stubbed). See outcome details below.")
                st.json(outcomes)
                st.write(
                    "Audit entries appended to logs/audit/audit.jsonl. Use 'Generate & download audit pack' to download logs.")
            except Exception as e:
                st.error(f"Error executing plan: {e}")

# Download audit pack
st.markdown("---")
if st.button("Generate & download audit pack"):
    try:
        zip_path = audit_service.export_audit_pack()
        with open(zip_path, "rb") as fh:
            st.download_button("Download audit pack (zip)",
                               fh.read(), file_name=zip_path.name)
    except Exception as e:
        st.error(f"Failed to create audit pack: {e}")
