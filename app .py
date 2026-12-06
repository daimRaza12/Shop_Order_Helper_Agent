"""Streamlit front-end for the Shop Order Helper agent (same agent.py, step-by-step with approval buttons)."""
import os

import streamlit as st

import agent as A

st.set_page_config(page_title="Shop Order Helper Agent", page_icon="🛒", layout="wide")
st.title("🛒 Shop Order Helper (AI agent)")
st.caption("Think → Act → Observe loop. Risky actions (save order, send reply) always wait for YOUR approval.")

if "agent" not in st.session_state:
    st.session_state.agent = None
    st.session_state.pending = None
    st.session_state.error = None


def advance():
    """Run the loop until the agent finishes or needs human approval."""
    ag = st.session_state.agent
    st.session_state.pending = None
    try:
        while not ag.done:
            decision = ag.think()
            if decision is None:
                break
            if A.needs_approval(decision):
                st.session_state.pending = decision
                return
            ag.act(decision)
    except Exception as e:
        st.session_state.error = str(e)


# ---------------- sidebar ----------------
with st.sidebar:
    st.header("Settings")
    max_steps = st.slider("Step limit", 3, 15, 10)
    if os.getenv("GROQ_API_KEY"):
        st.success("Groq API key loaded")
    else:
        st.error("GROQ_API_KEY missing. Local: put it in .env. Streamlit Cloud: Settings > Secrets.")
    if st.button("Reset demo data"):
        A.reset_data()
        st.session_state.agent = None
        st.session_state.pending = None
        st.session_state.error = None
        st.success("Stock restored, orders cleared.")
    st.markdown("**Tools:** " + ", ".join(f"`{n}`" + (" 🔒" if s["risky"] else "") for n, s in A.TOOLS.items()))
    st.caption("🔒 = needs human approval")

if not A.STOCK_CSV.exists():
    A.reset_data()

# ---------------- input ----------------
samples = A.load_samples()
choice = st.selectbox("Sample WhatsApp message", ["(write my own)"] + [s["title"] for s in samples])
default = "" if choice == "(write my own)" else next(s["message"] for s in samples if s["title"] == choice)
message = st.text_area("Customer message", value=default, height=130, key=f"msg_{choice}")

if st.button("▶ Run agent", type="primary"):
    if not message.strip():
        st.warning("Write or pick a customer message first.")
    else:
        try:
            ag = A.ShopAgent(max_steps=max_steps, log=lambda *a, **k: None)
            ag.start(message)
            st.session_state.agent = ag
            st.session_state.error = None
            with st.spinner("Agent is thinking..."):
                advance()
        except Exception as e:
            st.session_state.agent = None
            st.session_state.error = str(e)

# ---------------- step log ----------------
ag = st.session_state.agent
if st.session_state.error:
    st.error(st.session_state.error)

if ag is not None:
    st.subheader("Step log")
    for e in ag.trace:
        icon = {"approved": "✅", "denied": "⛔", None: "•"}[e["approval"]]
        with st.expander(f"{icon} Step {e['step']}: {e['action']}", expanded=False):
            st.markdown(f"**THINK:** {e['thought']}")
            st.markdown("**ACT:**")
            st.code(f"{e['action']}({e['args']})", language="python")
            if e["approval"]:
                st.markdown(f"**HUMAN:** {e['approval']}")
            st.markdown("**OBSERVE:**")
            st.json(e["observation"])

    pend = st.session_state.pending
    if pend and not ag.done:
        st.warning("✋ Human approval needed")
        st.markdown(f"**THINK:** {pend['thought']}")
        st.code(A.describe_action(pend["action"], pend["args"]))
        note = st.text_input("If you deny, tell the agent why (optional, e.g. 'make it shorter')",
                             key=f"note_{ag.step}")
        c1, c2 = st.columns(2)
        if c1.button("✅ Approve", key=f"ok_{ag.step}"):
            ag.act(pend, approved=True)
            advance()
            st.rerun()
        if c2.button("⛔ Deny", key=f"no_{ag.step}"):
            ag.act(pend, approved=False, note=note)
            advance()
            st.rerun()

    if ag.done:
        if str(ag.final).startswith("STOPPED"):
            st.error(ag.final)
        else:
            st.success("Agent finished: " + str(ag.final))

# ---------------- data tables ----------------
st.divider()
st.subheader("Shop data (live)")
tabs = st.tabs(["Stock", "Orders", "Drafts", "Outbox (sent)"])
for tab, path in zip(tabs, [A.STOCK_CSV, A.ORDERS_CSV, A.DRAFTS_CSV, A.OUTBOX_CSV]):
    with tab:
        st.dataframe(A.read_table(path))
