"""
NexusRCM — Streamlit Frontend
Run: streamlit run app.py
"""
import os
import uuid
import streamlit as st
from datetime import datetime

# ── Page config (MUST be first Streamlit call) ──────────────────────────
st.set_page_config(
    page_title="NexusRCM",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Inject custom CSS ────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;600&family=IBM+Plex+Sans:wght@300;400;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'IBM Plex Sans', sans-serif;
}

/* Dark clinical theme */
.stApp {
    background-color: #0a0e1a;
    color: #c8d6e5;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: #0d1220;
    border-right: 1px solid #1e2d45;
}

/* Cards */
.agent-card {
    background: #0f1829;
    border: 1px solid #1e3a5f;
    border-radius: 8px;
    padding: 16px 20px;
    margin-bottom: 12px;
    font-family: 'IBM Plex Mono', monospace;
    font-size: 13px;
    line-height: 1.6;
}

.agent-card.verification { border-left: 3px solid #00d4aa; }
.agent-card.coding        { border-left: 3px solid #4a9eff; }
.agent-card.claims_prep   { border-left: 3px solid #f5a623; }
.agent-card.denial_handler{ border-left: 3px solid #e05c5c; }
.agent-card.final_summary { border-left: 3px solid #7ed321; }
.agent-card.supervisor    { border-left: 3px solid #9b59b6; }

.agent-tag {
    display: inline-block;
    font-size: 10px;
    font-weight: 600;
    letter-spacing: 1.5px;
    text-transform: uppercase;
    padding: 2px 8px;
    border-radius: 3px;
    margin-bottom: 8px;
}

.tag-verification { background: #003d30; color: #00d4aa; }
.tag-coding        { background: #0a2040; color: #4a9eff; }
.tag-claims_prep   { background: #3d2600; color: #f5a623; }
.tag-denial_handler{ background: #3d0a0a; color: #e05c5c; }
.tag-final_summary { background: #1a3300; color: #7ed321; }
.tag-supervisor    { background: #1e0a3d; color: #9b59b6; }

.metric-box {
    background: #0f1829;
    border: 1px solid #1e3a5f;
    border-radius: 8px;
    padding: 14px 18px;
    text-align: center;
}

.metric-box .value {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 22px;
    font-weight: 600;
    color: #4a9eff;
}

.metric-box .label {
    font-size: 11px;
    letter-spacing: 1px;
    text-transform: uppercase;
    color: #5a7a9a;
    margin-top: 4px;
}

.status-badge {
    display: inline-block;
    padding: 4px 12px;
    border-radius: 4px;
    font-family: 'IBM Plex Mono', monospace;
    font-size: 12px;
    font-weight: 600;
    letter-spacing: 1px;
}

.status-complete { background: #1a3300; color: #7ed321; }
.status-needs_review { background: #3d2600; color: #f5a623; }
.status-in_progress { background: #0a2040; color: #4a9eff; }

h1 { font-family: 'IBM Plex Mono', monospace !important; color: #ffffff !important; }
h2, h3 { color: #c8d6e5 !important; }

.stTextArea textarea, .stTextInput input, .stSelectbox select {
    background-color: #0f1829 !important;
    color: #c8d6e5 !important;
    border-color: #1e3a5f !important;
    font-family: 'IBM Plex Mono', monospace !important;
    font-size: 13px !important;
}

.stButton button {
    background: linear-gradient(135deg, #1a3a6e, #0d2a5a);
    color: #4a9eff;
    border: 1px solid #4a9eff;
    border-radius: 6px;
    font-family: 'IBM Plex Mono', monospace;
    font-weight: 600;
    letter-spacing: 1px;
    transition: all 0.2s;
}
.stButton button:hover {
    background: #4a9eff;
    color: #000;
}

.header-mono {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 11px;
    color: #5a7a9a;
    letter-spacing: 2px;
    text-transform: uppercase;
    margin-bottom: 4px;
}

div[data-testid="stExpander"] {
    background: #0f1829;
    border: 1px solid #1e3a5f;
    border-radius: 8px;
}
</style>
""", unsafe_allow_html=True)


# ── Header ────────────────────────────────────────────────────────────────
st.markdown('<div class="header-mono">NEXUSRCM · REVENUE CYCLE MANAGEMENT</div>', unsafe_allow_html=True)
st.markdown("# 🏥 NexusRCM Agent")
st.markdown("**Persistent Multi-Agent Healthcare Administrative Automation** · Powered by MongoDB Atlas · LangGraph · Google GenAI")

st.divider()

# ── Session init ──────────────────────────────────────────────────────────
if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())
if "history" not in st.session_state:
    st.session_state.history = []
if "env_set" not in st.session_state:
    st.session_state.env_set = False


# ── Sidebar: Config ───────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### ⚙️ Configuration")

    google_key = st.text_input("Google API Key", type="password", placeholder="AIza...")
    mongo_uri = st.text_input("MongoDB URI", type="password",
                              placeholder="mongodb+srv://...",
                              value="mongodb+srv://aryan:techbro@cluster0.q72ahr.mongodb.net/?appName=Cluster0")
    voyage_key = st.text_input("Voyage API Key (optional)", type="password", placeholder="pa-...")

    if st.button("💾 Save Config"):
        os.environ["GOOGLE_API_KEY"] = google_key
        os.environ["MONGO_URI"] = mongo_uri
        if voyage_key:
            os.environ["VOYAGE_API_KEY"] = voyage_key
        st.session_state.env_set = True
        st.success("✅ Config saved")

    st.divider()
    st.markdown("### 🧵 Thread")
    st.code(st.session_state.thread_id[:20] + "...", language=None)
    if st.button("🔄 New Thread"):
        st.session_state.thread_id = str(uuid.uuid4())
        st.session_state.history = []
        st.rerun()

    st.divider()
    st.markdown("### 🌱 Seed Knowledge Base")
    if st.button("🚀 Seed KB (run once)"):
        with st.spinner("Seeding..."):
            try:
                from seed_kb import seed
                seed()
                st.success("✅ KB seeded!")
            except Exception as e:
                st.error(f"Error: {e}")

    st.divider()
    st.markdown("### 🏗️ Architecture")
    st.markdown("""
**Themes covered:**
- 🔄 **Prolonged Coordination** — MongoDB durable checkpoints survive restarts
- 🤝 **Multi-Agent Collaboration** — Supervisor routes 4 specialists
- 🔍 **Adaptive Retrieval** — Vector search → Voyage reranking
""")


# ── Main form ─────────────────────────────────────────────────────────────
col1, col2 = st.columns([3, 2])

with col1:
    st.markdown("### 📋 Encounter Input")
    patient_name = st.text_input("Patient Name", value="John Doe")
    payer = st.selectbox("Insurance Payer", ["Aetna", "UnitedHealth", "BCBS", "Medicare", "Medicaid", "Other"])

    patient_notes = st.text_area(
        "Clinical + Billing Notes",
        height=140,
        value="Patient John Doe presents with severe migraine, unresponsive to OTC treatment. Prescribed Sumatriptan 50mg. Follow-up in 2 weeks.",
    )

    encounter_id = st.text_input("Encounter ID (auto-generated if blank)", value="", placeholder="ENC-XXXXXX")

with col2:
    st.markdown("### 🚫 Denial Handling (optional)")
    denial_code = st.text_input("Denial Code", value="", placeholder="CO-11, CO-97, PR-1...")
    st.markdown("Leave blank if this is a new (non-denied) claim.")

    st.markdown("### 📊 Session Stats")
    mc1, mc2 = st.columns(2)
    with mc1:
        st.markdown(f"""
        <div class="metric-box">
            <div class="value">{len(st.session_state.history)}</div>
            <div class="label">Encounters</div>
        </div>""", unsafe_allow_html=True)
    with mc2:
        approved = sum(1 for h in st.session_state.history if h.get("status") == "complete")
        st.markdown(f"""
        <div class="metric-box">
            <div class="value">{approved}</div>
            <div class="label">Complete</div>
        </div>""", unsafe_allow_html=True)


# ── Run button ────────────────────────────────────────────────────────────
st.markdown("")
run_col, _ = st.columns([1, 3])
with run_col:
    run_clicked = st.button("▶ PROCESS ENCOUNTER", use_container_width=True)

if run_clicked:
    if not os.getenv("GOOGLE_API_KEY"):
        st.error("⚠️ Set your Google API Key in the sidebar first.")
    else:
        with st.spinner("🤖 Multi-agent pipeline running..."):
            try:
                from agents import run_encounter

                enc_id = encounter_id.strip() or None

                events = run_encounter(
                    patient_name=patient_name,
                    patient_notes=patient_notes,
                    payer=payer,
                    encounter_id=enc_id,
                    denial_code=denial_code.strip(),
                    thread_id=st.session_state.thread_id,
                )

                # Collect final state
                final_state = {}
                for ev in events:
                    for node_name, node_data in ev.items():
                        final_state.update(node_data)

                st.session_state.history.append({
                    "encounter_id": final_state.get("encounter_id", "?"),
                    "patient": patient_name,
                    "payer": payer,
                    "status": final_state.get("status", "complete"),
                    "events": events,
                    "final_state": final_state,
                    "timestamp": datetime.now().strftime("%H:%M:%S"),
                })

                st.success("✅ Encounter processed and checkpointed to MongoDB Atlas")

            except Exception as e:
                st.error(f"❌ Error: {e}")
                st.exception(e)


# ── Results ───────────────────────────────────────────────────────────────
if st.session_state.history:
    latest = st.session_state.history[-1]
    fs = latest.get("final_state", {})

    st.divider()
    st.markdown("## 📊 Latest Result")

    # Status badge
    status = fs.get("status", "in_progress")
    status_class = f"status-{status}"
    st.markdown(f'<span class="status-badge {status_class}">{status.upper().replace("_", " ")}</span>', unsafe_allow_html=True)
    st.markdown("")

    # Metrics row
    mc1, mc2, mc3, mc4 = st.columns(4)
    icd = fs.get("billing_codes", [])
    cpt = fs.get("cpt_codes", [])

    with mc1:
        st.markdown(f"""<div class="metric-box"><div class="value">{len(icd)}</div><div class="label">ICD-10 Codes</div></div>""", unsafe_allow_html=True)
    with mc2:
        st.markdown(f"""<div class="metric-box"><div class="value">{len(cpt)}</div><div class="label">CPT Codes</div></div>""", unsafe_allow_html=True)
    with mc3:
        pa = "YES" if fs.get("prior_auth_required") else "NO"
        st.markdown(f"""<div class="metric-box"><div class="value">{pa}</div><div class="label">Prior Auth</div></div>""", unsafe_allow_html=True)
    with mc4:
        md = len(fs.get("missing_docs", []))
        st.markdown(f"""<div class="metric-box"><div class="value">{md}</div><div class="label">Missing Docs</div></div>""", unsafe_allow_html=True)

    st.markdown("")

    # Agent outputs
    st.markdown("### 🤖 Agent Outputs")

    AGENT_LABELS = {
        "supervisor": ("SUPERVISOR", "supervisor"),
        "verification": ("VERIFICATION", "verification"),
        "coding": ("CODING AGENT", "coding"),
        "denial_handler": ("DENIAL HANDLER", "denial_handler"),
        "claims_prep": ("CLAIMS PREP", "claims_prep"),
        "final_summary": ("FINAL SUMMARY", "final_summary"),
    }

    for ev in latest.get("events", []):
        for node_name, node_data in ev.items():
            label, css_class = AGENT_LABELS.get(node_name, (node_name.upper(), "supervisor"))

            # Pick the best content to show
            content = ""
            if node_name == "verification":
                content = node_data.get("eligibility_summary", "")
            elif node_name == "coding":
                content = f"ICD-10: {node_data.get('billing_codes', [])}\nCPT: {node_data.get('cpt_codes', [])}\n\n{node_data.get('coding_rationale', '')}"
            elif node_name == "denial_handler":
                content = node_data.get("denial_resolution", "")
            elif node_name == "claims_prep":
                content = node_data.get("claim_packet", "")
            elif node_name == "final_summary":
                content = node_data.get("final_summary", "")
            elif node_name == "supervisor":
                content = f"Routing → {node_data.get('next_agent', '?')}"

            if content:
                st.markdown(f"""
                <div class="agent-card {css_class}">
                    <div class="agent-tag tag-{css_class}">{label}</div><br>
                    <pre style="margin:0;white-space:pre-wrap;font-size:12px;color:#c8d6e5;font-family:'IBM Plex Mono',monospace;">{content}</pre>
                </div>""", unsafe_allow_html=True)

    # Full claim packet
    if fs.get("claim_packet"):
        with st.expander("📄 Full Claim Packet"):
            st.markdown(fs["claim_packet"])

    if fs.get("denial_resolution"):
        with st.expander("⚖️ Appeal Strategy"):
            st.markdown(fs["denial_resolution"])

# ── History ───────────────────────────────────────────────────────────────
if len(st.session_state.history) > 1:
    st.divider()
    st.markdown("### 📜 Encounter History (this session)")
    for h in reversed(st.session_state.history[:-1]):
        status_class = f"status-{h.get('status', 'complete')}"
        st.markdown(
            f"- `{h['timestamp']}` — **{h['encounter_id']}** | {h['patient']} | {h['payer']} "
            f"<span class='status-badge {status_class}'>{h.get('status','?').upper()}</span>",
            unsafe_allow_html=True,
        )

# ── Footer ────────────────────────────────────────────────────────────────
st.divider()
st.markdown(
    '<div class="header-mono" style="text-align:center">NexusRCM · MongoDB Atlas Hackathon · Multi-Agent Healthcare RCM · 2025</div>',
    unsafe_allow_html=True,
)
