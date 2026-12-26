"""Complaint Auto-Routing System — triage and case management dashboard."""
import os
import json
from datetime import datetime
import pandas as pd
import streamlit as st

from src.triage.engine import SparseTriageEngine, DEPARTMENTS, MAX_TEXT
from src.triage.casebook import create_case, transition, sla_state, metrics, operational_priority

st.set_page_config(page_title="Complaint Auto-Routing AI", layout="wide", page_icon="📋")
st.markdown("""
<style>
[data-testid="stMetric"] {border:1px solid rgba(125,145,170,.25);border-radius:12px;padding:12px 16px;}
[data-testid="stMainBlockContainer"] {max-width:1200px;padding-top:2.2rem;}
[data-testid="stSidebar"] {border-right:1px solid rgba(125,145,170,.2);}
</style>
""", unsafe_allow_html=True)

@st.cache_resource(show_spinner="Training the reproducible text models…")
def load_sparse():
    return SparseTriageEngine()

@st.cache_resource(show_spinner="Loading original neural artifacts…")
def load_neural():
    from src.triage.neural import NeuralTriageEngine
    return NeuralTriageEngine()

EXAMPLES = {
    "Choose an example": "",
    "Water supply": "Water supply has been disrupted in our residential colony for three days.",
    "Electricity — urgent review": "The transformer is sparking near the market and there are exposed wires.",
    "Road maintenance": "There are large potholes on Gandhi Road and the asphalt is damaged.",
    "Sanitation": "Garbage has not been collected for three days in our residential colony.",
    "Outside supported categories": "My mobile phone cannot connect to the internet and the app keeps crashing.",
}
if "casebook" not in st.session_state:
    st.session_state.casebook = []
if "complaint_text" not in st.session_state:
    st.session_state.complaint_text = ""
if "last_case" not in st.session_state:
    st.session_state.last_case = None

with st.sidebar:
    st.title("Complaint AI")
    st.caption("Grievance triage workspace")
    page = st.radio("Workspace", ["New complaint", "Case queue", "Operations", "Model evaluation"], label_visibility="collapsed")
    st.divider()
    options = ["Lightweight text ML"]
    if os.getenv("COMPLAINT_ENABLE_NEURAL") == "1":
        options.append("Original neural multimodal")
    mode = st.selectbox("Inference engine", options)
    st.caption("Public demo: locally fitted sparse ML. Original multilingual MiniLM, Whisper and FAISS engine is available with the full local setup.")
    st.divider()
    st.caption("Use fictional complaints only. This is a prototype, not an official government reporting or emergency-dispatch service.")
    st.caption("Cases and feedback stay in this browser session's application state; they are not a durable database. Export before leaving.")

try:
    engine = load_sparse() if mode == "Lightweight text ML" else load_neural()
except Exception:
    st.error("Selected model could not load. Complete the documented local model setup or choose the lightweight text engine.")
    st.stop()

cases = st.session_state.casebook

def render_evidence(result, duplicates=()):
    effective, signals = operational_priority(result)
    gated = result["policy"]["needs_review"] or bool(duplicates) or bool(signals)
    if gated:
        st.warning("Human review required before assignment.")
    else:
        st.success("Eligible for assignment within this demonstration.")
    st.subheader("AI recommendation")
    a, b, c = st.columns(3)
    a.metric("Suggested officer", result["department"])
    b.metric("Operational priority", effective, help="An urgency-term rule can elevate priority for human review.")
    c.metric("Predicted resolution", f"{result['eta_days']:.1f} days", help="Synthetic-data estimate, not a service guarantee.")
    st.caption(f"Routing model score: {result['route_score']:.1%} · Priority model: {result['priority']} ({result['priority_score']:.1%}) · Inference: {result['latency_ms']:.1f} ms")
    st.markdown("**Top department candidates**")
    for candidate in result["candidates"]:
        st.progress(float(candidate["score"]), text=f"{candidate['department']} — {candidate['score']:.1%}")
    st.caption("These are uncalibrated model scores, not probabilities of a successful resolution.")
    reasons = list(result["policy"]["reasons"])
    if signals:
        reasons.append("Urgency terms: " + ", ".join(signals))
    if duplicates:
        reasons.append("Possible duplicate in the current session; do not automatically close.")
    if reasons:
        for item in reasons:
            st.write("• " + item)
    if result.get("terms"):
        st.markdown("**Model evidence: positive word contributions**")
        st.write(" · ".join(result["terms"]))
    st.markdown("**Similar reference complaints**")
    st.caption("Synthetic training records only · " + result["similarity_kind"])
    for row in result["similar"]:
        with st.container(border=True):
            st.write(row["text"])
            st.caption(f"{row['department']} · similarity {row['similarity']:.2f}")
    if duplicates:
        st.markdown("**Possible duplicates in your queue**")
        for duplicate in duplicates:
            st.write(f"{duplicate['case_id']} — similarity {duplicate['similarity']:.2f}")

def select_example():
    selected = st.session_state.example_choice
    if EXAMPLES[selected]:
        st.session_state.complaint_text = EXAMPLES[selected]

if page == "New complaint":
    st.title("New complaint")
    st.caption("Analyze a complaint, review the model evidence, then create an auditable case.")
    left, right = st.columns([0.95, 1.05], gap="large")
    with left:
        st.subheader("Complaint intake")
        input_type = "Text"
        if mode == "Original neural multimodal":
            input_type = st.radio("Input channel", ["Text", "Audio", "Video"], horizontal=True)
        if input_type == "Text":
            st.selectbox("Try a synthetic example", list(EXAMPLES), key="example_choice", on_change=select_example)
        else:
            extensions = ["wav", "mp3", "m4a", "ogg", "flac"] if input_type == "Audio" else ["mp4", "mov", "webm"]
            file = st.file_uploader("Upload recording (max 20 MB)", type=extensions)
            if st.button("Transcribe recording", disabled=file is None):
                try:
                    with st.spinner("Transcribing locally with Whisper…"):
                        st.session_state.complaint_text = engine.transcribe(file.getvalue(), file.name, input_type)
                    st.success("Transcript ready. Verify the text before analysis.")
                except Exception:
                    st.error("Transcription failed. Check file, Whisper and FFmpeg installation.")
        text = st.text_area("Complaint text / reviewed transcript", key="complaint_text", height=180, max_chars=MAX_TEXT,
                            placeholder="Describe the problem, location context, duration and urgency. Avoid personal identifiers.")
        if st.button("Analyze complaint", type="primary", use_container_width=True):
            st.session_state.pop("analysis", None)
            try:
                result = engine.predict(text)
                duplicates = engine.find_duplicates(result["text"], cases)
                st.session_state.analysis = {"key": (engine.model_id, input_type, text.strip()), "result": result, "duplicates": duplicates, "created": None}
            except ValueError as exc:
                st.warning(str(exc))
            except Exception:
                st.error("Inference failed. No simulated prediction was substituted.")
        if st.session_state.last_case:
            st.caption("Last created case: " + st.session_state.last_case)
    with right:
        analysis = st.session_state.get("analysis")
        if not analysis or analysis["key"] != (engine.model_id, input_type, text.strip()):
            st.info("Your AI triage report will appear here after analysis.")
        else:
            render_evidence(analysis["result"], analysis["duplicates"])
            if analysis["created"]:
                st.success("Case created: " + analysis["created"] + ". Open Case queue to manage it.")
            elif len(cases) >= 100:
                st.warning("Session capacity reached (100 cases). Export from Operations.")
            elif st.button("Create complaint case", type="primary", use_container_width=True):
                result = analysis["result"]
                duplicates = engine.find_duplicates(result["text"], cases)
                new = create_case(result, duplicates, input_type=input_type)
                cases.append(new)
                analysis["created"] = new["id"]
                st.session_state.last_case = new["id"]
                st.rerun()

elif page == "Case queue":
    st.title("Case queue")
    st.caption("Approve, reassign, start and resolve prototype cases. Every change records an audit event.")
    if not cases:
        st.info("No cases yet. Analyze a complaint and create a case from New complaint.")
    else:
        m = metrics(cases)
        cols = st.columns(4)
        for col, label, value in zip(cols, ["Needs review", "Active", "Resolved", "Overdue"], [m["review"], m["active"], m["resolved"], m["overdue"]]):
            col.metric(label, value)
        f1, f2 = st.columns(2)
        status_filter = f1.selectbox("Status", ["All", "Needs review", "Assigned", "In progress", "Resolved"])
        department_filter = f2.selectbox("Department", ["All", "Unassigned"] + DEPARTMENTS)
        filtered = [c for c in reversed(cases) if (status_filter == "All" or c["status"] == status_filter)
                    and (department_filter == "All" or (c["department"] or "Unassigned") == department_filter)]
        if not filtered:
            st.info("No cases match your filters.")
        else:
            rows = [{"Case ID": c["id"], "Department": c["department"] or "Unassigned",
                     "Priority": c["priority"], "Status": c["status"], "SLA": sla_state(c)} for c in filtered]
            st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
            ticket = st.selectbox("Open case", [c["id"] for c in filtered])
            case = next(c for c in cases if c["id"] == ticket)
            st.subheader(ticket)
            st.text(case["text"])
            st.caption(f"Created {case['created']} UTC · Demo SLA due {case['due']} UTC · {sla_state(case)}")
            if case["review_reasons"]:
                st.warning("Review reasons: " + "; ".join(case["review_reasons"]))
            allowed = {"Needs review": ["Approve assignment", "Assign different department"],
                       "Assigned": ["Start work", "Assign different department"],
                       "In progress": ["Resolve", "Assign different department"], "Resolved": ["Reopen"]}
            action = st.selectbox("Case action", allowed[case["status"]], key=f"action-{ticket}-{case['status']}")
            dept = None
            if action in ("Approve assignment", "Assign different department"):
                recommended = case["prediction"]["department"]
                dept = st.selectbox("Responsible officer", DEPARTMENTS, index=DEPARTMENTS.index(recommended), key=f"dept-{ticket}")
                if action == "Approve assignment" and dept != recommended:
                    st.caption("Choosing another officer is a reassignment and requires a reason.")
                    action = "Assign different department"
            note = st.text_area("Action / resolution note", max_chars=500, key=f"note-{ticket}-{case['status']}")
            if st.button("Apply case action", type="primary"):
                try:
                    updated = transition(case, action, department=dept, note=note)
                except ValueError as exc:
                    st.warning(str(exc))
                else:
                    cases[cases.index(case)] = updated
                    st.rerun()
            st.markdown("**Audit trail**")
            st.dataframe(pd.DataFrame(case["events"]), hide_index=True, use_container_width=True)
            with st.expander("Original model evidence"):
                render_evidence(case["prediction"], case["duplicates"])

elif page == "Operations":
    st.title("Operations overview")
    st.caption("Current session only — these counts reflect actual demo cases, not fabricated service metrics.")
    summary = metrics(cases)
    cols = st.columns(5)
    for col, (name, value) in zip(cols, summary.items()):
        col.metric(name.title(), value)
    if cases:
        table = pd.DataFrame([{"Department": c["department"] or "Unassigned", "Status": c["status"], "Priority": c["priority"]} for c in cases])
        a, b = st.columns(2)
        with a:
            st.subheader("Department workload")
            st.bar_chart(table["Department"].value_counts())
        with b:
            st.subheader("Priority distribution")
            st.bar_chart(table["Priority"].value_counts())
        overdue = [c for c in cases if sla_state(c) == "Overdue — escalate"]
        if overdue:
            st.warning("SLA escalation candidates: " + ", ".join(c["id"] for c in overdue))
        else:
            st.info("No overdue open cases.")
        st.download_button("Export cases and audit trail (JSON)", data=json.dumps(cases, indent=2), file_name="complaint_cases.json", mime="application/json")
    else:
        st.info("Create a case to populate operational analytics.")
    st.caption("Demo SLA targets: high 24h, medium 72h, low 168h. These are configurable policy assumptions, distinct from predicted ETA. Overdue status is calculated when the dashboard runs; no alerts are sent.")

else:
    st.title("Model evaluation")
    st.caption("Reproducible synthetic benchmark; model weights and evaluation data are generated locally.")
    if mode != "Lightweight text ML":
        st.info("Original neural artifacts have their own historical evaluation. This grouped benchmark measures only the lightweight model.")
        engine = load_sparse()
    measured = engine.metrics
    a, b, c = st.columns(3)
    a.metric("Training examples", f"{measured['training_samples']:,}")
    b.metric("Held-out test examples", f"{measured['test']['samples']:,}")
    c.metric("Training templates", measured["training_templates"])
    st.markdown("**Template-held-out classification and regression**")
    rows = []
    for split in ("validation", "test"):
        r = measured[split]
        rows.append({"Split": split.title(), "Templates": r["templates"], "Samples": r["samples"],
                     "Route accuracy": f"{r['route_accuracy']:.1%}", "Route macro F1": f"{r['route_macro_f1']:.3f}",
                     "Priority macro F1": f"{r['priority_macro_f1']:.3f}", "ETA MAE (days)": f"{r['eta_mae_days']:.2f}",
                     "Gate coverage": f"{r['auto_route_coverage']:.1%}", "Accepted accuracy": f"{r['accepted_accuracy']:.1%}" if r["accepted_accuracy"] is not None else "N/A"})
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    st.caption("Gate chosen with validation templates only. Coverage and accepted accuracy measure the model-score gate without case-specific urgency/duplicate rules. No real-world generalization is established.")
    st.write("Selected gate:", measured["gate_thresholds"])
    st.subheader("Test routing confusion matrix")
    st.caption("Rows are actual departments. Columns are model predictions.")
    st.dataframe(pd.DataFrame(measured["test"]["confusion_matrix"], index=DEPARTMENTS, columns=DEPARTMENTS), use_container_width=True)
    st.subheader("Engineering")
    st.markdown("Word and character TF-IDF · Logistic regression for routing and priority · Ridge regression for ETA · cosine retrieval · validation-selected review gate · local linear contributions · auditable workflow.")
    st.caption("The original local neural mode uses multilingual MiniLM, the original officer and priority classifiers, ETA model, FAISS and Whisper transcription. Its multilingual or media performance is not measured by this benchmark.")
