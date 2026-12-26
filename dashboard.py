"""Complaint Auto-Routing System — triage and case management dashboard."""
import os
# Constrain native numerical libraries on shared CPU hosting before imports.
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "OMP_THREAD_LIMIT"):
    os.environ[name] = "1"
import logging
import json
import hashlib
import tempfile
from datetime import datetime
import pandas as pd
import streamlit as st
from threadpoolctl import threadpool_limits

from src.triage.engine import SparseTriageEngine, DEPARTMENTS, MAX_TEXT
from src.triage.media import (load_image, ocr_image, synthetic_image, synthetic_audio,
                              load_whisper, transcribe_recording, normalize_recording)
from src.triage.casebook import create_case, transition, sla_state, metrics, operational_priority, related_case_details
from src.triage.resolution import recommend_resolution

st.set_page_config(page_title="Complaint Auto-Routing AI", layout="wide", page_icon="📋")
st.markdown("""
<style>
[data-testid="stMetric"] {border:1px solid rgba(125,145,170,.25);border-radius:12px;padding:12px 16px;}
[data-testid="stMainBlockContainer"] {max-width:1200px;padding-top:2.2rem;}
[data-testid="stSidebar"] {border-right:1px solid rgba(125,145,170,.2);}
</style>
""", unsafe_allow_html=True)

@st.cache_resource(show_spinner="Training the reproducible text models…")
def load_sparse_v2():
    with threadpool_limits(limits=1):
        return SparseTriageEngine()

@st.cache_resource(show_spinner="Loading original neural artifacts…")
def load_neural_v2():
    from src.triage.neural import NeuralTriageEngine
    return NeuralTriageEngine()

@st.cache_resource(show_spinner="Loading multilingual Whisper tiny (initial download may take a minute)…")
def load_media_whisper():
    return load_whisper()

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
    st.caption("Public demo: Whisper tiny for audio/video, Tesseract OCR for written images, and locally fitted text ML. Full MiniLM/FAISS neural mode remains available locally.")
    st.divider()
    st.caption("Use fictional complaints only. This is a prototype, not an official government reporting or emergency-dispatch service.")
    st.caption("Cases and feedback stay in this browser session's application state; they are not a durable database. Export before leaving.")

try:
    engine = load_sparse_v2() if mode == "Lightweight text ML" else load_neural_v2()
except Exception:
    st.error("Selected model could not load. Complete the documented local model setup or choose the lightweight text engine.")
    st.stop()

cases = st.session_state.casebook

def render_evidence(result, duplicates=(), related=()):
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
    c.metric("Resolution ETA", f"{result['eta_days']:.1f} days", help="Model-predicted duration; not a service guarantee.")
    st.caption("ETA is a model estimate derived from training data, not a confirmed date or actual resolution time.")
    if result["policy"]["needs_review"]:
        st.warning("The department and ETA are provisional until a human reviews this complaint.")
    if signals:
        st.warning("Potential safety/urgency issue: escalate promptly to the appropriate service; do not wait for the resolution ETA.")
    plan = recommend_resolution(result)
    st.markdown("### Recommended solution")
    st.markdown("**" + plan["title"] + "**")
    for index, step in enumerate(plan["steps"], 1):
        st.write(f"{index}. {step}")
    st.caption("Suggested officer actions · " + plan["source"] + " · not a confirmed repair or dispatch.")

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
    st.markdown("### Similar previous complaints")
    history = related_case_details(related, cases)
    if history:
        st.caption("Previously submitted cases in this session · ranked by similarity.")
        for row in history:
            with st.container(border=True):
                st.markdown(f"**{row['case_id']} · {row['status']}**")
                st.text(row["text"])
                st.caption(f"{row['department']} · Similarity {row['similarity']:.0%} · Original ETA {row['eta_days']:.1f} days")
                if row["actual_days"] is not None:
                    hours = row["actual_days"] * 24
                    st.write(f"Recorded time to resolution: {hours:.1f} hours" if hours < 24 else f"Recorded time to resolution: {row['actual_days']:.1f} days")
                if row["resolution_note"]:
                    st.text("Recorded resolution: " + row["resolution_note"])
    else:
        st.info("No sufficiently similar previous submissions in this session yet.")
    st.markdown("**Similar reference complaints**")
    st.caption("Generated/synthetic reference data by default; not verified past municipal records · " + result["similarity_kind"])
    for row in result["similar"]:
        with st.container(border=True):
            st.markdown(f"**Reference #{row['case_id']}**")
            st.text(row["text"])
            st.caption(f"{row['department']} · Similarity {row['similarity']:.0%}")
            if row.get("eta_days") is not None:
                st.write(f"Reference resolution estimate: {float(row['eta_days']):.1f} days")
    if duplicates:
        st.markdown("**Possible duplicates in your queue**")
        for duplicate in duplicates:
            st.write(f"{duplicate['case_id']} — similarity {duplicate['similarity']:.2f}")

def select_example():
    selected = st.session_state.example_choice
    if EXAMPLES[selected]:
        st.session_state.complaint_text = EXAMPLES[selected]
        st.session_state.pop("media_processed", None)
        st.session_state.pop("analysis", None)

if page == "New complaint":
    st.title("New complaint")
    st.caption("Analyze a complaint, review the model evidence, then create an auditable case.")
    left, right = st.columns([0.95, 1.05], gap="large")
    with left:
        st.subheader("Complaint intake")
        st.selectbox("Try a synthetic text complaint", list(EXAMPLES), key="example_choice", on_change=select_example)
        st.markdown("**Upload complaint evidence**")
        st.caption("Choose one file: a written complaint image, a voice recording, or a video with speech. If the image shows an incident rather than written text, describe what happened.")
        image_file = st.file_uploader("Image / photo complaint", type=["jpg", "jpeg", "png", "webp"], key="complaint_image")
        audio_file = st.file_uploader("Audio complaint", type=["wav", "mp3", "ogg", "m4a", "flac", "aac", "opus"], key="complaint_audio")
        video_file = st.file_uploader("Video complaint", type=["mp4", "mov", "webm", "mkv", "avi"], key="complaint_video")
        uploads = [(kind, file) for kind, file in [("Image", image_file), ("Audio", audio_file), ("Video", video_file)] if file is not None]
        selected_kind = uploads[0][0] if len(uploads) == 1 else None
        selected_file = uploads[0][1] if len(uploads) == 1 else None
        selected_data = selected_file.getvalue() if selected_file is not None else None
        signature = (selected_kind, hashlib.sha256(selected_data).hexdigest()) if selected_data is not None else None
        image_error = False
        if selected_kind == "Image":
            try:
                st.image(load_image(selected_data), caption="Uploaded complaint image", width=300)
            except ValueError as exc:
                st.error(str(exc))
                image_error = True
        if len(uploads) > 1:
            st.warning("Choose only one uploaded file at a time for intake.")
        ocr_lang = "eng"
        if selected_kind == "Image":
            ocr_lang = st.selectbox("OCR language", ["eng", "tel", "hin", "eng+tel", "eng+hin"], format_func=lambda s: {"eng":"English","tel":"Telugu","hin":"Hindi","eng+tel":"English + Telugu","eng+hin":"English + Hindi"}[s])
        if selected_kind in ("Audio", "Video"):
            st.caption("Up to the first 120 seconds of the speech track will be processed. Public Whisper mode translates to English for the English text classifier.")
        if st.button("Extract complaint text from file", disabled=selected_file is None or image_error, use_container_width=True):
            st.session_state.pop("analysis", None)
            st.session_state.pop("media_processed", None)
            try:
                with st.spinner("Extracting actual complaint content…"):
                    if selected_kind == "Image":
                        extracted = ocr_image(selected_data, ocr_lang)
                        source = "Image OCR"
                    elif mode == "Original neural multimodal":
                        with tempfile.TemporaryDirectory(prefix="complaint-neural-") as folder:
                            path = normalize_recording(selected_data, selected_file.name, selected_kind, folder)
                            speech = engine.pipe._get_audio_processor().transcribe(str(path))
                        extracted = speech["text"]
                        source = selected_kind + " — original Whisper"
                    else:
                        speech = transcribe_recording(load_media_whisper(), selected_data, selected_file.name, selected_kind, english=True)
                        extracted = speech["text"]
                        source = selected_kind + " — Whisper English transcript"
                        st.caption("Detected spoken language: " + speech["language"])
                if extracted.strip():
                    st.session_state.complaint_text = extracted[:MAX_TEXT]
                    st.session_state.media_processed = {"signature": signature, "source": source}
                    st.success("Extracted text ready. Review and edit it before analysis.")
                elif selected_kind == "Image":
                    st.info("No readable text was found. Describe the incident manually; the image can accompany the description.")
                else:
                    st.warning("No intelligible speech was extracted. Try a clearer recording or enter text.")
            except (ValueError, RuntimeError) as exc:
                st.error(str(exc))
            except Exception as exc:
                logging.exception("Media extraction failed")
                st.error(f"Media extraction failed ({type(exc).__name__}). Check the decoder or initial model download; no transcript was substituted.")
        with st.expander("Try sample image or audio without uploading"):
            st.caption("These synthetic examples actually run OCR or speech recognition.")
            pic, voice = st.columns(2)
            if pic.button("Run image sample", disabled=bool(uploads), use_container_width=True):
                try:
                    sample = synthetic_image()
                    extracted = ocr_image(sample)
                    st.image(load_image(sample), caption="Synthetic written complaint")
                    if not extracted.strip():
                        raise ValueError("Sample image contained no readable text.")
                    st.session_state.complaint_text = extracted
                    st.session_state.media_processed = {"signature": None, "source": "Image OCR — synthetic sample"}
                    st.session_state.pop("analysis", None)
                    st.success("Image OCR completed.")
                except (ValueError, RuntimeError) as exc:
                    st.error(str(exc))
                except Exception as exc:
                    logging.exception("Sample OCR failed")
                    st.error(f"Sample OCR failed ({type(exc).__name__}): {exc}")
            if voice.button("Run audio sample", disabled=bool(uploads), use_container_width=True):
                try:
                    sample = synthetic_audio()
                    st.audio(sample, format="audio/wav")
                    with st.spinner("Transcribing synthetic audio…"):
                        speech = transcribe_recording(load_media_whisper(), sample, "sample.wav", "Audio", english=True)
                    if not speech["text"].strip():
                        raise ValueError("Sample audio contained no recognized speech.")
                    st.session_state.complaint_text = speech["text"]
                    st.session_state.media_processed = {"signature": None, "source": "Audio — synthetic Whisper sample"}
                    st.session_state.pop("analysis", None)
                    st.success("Audio speech recognition completed.")
                except (ValueError, RuntimeError) as exc:
                    st.error(str(exc))
                except Exception as exc:
                    logging.exception("Sample speech recognition failed")
                    st.error(f"Sample speech recognition failed ({type(exc).__name__}). No transcript was substituted.")
        processed = st.session_state.get("media_processed")
        if selected_kind and processed and processed.get("signature") == signature:
            input_type = processed["source"]
        elif selected_kind == "Image" and not image_error:
            input_type = "Image + manual description"
        elif not uploads and processed and processed.get("signature") is None:
            input_type = processed["source"]
        else:
            input_type = "Text"
        media_ready = len(uploads) <= 1 and not image_error and (
            selected_kind not in ("Audio", "Video") or (processed is not None and processed.get("signature") == signature)
        )
        if not media_ready:
            st.caption("Extract the selected audio/video text first, or remove the upload to use text input.")
        st.caption("Input source: " + input_type)
        text = st.text_area("Complaint text / reviewed transcript", key="complaint_text", height=160, max_chars=MAX_TEXT,
                            placeholder="Describe the problem, location context, duration and urgency. Avoid personal identifiers.")
        if mode == "Lightweight text ML":
            st.caption("The public classifier is English-oriented. Review the OCR/transcript in English before routing.")
        if st.button("Analyze complaint", type="primary", use_container_width=True, disabled=not media_ready):
            st.session_state.pop("analysis", None)
            try:
                result = engine.predict(text)
                related = engine.find_related(result["text"], cases)
                duplicates = engine.find_duplicates(result["text"], cases)
                st.session_state.analysis = {"key": (engine.model_id, input_type, signature, text.strip()), "result": result, "duplicates": duplicates, "related": related, "created": None}
            except ValueError as exc:
                st.warning(str(exc))
            except Exception as exc:
                logging.error("Inference failed (%s)", type(exc).__name__, exc_info=True)
                st.error(f"Inference failed ({type(exc).__name__}). No simulated prediction was substituted.")
        if st.session_state.last_case:
            st.caption("Last created case: " + st.session_state.last_case)
    with right:
        analysis = st.session_state.get("analysis")
        if not analysis or analysis["key"] != (engine.model_id, input_type, signature, text.strip()):
            st.info("Upload a photo, audio or video, or enter text. Your AI triage report will appear here after analysis.")
        else:
            render_evidence(analysis["result"], analysis["duplicates"], analysis.get("related", ()))
            if analysis["created"]:
                st.success("Case created: " + analysis["created"] + ". Open Case queue to manage it.")
            elif len(cases) >= 100:
                st.warning("Session capacity reached (100 cases). Export from Operations.")
            elif st.button("Create complaint case", type="primary", use_container_width=True):
                result = analysis["result"]
                duplicates = engine.find_duplicates(result["text"], cases)
                new = create_case(result, duplicates, input_type=input_type, related=analysis.get("related", ()))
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
                render_evidence(case["prediction"], case["duplicates"], case.get("related", ()))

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
        engine = load_sparse_v2()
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
    st.caption("Media intake uses OCR or Whisper to produce reviewed text. The original local neural mode uses multilingual MiniLM, the original officer and priority classifiers, ETA model, FAISS and original Whisper transcription. Neither OCR nor speech recognition performance is measured by this text-classifier benchmark.")

