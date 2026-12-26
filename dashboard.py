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
from src.triage.casebook import operational_priority
from src.triage.resolution import recommend_resolution
from src.triage.platform_ui import (configuration, submission_form, show_tracking, render_tracking_page,
                                    manager_access, render_inbox, render_assignments, render_workers)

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
if "complaint_text" not in st.session_state:
    st.session_state.complaint_text = ""
if "last_case" not in st.session_state:
    st.session_state.last_case = None

try:
    platform_store, sandbox_mode, manager_hash = configuration()
except Exception:
    st.error("Platform configuration unavailable. Private mode requires the configured database and manager authentication.")
    st.stop()

with st.sidebar:
    st.title("Complaint AI")
    st.caption("Grievance triage workspace")
    page = st.radio("Workspace", ["New complaint", "Track complaint", "Manager inbox", "Work assignment", "Worker ratings", "Model evaluation"], label_visibility="collapsed")
    st.divider()
    options = ["Lightweight text ML"]
    if os.getenv("COMPLAINT_ENABLE_NEURAL") == "1":
        options.append("Original neural multimodal")
    mode = st.selectbox("Inference engine", options)
    st.caption("Public demo: Whisper tiny for audio/video, Tesseract OCR for written images, and locally fitted text ML. Full MiniLM/FAISS neural mode remains available locally.")
    st.divider()
    if sandbox_mode:
        st.warning("Public fictional sandbox · shared demo database")
        st.caption("Do not enter real names, phone numbers, addresses or identifying media. All saved citizen identities and worker profiles are fictional. Demo records may reset on redeploy.")
    else:
        st.caption("Private deployment · use only authorized complaint data.")
    st.caption("Prototype, not an official emergency-dispatch service.")

try:
    engine = load_sparse_v2() if mode == "Lightweight text ML" else load_neural_v2()
except Exception:
    st.error("Selected model could not load. Complete the documented local model setup or choose the lightweight text engine.")
    st.stop()


def render_evidence(result):
    effective, signals = operational_priority(result)
    gated = result["policy"]["needs_review"] or bool(signals)
    if gated:
        st.warning("Manual review required before assignment.")
    else:
        st.success("AI recommendation ready for manager review and assignment.")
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
    if reasons:
        for item in reasons:
            st.write("• " + item)
    if result.get("terms"):
        st.markdown("**Model evidence: positive word contributions**")
        st.write(" · ".join(result["terms"]))
    with st.expander("AI reference examples (synthetic training data)", expanded=False):
        st.caption("These are model references, not other citizens' submissions. Actual matching reports appear after complaint submission.")
        for row in result["similar"]:
            with st.container(border=True):
                st.write(row["text"])
                st.caption(f"{row['department']} · Similarity {row['similarity']:.0%}")
                if row.get("eta_days") is not None:
                    st.write(f"Reference resolution estimate: {float(row['eta_days']):.1f} days")

def select_example():
    selected = st.session_state.example_choice
    if EXAMPLES[selected]:
        st.session_state.complaint_text = EXAMPLES[selected]
        st.session_state.pop("media_processed", None)
        st.session_state.pop("analysis", None)

if page == "New complaint":
    st.title("New complaint")
    st.caption("Describe or upload your complaint, review the AI recommendation, then submit it to the manager.")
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
                st.session_state.analysis = {"key": (engine.model_id, input_type, signature, text.strip()), "result": result, "created": None}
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
            render_evidence(analysis["result"])
            if analysis["created"]:
                if st.session_state.get("track_ticket") == analysis["created"] and st.session_state.get("track_secret"):
                    show_tracking(platform_store, analysis["created"], st.session_state.track_secret, show_secret=True)
                else:
                    st.info("Complaint already submitted. Open Track complaint with your saved private code.")
            else:
                ticket = submission_form(platform_store, sandbox_mode, analysis["result"], input_type)
                if ticket:
                    analysis["created"] = ticket
                    st.session_state.last_case = ticket
                    st.rerun()

elif page == "Track complaint":
    render_tracking_page(platform_store)

elif page in ("Manager inbox", "Work assignment", "Worker ratings"):
    if manager_access(sandbox_mode, manager_hash):
        try:
            if page == "Manager inbox":
                render_inbox(platform_store)
            elif page == "Work assignment":
                render_assignments(platform_store)
            else:
                render_workers(platform_store)
        except Exception:
            # Do not log complaint contact details or database credentials.
            st.error("The manager workspace could not complete the operation. Refresh and retry.")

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

