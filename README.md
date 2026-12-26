# AI Complaint Auto-Routing System — Streamlit demo

This deployment branch uses the lightweight routing engine with real multimodal intake (Whisper tiny and Tesseract). For the full local neural/audio/video setup, see [main](https://github.com/udaykiran1402/ai-complaint-routing-system/tree/main).

**Multimodal grievance triage · supervised NLP · confidence-aware routing · human review · case operations**

A decision-support prototype for municipal/public-service complaints. Convert a complaint into a proposed responsible officer, priority, estimated resolution time and similar evidence; then create and manage a case with a traceable audit trail. It is not an official grievance portal or emergency dispatch service.

**Live demo:** [Open Complaint Auto-Routing AI](https://complaint-routing-udaykiran.streamlit.app/)

## Shared grievance platform

The updated public portfolio sandbox supports shared complaint intake, anonymized reports from other residents of the same demo locality, a manager inbox, skill-based worker assignment, customer tracking with a private code, and verified-completion feedback. It uses a shared SQLite sandbox containing fictional identities only. Private mode requires a TLS PostgreSQL database and a configured manager password hash. See [PLATFORM.md](PLATFORM.md) for the end-to-end workflow, privacy model, setup and limitations.

## Two inference modes

| | Lightweight public demo | Original local neural pipeline |
|---|---|---|
| Input | Text, written complaint image (OCR), audio and video (speech track) | Text, written complaint image, audio, video |
| Representation | Word + character TF-IDF | Multilingual MiniLM sentence embeddings |
| Routing | Logistic regression | Original logistic regression |
| Priority | Logistic regression + review policy | Original random forest + review policy |
| ETA | Ridge regression | Original ETA regressor |
| Retrieval | Sparse cosine similarity | FAISS cosine similarity |
| Media | Multilingual Whisper tiny (CPU int8, English transcript), Tesseract OCR | Original Whisper with FFmpeg; Tesseract OCR |
| External AI inference API | None | None after model setup |

The new dashboard supports the lightweight model and, with the full artifacts installed, the original neural engine. The deployed demo avoids the heavier MiniLM and original Whisper base weights, but performs real media extraction using CPU-int8 Whisper tiny and OCR. No fake neural outputs are substituted if model loading fails.

## Architecture

```mermaid
flowchart LR
  A[Text] --> C[Validated complaint text]
  B[Audio or video] --> W[Whisper and FFmpeg]
  P[Written complaint image] --> O[Tesseract OCR]
  O --> C
  W --> C
  C --> D[TF-IDF or MiniLM]
  D --> E[Officer classifier]
  D --> F[Priority classifier]
  D --> G[ETA regressor]
  D --> H[Cosine or FAISS retrieval]
  E --> I[Ranked candidates and review gate]
  F --> I
  G --> I
  H --> I
  I --> J[Session duplicate and urgency checks]
  J --> K[Human review or demo assignment]
  K --> L[Case lifecycle and SLA dashboard]
```

## Multimodal complaint intake

The front page includes separate upload controls for an image, audio and video as well as text. Choose one uploaded file, extract its text, then review and edit the transcript before routing. Image OCR extracts visible printed text in English, Telugu or Hindi; it is not scene recognition or a pothole detector. For a photo with no readable text, enter a description of the incident. Audio and video use the speech track; no visual video frame classification is claimed. The hosted engine uses multilingual Whisper tiny with int8 CPU inference, downloading weights once if needed and translating speech to English for the public classifier. The original local neural mode uses the original Whisper adapter. Uploads are capped at 20 MB; audio processing covers up to the first 120 seconds; raw media is not retained in cases. Synthetic image and audio samples perform actual OCR/transcription rather than returning preset text. The public routing model remains English-oriented.

## Resolution recommendations and similar cases

The complaint result reports the predicted responsible officer, priority, resolution ETA in days, and an issue-specific suggested action plan from transparent department/keyword playbooks. Low-confidence complaints receive manual-triage guidance rather than a definitive repair instruction. Urgency checks remain separate; never wait for an ETA in a hazardous situation.

The grievance platform retrieves reports from other contacts with the same issue classification and locality, showing dates and case status without revealing their names, phone numbers, exact addresses or raw complaint text. The training reference examples remain separately labeled synthetic. Demo manager actions and ratings are persisted only in the fictional sandbox, and hosting restarts may reset it. No actual dispatch is performed.

## Engineering features

- Eight officer categories: water, electricity, roads, sanitation, building inspection, noise, public health and parks.
- Top-three officer candidates, uncalibrated model scores, positive linear word contributions (sparse model), retrieval evidence and measured per-request inference latency.
- Model-score gate based on maximum score, top-two margin and nearest reference similarity. Lightweight thresholds selected using only held-out validation templates, maximizing coverage at a target validation selective accuracy of at least 95% when possible.
- Separate urgency-term policy raises the operational priority and requires human review; a possible duplicate against the current case queue also requires review. No complaints are silently merged or discarded.
- Case ID and private tracking code, manager inbox, skilled-worker assignment, work status and verification, and customer ratings.
- Shared task history, worker completion and timeliness rates, rework counts and customer rating averages; private database configuration available.

## Reproduced evaluation — lightweight ML

The original generator was extended with authored synthetic phrase templates, then grouped by template before train/validation/test generation, preserving distinct template families across the three splits. Seed 42; 24 variants per template. The vectorizer, classifiers and regressor are fitted on training only; the routing gate is chosen on validation only. These are development-set synthetic results, not an independent real-world benchmark.

| Metric | Validation | Grouped test |
|---|---:|---:|
| Samples / template groups | 384 / 16 | 384 / 16 |
| Officer routing accuracy | 87.2% | 87.2% |
| Officer routing macro F1 | 0.876 | 0.869 |
| Priority macro F1 | 0.650 | 0.915 |
| ETA MAE | 2.66 days | 2.64 days |
| Score-gate coverage | 68.2% | 71.1% |
| Accuracy among accepted routes | 98.9% | 90.1% |

Training: **2,808 generated rows across 117 template groups**. Selected gate: score ≥ 0.55, margin ≥ 0.10, cosine ≥ 0.20. The score gate evaluation excludes operational urgency and live duplicate rules. Reproduce with `python -m src.triage.benchmark`. Results above were measured on Python 3.12.16, scikit-learn 1.8.0, NumPy 2.3.5, pandas 2.2.3, SciPy 1.17.0. The dashboard calculates and displays its runtime metrics rather than a static claim.

Original multimodal experiments are documented in [DEMO.md](DEMO.md). Those historical results are distinct from this benchmark; the public repository contains configuration and training code, not all trained neural artifacts.

## Run the lightweight dashboard

```bash
git clone https://github.com/udaykiran1402/ai-complaint-routing-system.git
cd ai-complaint-routing-system
python -m venv .venv
```

Activate the environment (PowerShell: `.\.venv\Scripts\Activate.ps1`; macOS/Linux: `source .venv/bin/activate`).

```bash
pip install -r requirements-demo.txt
# Install FFmpeg and Tesseract OCR with desired language packs; see packages.txt.
# espeak-ng is optional for generating the synthetic speech example.
python -m streamlit run dashboard.py
python -m unittest discover -s tests -p test_triage.py -v
python -m unittest discover -s tests -p test_media.py -v
python -m src.triage.benchmark
```

Try **Water supply**, **Electricity — urgent review** and **Outside supported categories**. Analyze and submit a fictional complaint. Save the tracking ID/code; use Manager inbox and Work assignment to assign and complete a task; Track complaint displays the assigned worker and lets the customer rate completed work. The application requires no API key.

## Run the original neural / audio / video mode locally

Use a separate Python environment with FFmpeg installed and internet for initial model setup:

```bash
pip install -r requirements.txt
pip install "streamlit>=1.45,<2" Pillow faster-whisper
python scripts/download_models.py
python scripts/generate_data.py
python scripts/train_pipeline.py
```

The training command regenerates omitted artifacts, including the embedding checkpoint, classifiers, ETA regressor and FAISS index. The original script's recorded test split is separate from the lightweight grouped benchmark.

Enable original mode and run the updated dashboard (PowerShell):

```powershell
$env:COMPLAINT_ENABLE_NEURAL = "1"
python -m streamlit run dashboard.py
```

On macOS/Linux use `COMPLAINT_ENABLE_NEURAL=1 python -m streamlit run dashboard.py`. Select **Original neural multimodal** from the sidebar. Audio/video transcription requires the local Whisper model and FFmpeg; review/edit the transcript before submitting it. The original CLI (`python app/cli.py --text "Water supply disrupted"`) and Flask web app (`python app/web_app.py`) remain available.

## Repository map

| Path | Responsibility |
|---|---|
| `dashboard.py` | Streamlit triage, queue, operations and evaluation |
| `src/triage/engine.py` | Lightweight model, grouped split, score-gated inference, evidence |
| `src/triage/media.py` | Bounded image OCR, FFmpeg decoding, Whisper tiny and synthetic media examples |
| `src/triage/neural.py` | Optional original neural inference and media adapter |
| `src/triage/platform_store.py`, `src/triage/platform_ui.py` | Shared grievance records, manager inbox, assignments, tracking and ratings |
| `src/triage/resolution.py` | Issue-specific officer action playbooks and low-confidence review guidance |
| `src/triage/casebook.py` | Case state machine, urgency rule, SLA, audit trail |
| `src/inference/`, `src/training/`, `src/preprocessing/` | Original neural workflow |
| `scripts/` | Original model setup, data generation and training |
| `tests/test_triage.py` | Reproducible lightweight and workflow tests |
| [ARCHITECTURE.md](ARCHITECTURE.md) | Design, decisions and limitations |

## Limitations

- Synthetic templates are limited and do not validate real citizen complaints, accents, languages or response times. Public routing is English-oriented; OCR/transcription are separately processed and not measured by the routing benchmark. No real usage, calibrated confidence, production SLA or operational impact is claimed.
- ETA approximates synthetic labels. The workflow uses a separate illustrative SLA rule; overdue cases are calculated when the dashboard runs, not notified externally.
- Cases reside in Streamlit session state, not a database. A new session or server restart can lose them. Use fictional complaints; no identity, real department integration, authentication or multi-user persistence is supplied.
- The original neural adapter is intended for full local setup; its newly integrated dashboard flow has not been executed in the lightweight test environment.
- Real deployment would require governed labeled data, privacy/access controls, durable storage, monitoring, independent evaluation and human ownership of decisions.

**Author:** Uday Kiran Anagalla
