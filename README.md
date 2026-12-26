# AI-Powered Complaint Auto-Routing System

A local multimodal machine-learning pipeline for supporting public grievance triage. It routes complaints to an officer, predicts urgency and resolution time, and retrieves similar historical cases.

**Engineering focus:** NLP · Speech-to-text · Classification and regression · Vector search · Local inference

## What it solves

Manual triage of public complaints requires identifying the responsible department, assessing urgency and reviewing similar issues. This project demonstrates how a single pipeline can turn complaint text or transcribed audio/video into structured decision-support information. It uses synthetic data for demonstration, not actual operational complaint records.

## Architecture

```mermaid
flowchart LR
    A[Text complaint] --> D[Multilingual sentence embedding]
    B[Audio complaint] --> C[Whisper transcription]
    V[Video complaint] --> C
    C --> D
    D --> E[Officer classifier]
    D --> F[Priority classifier]
    D --> G[ETA regressor]
    D --> H[FAISS similarity search]
    E --> I[Structured triage result]
    F --> I
    G --> I
    H --> I
```

- **Speech processing:** Whisper; video input uses FFmpeg before transcription.
- **Text representation:** multilingual MiniLM sentence embeddings.
- **Prediction:** scikit-learn classifiers and regression, trained by the included pipeline.
- **Retrieval:** FAISS index of similar synthetic complaints.
- **Deployment choice:** local CPU inference once prerequisites, models and assets are available; no external inference API is required by the documented workflow.

## Demonstration

The repository includes screenshots of the existing application:

![Complaint routing result](results/WhatsApp%20Image%202026-05-30%20at%2012.31.16.jpeg)

[Officer and priority result](results/WhatsApp%20Image%202026-05-30%20at%2012.31.23.jpeg) · [System output](results/WhatsApp%20Image%202026-05-30%20at%2012.31.28.jpeg)

Try a fictional complaint such as “Water supply has been disrupted for three days.” The pipeline returns the proposed officer, predicted priority, estimated resolution time and similar cases. See [DEMO.md](DEMO.md) for previously recorded example results.

## Reported evaluation

The original [demo documentation](DEMO.md) reports the following synthetic-data experiment. The figures below distinguish training from held-out test results; they are historical project-reported metrics, not newly reproduced measurements.

| Component | Training | Test |
|---|---:|---:|
| Officer routing accuracy | 87.3% | 85.5% |
| Priority classification accuracy | 82.1% | 80.0% |
| ETA mean absolute error | 1.09 days | 2.00 days |
| ETA root mean squared error | — | 2.47 days |

The documentation reports 1,000 training examples, 200 test examples and a FAISS index of 1,000 training complaint vectors. The current public repository does not include all generated model artifacts or the synthetic dataset; use the training scripts to regenerate them. No production impact or real-user adoption is claimed.

## Run locally

**Prerequisites:** Python, Git and FFmpeg for audio/video support. The first model download requires internet access.

```bash
git clone https://github.com/udaykiran1402/ai-complaint-routing-system.git
cd ai-complaint-routing-system
python -m venv .venv
```

Activate the environment with `.\.venv\Scripts\Activate.ps1` on Windows PowerShell or `source .venv/bin/activate` on macOS/Linux.

```bash
pip install -r requirements.txt
python scripts/download_models.py
python scripts/generate_data.py
python scripts/train_pipeline.py
python app/cli.py --text "Water supply has been disrupted for three days"
```

Launch the web application:

```bash
python app/web_app.py
```

Open the local address printed by Flask. For platform-specific dependencies and troubleshooting, see [INSTALL.md](INSTALL.md). The repository also documents an [archived model download](https://drive.google.com/file/d/1NF-XJzIlY95hu7fnY73yRCsCkqTbsyJk/view?usp=sharing); access and compatibility have not been reverified.

## Repository guide

| Path | Purpose |
|---|---|
| `app/` | CLI and web interfaces |
| `src/` | Preprocessing, models and similarity retrieval |
| `scripts/` | Model download, synthetic data generation and training |
| `models/saved/` | Bundled model assets and generated model location |
| `tests/`, `test_examples.py` | Test examples |
| [ARCHITECTURE.md](ARCHITECTURE.md) | System design |
| [DEMO.md](DEMO.md) | Historical examples and evaluation |
| [INSTALL.md](INSTALL.md) | Installation guide |

## Limitations and next steps

This is a decision-support prototype. Synthetic examples do not represent real operational distributions. Real deployment needs governed data, multilingual testing, calibrated confidence, human review, privacy controls and monitoring. Reproduce the reported metrics and measure latency on a documented hardware configuration before claiming production performance.

**Author:** Uday Kiran Anagalla
