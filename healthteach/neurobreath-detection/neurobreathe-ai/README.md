# NeuroBreath-AI — Health Screening Platform

NeuroBreathe AI is a unified full-stack biomedical machine learning application combining two pre-trained diagnostic pipelines:
1. **Parkinson's Disease Voice Biomarker Screening**: An ensemble XGBoost classifier utilizing 22 phonation acoustic features (jitter, shimmer, fundamental frequency, noise harmonics, and nonlinear fractal dynamics like RPDE, DFA, and PPE) to screen for neurological dysphonia.
2. **Respiratory Acoustic Diagnostic AI**: A LightGBM classifier with an automated 60-feature acoustic extraction pipeline (multi-band MFCCs, chroma STFT, spectral contrast, zero-crossing rate, RMS energy, spectral centroid, bandwidth, and rolloff) to detect Chronic Obstructive Pulmonary Disease (COPD) from electronic stethoscope and microphone lung sound recordings.

---

## Key Features

- **Production-Grade FastAPI Backend**: High-performance asynchronous API endpoints for single-patient prediction, batch CSV screening, clinical presets, and audio streaming.
- **Modern Medical Frontend**: Responsive, light-theme screening dashboard built with HTML5, Tailwind CSS, Lucide icons, and Chart.js. Zero Node.js or npm dependencies required.
- **Live Stethoscope / Microphone Recording**: Real-time in-browser audio capture with an HTML5 Web Audio API oscilloscope waveform visualizer.
- **Guided audio assessments**: Lung-sound, forced-exhalation, and voice recordings provide microphone-permission and recording-level feedback, with a shared microphone selector for devices exposed by the browser. Forced exhalation can be reviewed before submission. Browser microphone access requires localhost or HTTPS.
- **Microphone noise reduction**: Browser-native noise suppression can be toggled for live recordings. Browser/device support varies, and noise reduction may change the acoustic input. Silent recordings are rejected with test-specific prompts; uploaded files are not altered by this setting.
- **1-Click Clinical Sound Library**: Preloaded with authentic ICBHI lung sound recordings (COPD, URTI, Healthy) with in-browser playback and 1-click analysis.
- **Batch Cohort CSV Processing**: Upload multi-patient datasets for instant cohort risk stratification and download enriched diagnostic CSVs.
- **Model explainability**: Parkinson results include measured biomarker reference-range comparisons. Both ML results expose the trained model's global feature importance where available; this is not a patient-specific causal explanation.
- **Composite summaries**: Existing weighted composites remain experimental heuristics, clearly labeled as not clinically validated. They do not override the individual model outputs and are not represented as research-validated clinical weights.
- **Authentication and roles**: Registration and login use hashed passwords and expiring sessions. Account roles are self-selected and unverified; each account can use screenings and access only its own saved history.
- **Assessment availability**: Current endpoints cover lung sounds, forced-exhalation audio, camera-based cardiopulmonary measurements, voice biomarkers, and spiral drawing. There is no reaction-time endpoint or dedicated dyspnea symptom questionnaire in this version.

---

## System Architecture

```
neurobreathe-ai/
├── backend/                        # FastAPI application backend
│   ├── config.py                   # Path resolution and server settings
│   ├── main.py                     # App entry point, CORS, static mounting
│   ├── models_loader.py            # Singleton model manager
│   ├── routes/
│   │   ├── health.py               # /api/health diagnostic status
│   │   ├── parkinson.py            # /api/parkinson/* endpoints
│   │   └── respiratory.py          # /api/respiratory/* endpoints
│   └── services/
│       ├── parkinson_service.py    # Scaling, feature selection, XGBoost
│       └── respiratory_service.py  # Librosa 60-feat extraction, LightGBM
│
├── frontend/                       # Modern Clinical UI (Zero-npm SPA)
│   ├── index.html                  # Responsive UI layout & tabs
│   ├── styles.css                  # Custom styling & animations
│   ├── theme.css                   # Light healthcare theme and responsive dashboard
│   └── app.js                      # Web Audio, Chart.js, API client
│
├── tests/
│   └── test_api.py                 # Automated integration test suite
│
├── run_app.py                      # One-click Python launcher with auto-browser
├── start.bat                       # Windows 1-click launch batch script
└── README.md                       # Documentation
```

---

## Quickstart & Launching

### Option 1: 1-Click Launch (Windows)
Double-click `start.bat`. It will automatically select the dedicated Python environment, launch the server, and open `http://127.0.0.1:8000` in your default browser.

### Option 2: Python Command Line
From the `neurobreathe-ai` directory (the one containing `run_app.py`), create an environment, install the model and API dependencies, and launch the app:

```powershell
python -m venv ..\venv
..\venv\Scripts\python.exe -m pip install -r ml_training\requirements.txt
..\venv\Scripts\python.exe -m pip install fastapi uvicorn python-multipart email-validator httpx
..\venv\Scripts\python.exe run_app.py
```

The application will bind to `http://127.0.0.1:8000` and automatically open your web browser.

---

## Running Automated Tests

Run the full integration test suite to verify all endpoints, pipelines, and models:

```powershell
..\venv\Scripts\python.exe tests\test_api.py
```

The integration suite checks model readiness and predictions, sample and live audio analysis, silent-input errors, spirometry, composite summaries, authentication, saved history, and frontend delivery.

---

## API Reference

### Health & Diagnostics
- `GET /api/health`: Returns overall system status, model readiness, and dataset counts.

### Clinical Authentication & User Profiles
- `POST /api/auth/register`: Create a patient/clinician account (passwords must be at least 8 characters) with PBKDF2-HMAC-SHA256 password hashing, returning a 30-day session token. The selected role is not a verified professional credential.
- `POST /api/auth/login`: Authenticate with email and password, returning session token and user profile.
- `GET /api/auth/me`: Retrieve profile of currently authenticated user via Bearer token.
- `POST /api/auth/logout`: Revoke active session token.

### Patient Diagnostic Test History & Audit Trail
- `GET /api/history`: Retrieve chronological test records for authenticated user (supports `?disease=parkinson` or `?disease=respiratory`).
- `POST /api/history`: Save a diagnostic screening event with telemetry metrics, plain-language summaries, and risk strata.
- `DELETE /api/history/{id}`: Delete an individual archived record.
- `DELETE /api/history`: Permanently clear all test history for the active user account.

### Parkinson's Voice Biomarkers
- `GET /api/parkinson/presets`: Returns 4 pre-configured patient cases (Healthy female/male, Moderate/Severe Parkinson's).
- `GET /api/parkinson/features-info`: Returns reference standards, units, and descriptions for all 22 biomarkers.
- `POST /api/parkinson/predict`: Accepts JSON body `{"features": { ... }}` with 22 features, returning classification (`status`: 0 or 1), probability scores, risk tier, and biomarker deviations.
- `POST /api/parkinson/predict-batch`: Accepts a multipart `.csv` file with patient rows, returning cohort summary statistics and per-patient predictions.

### Respiratory Acoustic Analysis
- `GET /api/respiratory/samples`: Returns metadata on clinical lung sound recordings available on the server.
- `GET /api/respiratory/sample-audio/{sample_id}`: Streams audio for in-browser playback.
- `POST /api/respiratory/predict-sample/{sample_id}`: Runs 60-feature extraction and LightGBM inference on a clinical sample.
- `POST /api/respiratory/predict-audio`: Accepts uploaded `.wav` / `.mp3` or recorded microphone audio blob, extracts 60 features, and returns COPD classification, probabilities, waveform envelope, and MFCC summary.

---

## Model Pipeline Details

### 1. Parkinson's Disease Model (XGBoost)
- **Dataset**: Oxford Parkinson's Voice Dataset (Max Little et al.)
- **Preprocessing**: `StandardScaler` fitted on 22 acoustic features
- **Feature Selection**: `SelectFromModel` with median threshold on an initial XGBoost selector
- **Final Estimator**: `XGBClassifier` (300 estimators, max_depth=4, learning_rate=0.05)
- **Evaluation**: 5-Fold Stratified Cross-Validation (>94% accuracy, ROC-AUC > 0.95)

### 2. Respiratory Sound Model (LightGBM)
- **Dataset**: ICBHI 2017 Respiratory Sound Database
- **Sampling**: Resampled to 4,000 Hz target
- **Features Extracted (60)**:
  - 13 MFCC Means + 13 MFCC Standard Deviations (26)
  - 12 Chroma STFT Means + 12 Chroma STFT Standard Deviations (24)
  - 5 Multi-band Spectral Contrast Means (5)
  - Zero Crossing Rate Mean (1)
  - RMS Energy Mean (1)
  - Spectral Centroid Mean (1)
  - Spectral Bandwidth Mean (1)
  - Spectral Rolloff Mean (1)
- **Final Estimator**: `LGBMClassifier` (400 estimators, class_weight="balanced")
- **Evaluation**: Stratified Group 5-Fold Cross-Validation grouped at patient ID
