# 🛡️ Clone Kawach (क्लोन कवच)
### *Next-Gen Real-Time AI Voice Call Defense & Deepfake Verification Shield*

[![GitHub Repository](https://img.shields.io/badge/GitHub-hpszoid%2Fclone--kawach-blue?logo=github)](https://github.com/hpszoid/clone-kawach)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110%2B-009688.svg)](https://fastapi.tiangolo.com)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C.svg)](https://pytorch.org)
[![Web3 EVM](https://img.shields.io/badge/Web3-Ethereum%2FEVM-3C3C3D.svg)](https://ethereum.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

**Clone Kawach** is an enterprise-grade cybersecurity defense shield designed to safeguard voice communication channels against real-time voice cloning, deepfake audio impersonations, and synthetic speech fraud. 

Operating seamlessly between edge telephony clients and a high-throughput cloud verification backend, Clone Kawach executes multi-layered acoustic and prosodic inference in sub-1.5-second windows, combines risk telemetry through adaptive Bayesian fusion, issues interactive liveness challenges, and seals forensic evidence onto Ethereum-compatible blockchain ledgers.

---

## 🏗️ System Architecture

```
                               ┌────────────────────────────────────────────────────────┐
                               │                 EDGE / TELEPHONY CLIENT                │
                               │                                                        │
                               │  [Microphone / Call Stream]                            │
                               │               │                                        │
                               │               ▼                                        │
                               │       [Silero VAD Filter]                              │
                               │               │ (Speech Only)                          │
                               │               ▼                                        │
                               │     [Streaming Chunker (1.5s)]                         │
                               │               │                                        │
                               │    ┌──────────┴───────────────────────────┐            │
                               │    ▼ (Acoustic)   ▼ (Prosodic)  ▼ (Biometric)          │
                               │  [L1 Scorer]     [L2 Scorer]   [L3 Voiceprint]         │
                               │  (Wav2Vec2/AST)  (XGBoost)     (ECAPA-TDNN)            │
                               │    │ (p_synth)    │ (p_prosody) │ (sim_score)          │
                               └────┼──────────────┼─────────────┼──────────────────────┘
                                    └──────────────┼─────────────┘
                                                   │ WebSocket Streaming
                                                   ▼
┌───────────────────────────────────────────────────────────────────────────────────────┐
│                                CLOUD VERIFICATION CORE                                │
│                                                                                       │
│  ┌──────────────────────┐    ┌────────────────────────┐    ┌──────────────────────┐   │
│  │   EWMA Smoother      │───►│ Adaptive Bayesian      │───►│  Risk State Machine  │   │
│  │ (Eliminates Jitter)  │    │ Multi-Scorer Fusion    │    │ (NORMAL➔CHALLENGE➔   │   │
│  └──────────────────────┘    └────────────────────────┘    │  CRITICAL/BLOCKED)   │   │
│                                                            └──────────┬───────────┘   │
│                                                                       │               │
│  ┌────────────────────────────────────────────────────────────────────┴──────────┐    │
│  ▼ Dynamic Action Dispatch                                                        │    │
│  ├── [Liveness Nonce Challenge] ──► Faster-Whisper ASR Audio Verification         │    │
│  ├── [Forensic Evidence Engine] ──► MinIO / S3 Encrypted Package Storage          │    │
│  └── [Smart Contract Anchor]    ──► EVM On-Chain SHA-256 Digest Immutability      │    │
│                                                                                       │
│  ┌────────────────────────────────────────────────────────────────────────────────┐   │
│  │                     CRIMSON CONSOLE & MONITORING DASHBOARD                     │   │
│  │     • Real-Time Risk Radar  • HUD Audio Visualizer  • Forensic Audit Trail     │   │
│  └────────────────────────────────────────────────────────────────────────────────┘   │
└───────────────────────────────────────────────────────────────────────────────────────┘
```

---

## ✨ Key Features & Defense Layers

### 1. Multi-Tiered Neural & Biometric Scoring
- **Layer 1 (L1) Acoustic Deepfake Detection (`edge/l1_acoustic.py`)**: Neural model analyzing vocoder phase coherence, high-frequency spectral artifacts, and acoustic anomalies characteristic of diffusion/autoregressive TTS systems.
- **Layer 2 (L2) Micro-Prosodic Biomarkers (`edge/l2_prosody.py`)**: Quantifies pitch contours (F0), jitter, shimmer, formant stability, and energy trajectories using an optimized XGBoost classifier to expose unnatural synthetic cadence.
- **Layer 3 (L3) Speaker Voiceprint Biometrics (`edge/l3_voiceprint.py`)**: ECAPA-TDNN neural embedding extraction for continuous cosine verification against enrolled user voice profiles.

### 2. Intelligent Cloud Fusion & State Machine
- **Exponential Weighted Moving Average (EWMA) (`cloud/engine/smoother.py`)**: Smooths incoming chunk scores over time, neutralizing transient noise spikes and false positives.
- **Bayesian Context Fusion (`cloud/engine/fusion.py`)**: Fuses acoustic, prosodic, biometric, and call metadata into a unified threat index ($R \in [0.0, 1.0]$).
- **Risk FSM (`cloud/engine/fsm.py`, `cloud/engine/workflows.py`)**:
  - `NORMAL`: Passive verification, stream monitoring.
  - `ELEVATED`: Alert threshold crossed, enhanced telemetry logging.
  - `CHALLENGE`: Active defense triggered; issues randomized interactive nonces for the speaker to read.
  - `CRITICAL / BLOCKED`: Immediate call mitigation, webhook dispatch, session termination.

### 3. Trust & Cryptographic Audit Layer
- **Interactive Liveness Verification (`cloud/asr/engine.py`, `cloud/engine/challenge.py`)**: Fast sub-second transcription with Faster-Whisper ensuring challenges cannot be pre-recorded or spoofed.
- **Forensic Evidence Bundling (`cloud/audit/evidence.py`, `cloud/storage/storage.py`)**: MinIO/S3 persistent storage of raw chunk evidence, metadata, and cryptographic hashes.
- **Smart Contract Anchoring (`contracts/Anchor.sol`, `cloud/audit/chain.py`)**: Anchors forensic evidence hashes to Ethereum/EVM compatible smart contracts for non-repudiation.

### 4. Crimson Console HUD (`web/crimson/`)
- Cyberpunk dark-mode HUD dashboard built with hardware-accelerated animations.
- Real-time WebSocket streaming with instantaneous latency metrics, risk meters, active state transition alerts, and deep forensic logs.

---

## 📁 Repository Structure

```
Clone-Kawach/
├── cloud/                      # Backend Cloud Verification Core
│   ├── api/                    # FastAPI WebSocket & REST endpoints (Crimson API)
│   ├── asr/                    # Real-time Faster-Whisper ASR challenge engine
│   ├── audit/                  # Forensic packaging & blockchain anchoring
│   ├── database/               # SQLAlchemy ORM models & database connector
│   ├── engine/                 # Bayesian fusion, EWMA smoother, FSM & session state
│   └── storage/                # MinIO/S3 & LocalFS storage abstractions
├── configs/                    # System profiles, model configs, and parameters
│   ├── models.yaml             # Model version pins and inference settings
│   ├── profiles.yaml           # Risk profiles (e.g. HIGH_SECURITY, BANKING, GENERAL)
│   └── constants.yaml          # Pipeline thresholds and constants
├── contracts/                  # Blockchain Trust Layer & Data Schemas
│   ├── Anchor.sol              # Solidity Smart Contract for on-chain audit proof
│   ├── messages.py             # Pydantic schemas for WebSocket & REST protocols
│   └── constants.py            # Global enumeration constants
├── deploy/                     # Deployment configurations
│   └── docker-compose.yml      # Multi-container stack (PostgreSQL, MinIO, Ganache)
├── docs/                       # Specifications and errata documentation
├── edge/                       # Edge Audio Streaming & Feature Extraction
│   ├── capture.py              # Low-latency microphone input stream
│   ├── chunker.py              # Fixed-window streaming audio chunker
│   ├── edge_client.py          # WebSocket client streaming audio to cloud
│   ├── l1_acoustic.py          # Acoustic synthetic voice classifier
│   ├── l2_prosody.py           # Prosodic feature extractor & XGBoost inference
│   ├── l3_voiceprint.py        # ECAPA-TDNN speaker embedding engine
│   ├── run_pipeline.py         # Complete edge-to-cloud execution pipeline
│   └── vad.py                  # Silero Voice Activity Detector
├── models/                     # Lightweight models & metadata descriptors
│   ├── l2_meta.json            # Prosodic model feature metadata
│   └── l2_xgb.json             # Trained XGBoost classifier
├── scripts/                    # Hardware calibration & operational utilities
│   ├── verify_env.py           # GPU, CUDA, and environment health check
│   ├── scan_mics.py            # Audio recording device scanner
│   ├── check_mic_gain.py       # Microphone gain & SNR calibrator
│   ├── convert_to_wav.py       # Audio conversion utility
│   ├── enrollment_quality.py   # Speaker enrollment audio quality validator
│   └── fit_l2_fallback.py      # L2 prosody fallback model training tool
├── training/                   # Model training and data preparation utilities
│   ├── finetune_l1.py          # L1 acoustic model fine-tuning script
│   ├── train_l2.py             # L2 prosodic model training script
│   ├── data/                   # Dataset loaders & clone generation tools
│   ├── eval/                   # Metrics, EER scorers, and stress testers
│   └── features/               # Feature extraction routines
├── web/                        # Web Dashboards & Crimson Console
│   ├── index.html              # Main Verification Dashboard
│   ├── verify.html             # Interactive Verification UI
│   └── crimson/                # Crimson Console (HTML5 / CSS / JS)
├── init_db.py                  # Database initialization script
├── startup.ps1                 # Automated full-stack startup script
├── requirements.txt            # Python dependencies
└── .gitignore                  # Git ignore rules
```

---

## 🚀 Quick Start

### 1. Prerequisites
- **Python 3.10+** (Python 3.11 or 3.12 recommended)
- **Git**
- **NVIDIA GPU with CUDA 12.x** *(Optional but recommended for accelerated inference; CPU fallback supported)*
- **Microphone** *(For real-time edge capture)*

### 2. Installation

Clone the repository and set up a virtual environment:
```bash
git clone https://github.com/hpszoid/clone-kawach.git
cd clone-kawach

# Create virtual environment
python -m venv .venv

# Activate virtual environment:
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# Linux / macOS:
source .venv/bin/activate

# Install dependencies
pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Initialize Database
```bash
python init_db.py
```

### 4. Launch Full Stack
Run the automated startup script:
```powershell
.\startup.ps1
```
Or start the server manually using Uvicorn:
```bash
python -m uvicorn cloud.api.ws:app --host 0.0.0.0 --port 8000 --reload
```

---

## 🌐 Web Dashboards & APIs

Once running, access the services via your browser:
- **Crimson Console HUD**: [http://localhost:8000/crimson/](http://localhost:8000/crimson/)
- **Main Verification Dashboard**: [http://localhost:8000/](http://localhost:8000/)
- **Interactive Verification Page**: [http://localhost:8000/verify.html](http://localhost:8000/verify.html)
- **Interactive OpenAPI (Swagger) Docs**: [http://localhost:8000/docs](http://localhost:8000/docs)

---

## 🎙️ Running the Edge Audio Client

To start live microphone streaming to the Clone Kawach cloud engine:

```bash
python -m edge.run_pipeline --session-id session-kawach-01 --profile BANKING
```

Or connect the standalone streaming client to a custom server instance:
```bash
python -m edge.edge_client --server-url ws://localhost:8000/v1/sessions/session-kawach-01/stream
```

---

## 🛠️ Hardware & Calibration Tools

- **Verify Environment & CUDA Acceleration:**
  ```bash
  python scripts/verify_env.py
  ```
- **List Available Microphones:**
  ```bash
  python scripts/scan_mics.py
  ```
- **Calibrate Microphone Gain & SNR:**
  ```bash
  python scripts/check_mic_gain.py
  ```
- **Check Speaker Enrollment Audio Quality:**
  ```bash
  python scripts/enrollment_quality.py --audio enrollment.wav
  ```

---

## ⛓️ Blockchain Trust & Smart Contract

The Solidity contract [`contracts/Anchor.sol`](contracts/Anchor.sol) provides an immutable ledger of voice session verdicts and forensic evidence hashes.

### Deploying Anchor.sol
1. Compile and deploy using Hardhat / Foundry / Remix to Ethereum, Polygon, or local Ganache (`deploy/docker-compose.yml`).
2. Add your contract address and RPC provider in your environment:
   ```env
   WEB3_PROVIDER_URI=http://localhost:8545
   ANCHOR_CONTRACT_ADDRESS=0xYourContractAddressHere
   PRIVATE_KEY=0xYourPrivateKeyHere
   ```
3. `cloud/audit/chain.py` will automatically record finalized session digests on-chain.

---

## 📄 License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.

---

<div align="center">
  <sub>Engineered with precision for real-time voice call integrity verification. Protected by Clone Kawach.</sub>
</div>
