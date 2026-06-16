# 📰 Fake News Detection System — Multi-Signal Misinformation Detection

> An end-to-end misinformation detection system combining transformer-based text classification, real-time fact-checking API verification, and propagation signal analysis to determine the credibility of a news claim.

**Live Demo:** https://fakenews-detector-five.vercel.app &nbsp;|&nbsp; **GitHub:** github.com/yamireddy04/fakenews_detector

![Stack](https://img.shields.io/badge/Stack-PyTorch%20%7C%20Transformers%20%7C%20FastAPI-blue?style=flat-square)
![Model](https://img.shields.io/badge/Model-XLM--RoBERTa-orange?style=flat-square)
![APIs](https://img.shields.io/badge/APIs-Google%20Fact%20Check%20%7C%20ClaimBuster-purple?style=flat-square)
![Status](https://img.shields.io/badge/Status-Live-brightgreen?style=flat-square)

---

## Overview

This system addresses the limitation of single-signal misinformation detection by combining three independent evidence sources — transformer-based language understanding, real-time external fact-checking, and structural propagation features — through a weighted fusion layer. The architecture prioritises explainability and robustness over raw accuracy, acknowledging the fundamental difficulty of misinformation detection as a task.

---

## 🎯 Problem Statement

Misinformation spreads rapidly across digital platforms, often reaching large audiences before fact-checking organisations can respond. Traditional detection approaches typically rely on a single signal (textual classification alone), which limits both reliability and explainability.

Automated systems that flag suspicious claims at scale support:
- Journalists verifying claims in real time
- Researchers studying information propagation patterns
- Platforms identifying suspicious content early
- Users assessing the credibility of news sources

---

## 🏗️ Multi-Signal Pipeline

```
Input (title + body + optional propagation graph)
        │
        ├─► [Transformer Classifier]
        │   XLM-RoBERTa (xlm-roberta-base)
        │   → FAKE / REAL / UNVERIFIED + confidence score
        │
        ├─► [Fact-Check API]
        │   Google Fact Check Tools API → publisher verdicts
        │   └─ Fallback: ClaimBuster check-worthiness scoring
        │
        └─► [Graph Analyzer]
            Structural + temporal + credibility propagation features
            (PropagationGNN via PyTorch Geometric — prototype only;
             not deployed in production)
                    │
                    ▼
           [Fusion Layer]
           Weighted ensemble → final verdict + confidence score
```

---

## 📋 Dataset

| Dataset | Size | Notes |
|---|---|---|
| LIAR | ~120K labeled statements | Political claims; six truthfulness categories consolidated into True / False / Unverified |
| FakeNewsNet | Variable | News article-level annotations |
| CLEF Misinformation | Variable | Cross-lingual claim verification |

The LIAR dataset is the primary benchmark. Its short political statements and noisy labels make it a significantly harder task than standard sentiment or topic classification.

---

## ⚙️ Model Architecture

| Component | Technology |
|---|---|
| Transformer Classifier | XLM-RoBERTa (`xlm-roberta-base`) |
| Fact-Checking | Google Fact Check Tools API + ClaimBuster fallback |
| Propagation Analysis | Graph feature extraction + PropagationGNN (PyTorch Geometric — prototype) |
| Fusion Layer | Weighted ensemble combining all three signal outputs |
| API Layer | FastAPI (REST) |

```
XLM-RoBERTa (fine-tuned)     →  P(True / False / Unverified)
Google FCTAPI / ClaimBuster   →  Publisher verdict signals
Graph Propagation Analyzer    →  Structural credibility features
                                        │
                                        ▼
                              Weighted Fusion Layer
                                        │
                                        ▼
                          Final Verdict + Confidence Score
```

---

## 📊 Results

| Metric | Value |
|---|---|
| Validation accuracy (LIAR) | ~54% |
| Published baseline transformer range (LIAR) | 55–62% |

Performance is consistent with published baseline transformer results on the LIAR dataset. The multi-signal architecture improves system robustness by supplementing model predictions with external verification signals, reducing false certainty on unseen claims.

The fusion layer demonstrates that combining external fact-checking signals with classifier confidence produces more conservative and explainable verdicts compared to a classifier-only approach.

---

## ⚠️ Limitations

- **Dataset size and noise:** the LIAR dataset is relatively small and noisy, limiting generalisation to broader domains
- **Fact-check API coverage:** external fact-checking APIs do not cover all claims, particularly recent or niche topics
- **Prototype propagation analysis:** GNN integration is not deployed in production; the deployed system uses hand-crafted structural features only
- **Compute requirements:** transformer inference requires significant compute; latency increases under concurrent load
- **Task complexity:** misinformation detection is an inherently difficult problem — automated systems can assist but cannot replace human judgement

---

## 🔭 Future Work

- Train on larger and more diverse misinformation datasets to improve generalisation
- Expand multilingual claim detection using multilingual transformer variants
- Integrate Graph Neural Networks (PyTorch Geometric) for propagation modelling in production
- Add model explainability features (SHAP, attention visualisation)
- Deploy trained checkpoint on Hugging Face Hub for reproducibility
- Optimise inference pipeline for real-time detection at scale
- Add evaluation dashboard with precision, recall, and F1-score breakdowns

---

## 🛠️ Tech Stack

| Layer | Technology |
|---|---|
| Language Model | XLM-RoBERTa (via Hugging Face Transformers) |
| Deep Learning | PyTorch, PyTorch Geometric |
| Fact-Checking | Google Fact Check Tools API, ClaimBuster |
| API | FastAPI |
| Frontend | HTML / CSS / JS |
| Frontend Hosting | Vercel |
| Backend Hosting | Render |

---

## 🚀 Local Setup

**Prerequisites:** Python 3.8+ · PyTorch · Hugging Face Transformers · FastAPI · Google Fact Check Tools API key

**1. Clone**
```bash
git clone https://github.com/yamireddy04/fakenews_detector
cd fakenews_detector
```

**2. Create virtual environment**
```bash
python -m venv venv
source venv/bin/activate    # Windows: venv\Scripts\activate
```

**3. Install dependencies**
```bash
pip install -r requirements.txt
```

**4. Configure API keys**

Create `.env`:
```
GOOGLE_FACTCHECK_API_KEY=your_google_api_key
CLAIMBUSTER_API_KEY=your_claimbuster_api_key
```

**5. Run API server**
```bash
uvicorn api.server:app --host 0.0.0.0 --port 8000 --reload
```
API available at `http://localhost:8000`

**6. Example request**
```bash
curl -X POST http://localhost:8000/detect \
  -H "Content-Type: application/json" \
  -d '{"title": "Scientists discover coffee cures all diseases", "body": ""}'
```

---

## 📁 Repository Structure

```
fake-news-detector/
├── classifier/
│   ├── model.py            # XLM-RoBERTa fine-tuning + inference
│   └── datasets.py         # LIAR, FakeNewsNet, CLEF, CSV loaders
├── factcheck/
│   └── client.py           # Google Fact Check + ClaimBuster + caching
├── graph/
│   └── propagation.py      # Graph features + optional GNN (PyTorch Geometric)
├── pipeline/
│   └── orchestrator.py     # Fusion layer + batch + eval
├── api/
│   └── server.py           # FastAPI REST API
├── tests/
│   └── test_pipeline.py    # Full test suite (mocked)
├── requirements.txt
└── README.md
```

---

*Built by Yamini G &nbsp;·&nbsp; [GitHub](https://github.com/yamireddy04/fakenews_detector) &nbsp;·&nbsp; [Live Demo](https://fakenews-detector-five.vercel.app)*
