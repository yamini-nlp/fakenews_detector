# 📰 fakenews_detector

**A multi-signal misinformation detection system** — a fine-tuned multilingual transformer, an external fact-check API layer, and a social-propagation graph analyzer, combined through a weighted fusion layer with confidence-aware dampening.

**Live Demo:** https://fakenews-detector-five.vercel.app

**Repository:** https://github.com/yamini-nlp/fakenews_detector

![Stack](https://img.shields.io/badge/Stack-PyTorch%20%7C%20Transformers%20%7C%20FastAPI-blue?style=flat-square)
![Model](https://img.shields.io/badge/Model-XLM--RoBERTa-orange?style=flat-square)
![APIs](https://img.shields.io/badge/APIs-Google%20Fact%20Check%20%7C%20ClaimBuster-purple?style=flat-square)
![Frontend](https://img.shields.io/badge/Frontend-React%20%7C%20Vercel-000000?style=flat-square&logo=vercel&logoColor=white)
![Backend](https://img.shields.io/badge/Backend-FastAPI%20%7C%20Render-46E3B7?style=flat-square&logo=render&logoColor=black)

---

## 💡 Motivation

Single-signal misinformation detectors — a classifier alone, or a fact-check lookup alone — fail in different and complementary ways: a classifier has no access to external verification, and a fact-check API only covers claims someone has already reviewed. This project implements three independent evidence sources and fuses them explicitly, rather than treating classification as the whole problem. The fusion layer is also the place where a real reliability issue was designed in on purpose: BERT predictions below a confidence floor are dampened toward "uncertain" so a low-confidence classification can't unilaterally flip the verdict.

---

## 🧭 Overview

The system is a Python backend (FastAPI) exposing a `/detect` endpoint that runs an article through three components — a fine-tuned XLM-RoBERTa classifier, a fact-check client (Google Fact Check Tools API with a ClaimBuster fallback), and a propagation-graph feature analyzer — and combines their outputs into a single verdict with an explanation string. A separate React frontend (`frontend/`) calls this API and is deployed independently on Vercel, with the API on Render.

---

## 🎯 Problem Statement

Automated misinformation flags are useful to journalists verifying claims under time pressure, researchers studying propagation patterns, and platforms triaging suspicious content early — but only if the system is honest about what each signal can and can't tell you. This project treats that honesty as a design constraint: components degrade gracefully and visibly rather than silently when data is missing (`NO_DATA` verdicts, weight redistribution, an explicit `components_used` list on every response).

---

## 🏗️ Architecture — Multi-Signal Pipeline

```
Input (title + body, optional propagation_graph)
        │
        ├─► [Transformer Classifier]        classifier/model.py
        │   XLM-RoBERTa (xlm-roberta-base), fine-tuned on LIAR
        │   → REAL / FAKE / UNVERIFIED + per-class probabilities
        │
        ├─► [Fact-Check Client]              factcheck/client.py
        │   Google Fact Check Tools API → publisher verdicts
        │   Fallback: ClaimBuster check-worthiness score
        │   Disk-cached (24h TTL) by query hash
        │
        └─► [Propagation Graph Analyzer]     graph/propagation.py
            Structural (depth, breadth, density) + temporal
            (early-spread ratio, time-to-peak) + credibility
            (bot ratio, verified ratio) features → heuristic score
            Optional PropagationGNN (PyTorch Geometric, 2-layer GCN)
            — only imports if torch_geometric is installed; it isn't
            listed in requirements.txt, so it's off by default
                    │
                    ▼
           [Fusion Layer]                    pipeline/orchestrator.py
           Weighted ensemble (BERT 0.45 / fact-check 0.40 / graph 0.15)
           → verdict + confidence + explanation
```

**Fusion detail worth being explicit about:** a BERT prediction with confidence below `MIN_BERT_CONFIDENCE` (0.60) is dampened quadratically toward 0.5 before it enters the weighted sum, so an uncertain classification can't dominate the verdict on its own. A component returning `NO_DATA` (no fact-check hits, no graph payload) is dropped entirely and the remaining weights are renormalized — the code path is in `_fuse()`, not just described in prose.

**What's live vs. implemented-but-unused:** the graph analyzer is real, tested, and wired into `/detect` and `/graph` — but the deployed frontend's "Try your own headline" flow (`runCustom` in `FakeNewsDetector.jsx`) only sends `title` and `body`, never a `propagation_graph`. So in the live demo, every custom prediction runs with `graph_score = -1` (no data) and the fusion falls back to BERT + fact-check only, weights renormalized across those two. The homepage's three example cards (`DEMO_ARTICLES`) are hardcoded illustrative data shown on a click, not live API calls — a deliberate UI choice to demonstrate what a graph signal *would* look like without requiring a real social-graph dataset in the browser.

---

## 📋 Dataset

| Split | Records | Source |
|---|---|---|
| `data/train.tsv` | 10,269 | LIAR (political statements, 6-way truthfulness ratings) |
| `data/valid.tsv` | 1,284 | LIAR |
| `data/test.tsv` | 1,283 | LIAR |

`classifier/datasets.py` collapses the original six LIAR labels (`true`, `mostly-true`, `half-true`, `barely-true`, `false`, `pants-fire`) into three: REAL, FAKE, UNVERIFIED (`half-true` → UNVERIFIED). Loaders for FakeNewsNet and CLEF-style JSONL formats are also implemented and normalize to the same `{text, body, label, source}` schema, but no FakeNewsNet or CLEF data files ship in this repo — only LIAR is present and used by `train.py`.

---

## 🧠 Model & Component Design

`classifier/model.py` fine-tunes `xlm-roberta-base` (3-way classification head) with linear warmup, gradient clipping, and best-checkpoint saving on validation loss. `train.py` runs 3 epochs, batch size 16, lr 2e-5 on the LIAR splits above. **Trained checkpoints are git-ignored** (`checkpoints/` is in `.gitignore`, along with `*.safetensors`), so no fine-tuned weights ship in this repository — `api/server.py` only loads a classifier if a `MODEL_CHECKPOINT` path with a `config.json` exists at runtime, and logs a warning and disables the BERT component otherwise.

`factcheck/client.py` normalizes publisher ratings (`"pants on fire"`, `"mostly false"`, `"needs context"`, etc.) into REAL/FAKE/UNVERIFIED with a fixed confidence table, caches responses to disk by MD5 of the query, and extracts candidate claims from an article body with a regex heuristic (sentences ≥20 chars containing numbers, percentages, dollar amounts, or copular verbs) — documented in the code as a stand-in for a dedicated claim-detection model. **This normalization has a real bug** (see Limitations): it matches ratings by checking whether each dictionary key is a substring of the input rating, in dictionary insertion order, rather than checking for the most specific match. Because the generic key `"true"` is inserted before `"half true"` and `"mostly true"`, any rating string that *contains* "true" — including PolitiFact's own `"Half True"` and `"Mostly True"` categories — matches the generic `"true"` entry first and is normalized to REAL at 0.95 confidence instead of its intended UNVERIFIED/REAL-with-lower-confidence value. This is caught by the repo's own test suite (`test_normalize_rating` currently fails).

`graph/propagation.py` computes a `fake_propagation_score` as a weighted heuristic over five signals (early-spread ratio, bot ratio, breadth/depth shape, verified ratio, average follower count), citing Vosoughi et al. (Science, 2018) and Shu et al. (SIGKDD, 2020) as the empirical basis for the weighting. It also builds propagation graphs directly from Reddit API thread JSON (`from_reddit_thread`), not just a synthetic schema.

---

## ✅ Testing

`tests/tests_pipelines.py` — 348 lines, 23 test cases across six classes: the BERT classifier (dataset tokenization/concatenation, prediction shape and batch inference — instantiates a real `xlm-roberta-base` model to check output shape and key structure, not to test accuracy), dataset loaders (LIAR/CSV parsing, label mapping, split ratios), the fact-check client (rating normalization, disk cache, a mocked Google API response, claim extraction), the propagation analyzer (BFS depth, bot-ratio scoring on a constructed 5-node graph), the fusion pipeline (all-fake-signals case, no-data graceful degradation, batch detection, the `evaluate()` metrics path), and the FastAPI endpoints (mocked pipeline, `/health`, `/detect`). External network calls (Google Fact Check, ClaimBuster) are mocked.

**Current status:** running the suite (`pytest tests/ -v`) turns up one genuine failure independent of environment: `TestFactChecker::test_normalize_rating`, which fails against the substring-matching bug described above (`_normalize_rating("Half True")` returns `("REAL", 0.95)` instead of the expected `("UNVERIFIED", 0.50)`). The four `TestFakeNewsClassifier` tests require network access to Hugging Face Hub to download `xlm-roberta-base` and will fail in a network-restricted environment for that reason alone; they are unrelated to the rating-normalization bug.

```bash
pytest tests/ -v
```

Mocks for external calls (Google Fact Check, ClaimBuster) live inline in the test file via `unittest.mock` — there is no separate fixtures directory for the Python suite.

---

## 🛠️ Tech Stack

| Layer | Technology |
|---|---|
| Language Model | XLM-RoBERTa (`xlm-roberta-base`) via Hugging Face Transformers |
| Deep Learning | PyTorch; PyTorch Geometric (optional, GNN prototype only) |
| Fact-Checking | Google Fact Check Tools API, ClaimBuster API |
| API | FastAPI, Pydantic v2, Uvicorn |
| Frontend | React 19, Create React App |
| Frontend Hosting | Vercel |
| Backend Hosting | Render |
| Testing | pytest, `unittest.mock`, FastAPI `TestClient` |

---

## ⚠️ Limitations

- **No trained checkpoint ships in the repo.** `checkpoints/` and `*.safetensors` are git-ignored; the BERT component is disabled at runtime unless a checkpoint is deployed separately.
- **Rating-normalization bug affects common PolitiFact-style ratings.** `_normalize_rating()` in `factcheck/client.py` matches by substring in dictionary insertion order rather than by most-specific match. Because `"true"` is checked before `"half true"` / `"mostly true"`, any incoming rating containing the substring "true" — including the very common `"Half True"` and `"Mostly True"` PolitiFact categories — is misnormalized to `("REAL", 0.95)`. This is demonstrated by a currently-failing unit test (`test_normalize_rating`) and would need to be fixed (e.g., by sorting candidate keys by length, longest first, before matching) for the fact-check signal to be reliable on real publisher data.
- **Graph signal isn't exercised in the live demo.** The deployed frontend never sends a `propagation_graph`, so production predictions run on BERT + fact-check only.
- **PropagationGNN is a prototype.** It requires `torch_geometric`, which isn't in `requirements.txt` — the hand-crafted heuristic features are what actually run.
- **No persisted evaluation results.** `evaluate()` is implemented and unit-tested but hasn't been run against held-out data in this repo; no accuracy number is reported.
- **Claim extraction is a regex heuristic**, explicitly documented in-code as a placeholder for a dedicated claim-detection model.
- **Single dataset in practice.** FakeNewsNet and CLEF loaders exist but no corresponding data files are included — only LIAR is used.
- **Google Fact Check free tier** is capped at 1,000 queries/day; ClaimBuster only scores check-worthiness, it doesn't verify truth.

---

## 🔭 Future Work

- Fix `_normalize_rating()` to match on the longest/most-specific key rather than dictionary insertion order, and extend `test_normalize_rating` to cover `"Mostly True"` and `"Mostly False"` explicitly.
- Run `evaluate()` against the LIAR test split and persist results (accuracy, per-class precision/recall/F1) to the repo.
- Deploy a fine-tuned checkpoint alongside the API so the BERT component is live in production, not just locally.
- Wire a real propagation-graph source (e.g., Twitter/X Academic API or Reddit comment trees, both of which `graph/propagation.py` already has parsers for) into the deployed frontend.
- Add `torch-geometric` to `requirements.txt` and train `PropagationGNN` against labeled propagation data.
- Replace the regex claim extractor with a trained claim-detection model.
- Add FakeNewsNet or CLEF data and retrain for cross-dataset generalization.

---

## 🚀 Local Setup

**Prerequisites:** Python 3.8+, Node.js (for the frontend), Google Fact Check Tools API key (optional but required for live fact-check results).

```bash
git clone https://github.com/yamini-nlp/fakenews_detector.git
cd fakenews_detector
python -m venv venv
source venv/bin/activate    # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

`.env`:
```
GOOGLE_FACTCHECK_API_KEY=your_google_api_key
CLAIMBUSTER_API_KEY=your_claimbuster_api_key
MODEL_CHECKPOINT=checkpoints/best   # optional — omit to run without BERT
```

```bash
# Train (writes checkpoints/best/, git-ignored)
python train.py

# Run the API
uvicorn api.server:app --host 0.0.0.0 --port 8000 --reload

# Run tests
pytest tests/ -v
```

```bash
# Frontend
cd frontend
npm install
npm start
```

---

## 🔒 Security

- `.env`, `checkpoints/`, and `*.safetensors` are excluded from version control via `.gitignore`.
- Fact-check API keys are read from environment variables server-side (`os.getenv`); no key is embedded in frontend code — `frontend/.env.production` only sets the public API base URL.
- CORS in `api/server.py` currently allows all origins (`allow_origins=["*"]`) — acceptable for a public read-only detection endpoint, but worth tightening to an explicit allow-list before handling any authenticated or write traffic.

---

## 📁 Repository Structure

```
fakenews_detector/
├── classifier/
│   ├── model.py             # XLM-RoBERTa fine-tuning, inference, batch predict
│   └── datasets.py          # LIAR / FakeNewsNet / CLEF / CSV loaders, label mapping
├── factcheck/
│   └── client.py            # Google Fact Check + ClaimBuster clients, disk cache, aggregation
├── graph/
│   └── propagation.py       # Graph builder, feature extractor, optional PyG GNN
├── pipeline/
│   └── orchestrator.py      # Weighted fusion, confidence dampening, evaluate()
├── api/
│   └── server.py            # FastAPI endpoints: /detect, /detect/batch, /classify, /factcheck, /graph, /health
├── tests/
│   └── tests_pipelines.py   # 23 tests across all six components
├── data/
│   ├── train.tsv            # LIAR train split (10,269 records)
│   ├── valid.tsv            # LIAR validation split (1,284 records)
│   └── test.tsv             # LIAR test split (1,283 records)
├── frontend/
│   ├── src/
│   │   ├── FakeNewsDetector.jsx   # Main UI: demo cards + live /detect calls
│   │   └── App.js
│   └── package.json
├── train.py                 # Fine-tuning entry point
└── requirements.txt
```

---
<div align="center">

*Built by [Yamini G](https://github.com/yamini-nlp)*

</div>
