"""
FastAPI REST API for the Fake News Detection system.

Endpoints:
  POST /detect          — full pipeline
  POST /detect/batch    — batch inference
  POST /classify        — BERT only
  POST /factcheck       — fact-check only
  POST /graph           — graph analysis only
  GET  /health          — liveness check

Run with:
  uvicorn api.server:app --host 0.0.0.0 --port 8000 --workers 2
"""

import os
import logging
import threading
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, ConfigDict, Field

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _load_env_file(path: Path) -> None:
    if not path.is_file():
        return
    try:
        lines = path.read_text(encoding="utf-8-sig").splitlines()
    except OSError as e:
        logger.warning(f"Could not read {path}: {e}")
        return
    for line in lines:
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export "):].lstrip()
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        if key and key not in os.environ:
            os.environ[key] = value


_load_env_file(PROJECT_ROOT / ".env")


class ArticleRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    title: str = Field(..., min_length=1, max_length=2000)
    body: str = Field("", max_length=20000)
    language: str = Field("en", pattern=r"^[a-z]{2}$")
    propagation_graph: Optional[dict] = None

class BatchRequest(BaseModel):
    articles: list[ArticleRequest] = Field(..., max_length=50)

class ClaimRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    claim: str = Field(..., min_length=1, max_length=1000)
    language: str = "en"

class GraphRequest(BaseModel):
    root_id: str
    nodes: list[dict]
    edges: list[dict]

_pipeline = None
_classifier = None
_fact_checker = None
_graph_analyzer = None
_pipeline_lock = threading.Lock()


def _resolve_model_path() -> str:
    model_path = os.getenv("MODEL_CHECKPOINT", "").strip()
    if model_path:
        return model_path
    default_path = PROJECT_ROOT / "checkpoints" / "best"
    if (default_path / "config.json").exists():
        return str(default_path)
    return ""


def get_pipeline():
    global _pipeline, _classifier, _fact_checker, _graph_analyzer
    if _pipeline is not None:
        return _pipeline
    with _pipeline_lock:
        if _pipeline is not None:
            return _pipeline

        from pipeline.orchestrator import FakeNewsDetectionPipeline
        from factcheck.client import FactChecker
        from graph.propagation import PropagationAnalyzer

        google_key = os.getenv("GOOGLE_FACTCHECK_API_KEY", "").strip()
        claimbuster_key = os.getenv("CLAIMBUSTER_API_KEY", "").strip()
        model_path = _resolve_model_path()

        fact_checker = FactChecker(
            google_api_key=google_key,
            claimbuster_api_key=claimbuster_key,
        )
        graph_analyzer = PropagationAnalyzer()

        classifier = None
        if model_path:
            if os.path.exists(os.path.join(model_path, "config.json")):
                try:
                    from classifier.model import FakeNewsClassifier
                    classifier = FakeNewsClassifier.load(model_path)
                    logger.info(f"Loaded BERT model from {model_path}")
                except Exception as e:
                    logger.error(
                        f"Failed to load BERT model from {model_path}: {e}", exc_info=True
                    )
                    classifier = None
            else:
                logger.warning(f"Model files not found at {model_path} — BERT disabled")
        else:
            logger.warning("No MODEL_CHECKPOINT set — BERT component disabled")

        pipeline = FakeNewsDetectionPipeline(
            classifier=classifier,
            fact_checker=fact_checker,
            graph_analyzer=graph_analyzer,
        )

        _fact_checker = fact_checker
        _graph_analyzer = graph_analyzer
        _classifier = classifier
        _pipeline = pipeline
    return _pipeline


def _pipeline_or_503():
    try:
        return get_pipeline()
    except Exception as e:
        logger.error(f"Pipeline unavailable: {e}", exc_info=True)
        raise HTTPException(status_code=503, detail="Detection pipeline is unavailable")


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        get_pipeline()
    except Exception as e:
        logger.error(f"Pipeline init failed: {e}")
    yield

app = FastAPI(
    title="Fake News Detector API",
    description="Multilingual fake news detection: BERT + Fact-Check + Graph Analysis",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/health")
async def health():
    return {
        "status": "ok",
        "bert_loaded": _classifier is not None,
        "factcheck_enabled": bool(os.getenv("GOOGLE_FACTCHECK_API_KEY")),
        "graph_enabled": True,
    }


@app.post("/detect")
def detect(req: ArticleRequest):
    """Full pipeline detection on a single article."""
    pipeline = _pipeline_or_503()
    try:
        result = pipeline.detect(
            title=req.title,
            body=req.body,
            propagation_graph=req.propagation_graph,
            language=req.language,
        )
        return asdict(result)
    except Exception as e:
        logger.error(f"Detection error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="Detection failed due to an internal error")


@app.post("/detect/batch")
def detect_batch(req: BatchRequest):
    """Batch detection — up to 50 articles."""
    pipeline = _pipeline_or_503()
    try:
        articles = [
            {
                "title": a.title,
                "body": a.body,
                "language": a.language,
                "graph": a.propagation_graph,
            }
            for a in req.articles
        ]
        results = pipeline.detect_batch(articles)
        return [asdict(r) for r in results]
    except Exception as e:
        logger.error(f"Batch detection error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="Batch detection failed due to an internal error")


@app.post("/classify")
def classify_only(req: ArticleRequest):
    """BERT-only classification, no fact-check or graph."""
    pipeline = _pipeline_or_503()
    if not pipeline.classifier:
        raise HTTPException(status_code=503, detail="BERT model not loaded")
    try:
        return pipeline.classifier.predict(req.title, req.body)
    except Exception as e:
        logger.error(f"Classification error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="Classification failed due to an internal error")


@app.post("/factcheck")
def factcheck_only(req: ClaimRequest):
    """Fact-check a single claim via Google Fact Check API."""
    pipeline = _pipeline_or_503()
    if not pipeline.fact_checker:
        raise HTTPException(status_code=503, detail="Fact-checker not configured")
    try:
        return pipeline.fact_checker.check(req.claim, req.language)
    except Exception as e:
        logger.error(f"Fact-check error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="Fact-check failed due to an internal error")


@app.post("/graph")
def graph_only(req: GraphRequest):
    """Analyze a propagation graph."""
    from graph.propagation import GraphBuilder, PropagationAnalyzer
    try:
        g = GraphBuilder.from_dict({
            "root_id": req.root_id,
            "nodes": req.nodes,
            "edges": req.edges,
        })
        analyzer = PropagationAnalyzer()
        features = analyzer.analyze(g)
        return asdict(features)
    except KeyError as e:
        raise HTTPException(status_code=400, detail=f"Invalid graph data: missing field {e}")
    except (ValueError, TypeError, AttributeError) as e:
        raise HTTPException(status_code=400, detail=f"Invalid graph data: {e}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", 8000)))