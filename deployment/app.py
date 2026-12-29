"""FastAPI inference server for the Hybrid Vedic Astronomy LLM + Deterministic Engine + RAG.

Works cleanly in two modes:
1. Full hybrid mode (set VEDIC_LLM_MODEL_PATH env var to exported fine-tuned LFM2.5-230M).
2. Deterministic Engine + Citation RAG mode (zero GPU / zero PyTorch required).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pydantic import BaseModel, Field

from src.astronomy.eclipses import check_eclipse_condition
from src.astronomy.panchanga import calculate_panchanga, compare_astronomical_models
from src.astronomy.siddhanta import derived_mahayuga_identities
from src.inference.engine import HybridVedicAstronomyEngine
from src.retrieval.rag import BM25Retriever
from src.sanskrit.transliteration import devanagari_to_iast, iast_to_devanagari

PROCESSED_CHUNKS = ROOT / "data" / "processed" / "chunks.jsonl"
MODEL_PATH = os.environ.get("VEDIC_LLM_MODEL_PATH") or None

_retriever = BM25Retriever.from_default_knowledge(PROCESSED_CHUNKS if PROCESSED_CHUNKS.exists() else None)
_engine = HybridVedicAstronomyEngine(model_path=MODEL_PATH, retriever=_retriever)


class ChatRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    top_k_rag: int = Field(default=3, ge=1, le=10)


class PanchangaRequest(BaseModel):
    year: int = Field(..., ge=1, le=4000)
    month: int = Field(..., ge=1, le=12)
    day: int = Field(..., ge=1, le=31)
    hour: float | None = Field(default=6.0, ge=0.0, lt=24.0)
    latitude_deg: float = Field(default=23.1765, ge=-66.0, le=66.0)
    longitude_deg: float = Field(default=75.7885, ge=-180.0, le=180.0)
    tz_offset_hours: float = Field(default=5.5, ge=-12.0, le=14.0)
    method: str = Field(default="modern_analytical")


class TransliterateRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=1000)
    direction: str = Field(default="deva_to_iast")


def create_app() -> Any:
    from fastapi import FastAPI
    from fastapi.responses import HTMLResponse

    app = FastAPI(
        title="Vedic Astronomy (Jyotiṣa Gaṇita) API",
        version="0.1.0",
        description="Hybrid LFM2.5-230M + Deterministic Siddhāntic/Modern Astronomy Engine + Citation RAG.",
    )

    @app.get("/", response_class=HTMLResponse)
    def home() -> str:
        html_path = Path(__file__).parent / "index.html"
        return html_path.read_text(encoding="utf-8")

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "mode": "hybrid_llm_tools_rag" if _engine.model is not None else "deterministic_tools_and_rag_only",
            "model_path": MODEL_PATH,
            "indexed_passages": len(_retriever.passages),
        }

    @app.post("/api/chat")
    def chat(req: ChatRequest) -> dict[str, Any]:
        return _engine.answer(req.query, top_k_rag=req.top_k_rag)

    @app.post("/api/panchanga")
    def panchanga(req: PanchangaRequest) -> dict[str, Any]:
        return calculate_panchanga(
            req.year,
            req.month,
            req.day,
            hour=req.hour,
            latitude_deg=req.latitude_deg,
            longitude_deg=req.longitude_deg,
            tz_offset_hours=req.tz_offset_hours,
            method=req.method,
        )

    @app.post("/api/compare")
    def compare(req: PanchangaRequest) -> dict[str, Any]:
        return compare_astronomical_models(
            req.year, req.month, req.day, hour=req.hour or 6.0, tz_offset_hours=req.tz_offset_hours
        )

    @app.post("/api/eclipse")
    def eclipse(req: PanchangaRequest) -> dict[str, Any]:
        return check_eclipse_condition(
            req.year, req.month, req.day, hour=req.hour or 12.0, tz_offset_hours=req.tz_offset_hours, method=req.method
        )

    @app.get("/api/constants/{model}")
    def constants(model: str) -> dict[str, Any]:
        return derived_mahayuga_identities(model)

    @app.post("/api/transliterate")
    def transliterate(req: TransliterateRequest) -> dict[str, str]:
        if req.direction == "iast_to_deva":
            return {"input": req.text, "output": iast_to_devanagari(req.text), "direction": req.direction}
        return {"input": req.text, "output": devanagari_to_iast(req.text), "direction": "deva_to_iast"}

    return app


try:
    app = create_app()
except ImportError:
    app = None
