from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, Optional

import joblib
import pandas as pd
from fastapi import FastAPI
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from guardrails.input_guard import check_input_guardrail
from guardrails.output_guard import check_output_guardrail

try:
    from mlops.monitoring import log_prediction_event, summarize_prediction_logs
except Exception:
    def log_prediction_event(*args: Any, **kwargs: Any) -> None:
        return None

    def summarize_prediction_logs() -> Dict[str, Any]:
        return {"status": "monitoring_disabled"}

ETA_MODEL_PATH = Path("models/eta_pipeline.joblib")
CANCEL_MODEL_PATH = Path("models/cancel_pipeline.joblib")
THRESHOLD_PATH = Path("models/cancel_threshold.json")
RAG_PROMPT_PATH = Path("prompts/rag_answer.txt")
TRIAGE_PROMPT_PATH = Path("prompts/triage_zero_shot.txt")

app = FastAPI(
    title="Zomato Order Intelligence Platform API",
    version="1.0.0",
    description="Unified ETA prediction, cancellation-risk scoring, and policy-grounded support assistant.",
)


class OrderRequest(BaseModel):
    order_id: int = Field(default=999001)
    customer_id: int = Field(default=1)
    restaurant_id: int = Field(default=1)
    order_ts: str = Field(default="2026-03-15 19:45")
    city: str = Field(default="Bengaluru")
    items: int = Field(default=3, ge=1)
    order_value_inr: float = Field(default=540.0, gt=0)
    distance_km: Optional[float] = Field(default=4.2)
    prep_time_min: Optional[float] = Field(default=18.0)
    rider_load: Optional[float] = Field(default=2.0)
    weather: Optional[str] = Field(default="clear")
    payment_mode: str = Field(default="upi")
    promo_used: int = Field(default=0, ge=0, le=1)
    is_value_outlier: int = Field(default=0, ge=0, le=1)
    avg_prep_min: Optional[float] = Field(default=18.0)
    rating: Optional[float] = Field(default=4.2)
    price_tier: Optional[str] = Field(default="mid")
    cuisine: Optional[str] = Field(default="north_indian")


class SupportRequest(BaseModel):
    text: str = Field(..., min_length=1)
    mode: str = Field(default="qa", description="'qa' for policy answer or 'triage' for ticket classification")


class ServiceState:
    def __init__(self) -> None:
        self.eta_model = None
        self.cancel_model = None
        self.eta_model_error: Optional[str] = None
        self.cancel_model_error: Optional[str] = None
        self.cancel_threshold = 0.5
        self.cancel_model_name = "default"
        self.assistant = None
        self.rag_prompt = ""
        self.triage_prompt = ""

        if ETA_MODEL_PATH.exists():
            try:
                self.eta_model = joblib.load(ETA_MODEL_PATH)
            except Exception as exc:
                self.eta_model_error = str(exc)
        else:
            self.eta_model_error = f"Missing file: {ETA_MODEL_PATH}"

        if CANCEL_MODEL_PATH.exists():
            try:
                self.cancel_model = joblib.load(CANCEL_MODEL_PATH)
            except Exception as exc:
                self.cancel_model_error = str(exc)
        else:
            self.cancel_model_error = f"Missing file: {CANCEL_MODEL_PATH}"

        if THRESHOLD_PATH.exists():
            try:
                thresh_cfg = json.loads(THRESHOLD_PATH.read_text(encoding="utf-8"))
                self.cancel_threshold = float(thresh_cfg.get("threshold", 0.5))
                self.cancel_model_name = str(thresh_cfg.get("selected_model", "default"))
            except Exception:
                pass

        try:
            from app.support_assistant import SupportAssistant
            self.assistant = SupportAssistant()
            if RAG_PROMPT_PATH.exists():
                self.rag_prompt = RAG_PROMPT_PATH.read_text(encoding="utf-8")
            if TRIAGE_PROMPT_PATH.exists():
                self.triage_prompt = TRIAGE_PROMPT_PATH.read_text(encoding="utf-8")
        except Exception as exc:
            print(f"SupportAssistant not loaded in this deployment: {exc}")
            self.assistant = None


_STATE: Optional[ServiceState] = None


def get_state() -> ServiceState:
    global _STATE
    if _STATE is None:
        _STATE = ServiceState()
    return _STATE


def _safe_log_event(endpoint: str, payload: Dict[str, Any], resp: Dict[str, Any], latency_ms: float) -> None:
    try:
        log_prediction_event(endpoint, payload, resp, latency_ms)
    except Exception:
        pass


def _safe_summary() -> Dict[str, Any]:
    try:
        return summarize_prediction_logs()
    except Exception:
        return {"status": "unavailable"}


@app.get("/")
def root() -> Dict[str, Any]:
    return {
        "service": "Zomato Order Intelligence Platform API",
        "status": "running",
        "endpoints": ["/health", "/predict/order", "/support/assist", "/docs"],
    }


@app.get("/health")
def health() -> Dict[str, Any]:
    st = get_state()
    return {
        "status": "ok",
        "eta_model_loaded": st.eta_model is not None,
        "eta_model_error": st.eta_model_error,
        "cancel_model_loaded": st.cancel_model is not None,
        "cancel_model_error": st.cancel_model_error,
        "support_assistant_loaded": st.assistant is not None,
        "cancel_threshold": st.cancel_threshold,
        "monitoring": _safe_summary(),
    }


@app.post("/predict/order")
def predict_order(req: OrderRequest) -> Any:
    t0 = time.perf_counter()
    st = get_state()
    payload = req.model_dump()
    df_row = pd.DataFrame([payload])

    try:
        eta_min = float(st.eta_model.predict(df_row)[0]) if st.eta_model is not None else 30.0
        cancel_prob = float(st.cancel_model.predict_proba(df_row)[0, 1]) if st.cancel_model is not None else 0.1
        high_risk = bool(cancel_prob >= st.cancel_threshold)

        resp = {
            "order_id": req.order_id,
            "predicted_delivery_time_min": round(eta_min, 2),
            "cancellation_probability": round(cancel_prob, 4),
            "cancellation_threshold": st.cancel_threshold,
            "flag_high_cancellation_risk": high_risk,
        }
        latency_ms = (time.perf_counter() - t0) * 1000.0
        _safe_log_event("/predict/order", payload, resp, latency_ms)
        return resp
    except Exception as exc:
        return JSONResponse(
            status_code=500,
            content={
                "error": "prediction_failed",
                "detail": str(exc),
                "columns_sent": list(df_row.columns),
            },
        )


@app.post("/support/assist")
def support_assist(req: SupportRequest) -> Dict[str, Any]:
    t0 = time.perf_counter()
    st = get_state()
    payload = req.model_dump()

    guard_in = check_input_guardrail(req.text)
    if not guard_in.allowed:
        resp = {
            "blocked": True,
            "reason": guard_in.reason,
            "answer": "I cannot assist with that request. Please ask a Zomato help-centre policy or order support question.",
            "cited_doc_ids": [],
        }
        latency_ms = (time.perf_counter() - t0) * 1000.0
        _safe_log_event("/support/assist", payload, resp, latency_ms)
        return resp

    if st.assistant is None:
        resp = {
            "blocked": False,
            "mode": req.mode,
            "answer": "Support assistant ML packages are not included in this lightweight Vercel deployment.",
            "cited_doc_ids": [],
        }
        latency_ms = (time.perf_counter() - t0) * 1000.0
        _safe_log_event("/support/assist", payload, resp, latency_ms)
        return resp

    if req.mode == "triage":
        cat, valid, _ = st.assistant.classify_ticket(guard_in.sanitized_text, st.triage_prompt)
        resp = {
            "blocked": False,
            "mode": "triage",
            "category": cat,
            "valid": valid,
        }
    else:
        raw_ans = st.assistant.answer_policy_question(guard_in.sanitized_text, st.rag_prompt, top_k=2)
        guard_out = check_output_guardrail(raw_ans["answer"], allowed_doc_ids=st.assistant.doc_ids)
        resp = {
            "blocked": False,
            "mode": "qa",
            "answer": guard_out.final_text,
            "cited_doc_ids": guard_out.cited_doc_ids,
            "retrieved_doc_ids": raw_ans["retrieved_doc_ids"],
        }

    latency_ms = (time.perf_counter() - t0) * 1000.0
    _safe_log_event("/support/assist", payload, resp, latency_ms)
    return resp
