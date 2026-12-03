"""
app.py
------
FastAPI service wrapping FundXProut's AI Risk Assessment Engine.
"""

import os
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, HTTPException, Header, BackgroundTasks, Depends
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from scorer import RiskScoringEngine

API_SECRET_KEY = os.getenv("AI_SERVICE_API_KEY", "")  # Optional auth header for production
engine = RiskScoringEngine()


@asynccontextmanager
async def lifespan(app: FastAPI):
    engine.load_artifacts()
    engine.connect_supabase()
    print(f"[OK] FastAPI startup complete - loaded {len(engine.feature_cols)} features")
    yield


app = FastAPI(
    title="FundXProut AI Risk Assessment API",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Restrict to your Next.js domain in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def verify_api_key(x_api_key: Optional[str] = Header(default=None)):
    """Enforces X-API-Key if AI_SERVICE_API_KEY is set in .env."""
    if API_SECRET_KEY and x_api_key != API_SECRET_KEY:
        raise HTTPException(status_code=401, detail="Invalid or missing X-API-Key")


# ── Request / Response Models ────────────────────────────────────────────────

class ScoreBatchRequest(BaseModel):
    campaign_id: Optional[str] = Field(default=None, description="Specific campaign UUID to score")
    all: bool = Field(default=False, description="Re-score all campaigns, even already scored ones")
    test: bool = Field(default=False, description="Score only 1 matching campaign")
    background: bool = Field(default=False, description="Run asynchronously in background and return immediately")


class PreviewCampaignRequest(BaseModel):
    title: str
    description: str = ""
    category: str = "Other"
    funding_goal: float = Field(default=0.0, description="Funding goal in ETH")
    duration: float = Field(default=30.0, description="Campaign duration in days")
    product_demo_url: Optional[str] = None
    created_at: Optional[str] = None


# ── Endpoints ────────────────────────────────────────────────────────────────

@app.get("/health")
def health_check():
    return {
        "status": "ok" if engine.is_ready else "degraded",
        "model_loaded": engine.is_ready,
        "feature_count": len(engine.feature_cols),
    }


@app.post("/score", dependencies=[Depends(verify_api_key)])
def score_campaigns(req: ScoreBatchRequest, background_tasks: BackgroundTasks):
    """
    Mirrors score_campaigns.py behavior:
    - {"campaign_id": "..."} -> scores that campaign and updates Supabase
    - {} -> scores all unscored campaigns (risk_score IS NULL)
    - {"all": true} -> re-scores all campaigns
    """
    if req.background:
        background_tasks.add_task(
            engine.score_and_persist_batch,
            campaign_id=req.campaign_id,
            score_all=req.all,
            test_only=req.test,
        )
        return {
            "status": "queued",
            "message": "Scoring job started in the background.",
            "campaign_id": req.campaign_id,
        }

    try:
        summary = engine.score_and_persist_batch(
            campaign_id=req.campaign_id,
            score_all=req.all,
            test_only=req.test,
        )
        return {
            "status": "completed",
            **summary,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/score/preview", dependencies=[Depends(verify_api_key)])
def preview_campaign_score(req: PreviewCampaignRequest):
    """Scores a campaign payload without reading from or writing to Supabase."""
    try:
        pred = engine.predict_campaign(req.model_dump(), force_rescore_llm=True)
        return {
            "status": "completed",
            "risk_score": pred["risk_score"],
            "risk_label": pred["risk_label"],
            "success_probability": pred["success_probability"],
            "llm_source": pred["llm_source"],
            "scores": pred["scores"],
            "ai_reasons": pred["ai_reasons"],
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))