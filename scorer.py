"""
scorer.py
---------
Shared FundXProut AI Risk Assessment core logic used by both
the CLI script (score_campaigns.py) and FastAPI (app.py).
"""

import os
import json
import re
import time
import warnings
from datetime import datetime, timezone

import joblib
import pandas as pd
from dotenv import load_dotenv
from supabase import create_client, Client

warnings.filterwarnings("ignore")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(SCRIPT_DIR, ".env"))

GEMINI_API_KEY       = os.getenv("GEMINI_API_KEY", "")
GROQ_API_KEY         = os.getenv("GROQ_API_KEY", "")
SUPABASE_URL         = os.getenv("SUPABASE_URL", "")
SUPABASE_SERVICE_KEY = os.getenv("SUPABASE_SERVICE_KEY", "")
SUPABASE_KEY         = SUPABASE_SERVICE_KEY or os.getenv("SUPABASE_ANON_KEY", "")

MODELS_DIR    = os.path.join(SCRIPT_DIR, "models")
MODEL_PATH    = os.path.join(MODELS_DIR, "risk_model.pkl")
METADATA_PATH = os.path.join(MODELS_DIR, "risk_model_metadata.json")
FEATURES_PATH = os.path.join(MODELS_DIR, "feature_columns.json")

LLM_FEATURES = [
    "problem_statement", "proof_of_capability", "idea_clarity",
    "differentiation", "gtm_strategy", "business_model",
    "vagueness", "credibility",
]

SCORING_PROMPT = """You are an expert venture capital analyst evaluating crowdfunding campaigns.
Analyze the campaign below. Rate it on 8 dimensions from 1 (worst) to 10 (best), and provide a concise 1-2 sentence explanation/reasoning of why you assigned that specific rating for each dimension.

Dimensions:
- problem_statement   : Does it clearly define a real, important problem?
- proof_of_capability : Does the team show evidence they can deliver (skills, prototypes, track record)?
- idea_clarity        : Is the product or service explained clearly and concisely?
- differentiation     : What makes this meaningfully different from existing solutions?
- gtm_strategy        : Is there a credible go-to-market or distribution strategy?
- business_model      : Is there a viable, sustainable way to make money?
- vagueness           : How vague or buzzword-heavy is the pitch? (1=very clear, 10=very vague)
- credibility         : Does the overall pitch feel trustworthy and professional?

Campaign Title    : {title}
Campaign Category : {category}
Campaign Description:
{description}

Respond with ONLY a valid JSON object matching the schema below. No markdown formatting, no prefix/suffix text, no explanations outside of the JSON.
Schema:
{{
  "scores": {{
    "problem_statement": 7,
    "proof_of_capability": 5,
    "idea_clarity": 8,
    "differentiation": 6,
    "gtm_strategy": 4,
    "business_model": 7,
    "vagueness": 3,
    "credibility": 6
  }},
  "reasons": {{
    "problem_statement": "Concise reasoning for the problem statement score...",
    "proof_of_capability": "Concise reasoning for the proof of capability score...",
    "idea_clarity": "Concise reasoning for the idea clarity score...",
    "differentiation": "Concise reasoning for the differentiation score...",
    "gtm_strategy": "Concise reasoning for the gtm strategy score...",
    "business_model": "Concise reasoning for the business model score...",
    "vagueness": "Concise reasoning for the vagueness score...",
    "credibility": "Concise reasoning for the credibility score..."
  }}
}}"""


class RiskScoringEngine:
    def __init__(self):
        self.model = None
        self.feature_cols: list[str] = []
        self.supabase: Client | None = None

    def load_artifacts(self) -> None:
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(f"random_forest_risk_model.pkl not found at {MODEL_PATH}")

        self.model = joblib.load(MODEL_PATH)

        if os.path.exists(METADATA_PATH):
            with open(METADATA_PATH, "r", encoding="utf-8") as f:
                metadata = json.load(f)
            cols = metadata.get("all_input_features") or metadata.get("feature_columns")
            if isinstance(cols, list) and len(cols) > 0:
                self.feature_cols = cols
        elif os.path.exists(FEATURES_PATH):
            with open(FEATURES_PATH, "r", encoding="utf-8") as f:
                self.feature_cols = json.load(f)

        # Fallback to pipeline input feature names if available
        if not self.feature_cols and hasattr(self.model, "feature_names_in_"):
            self.feature_cols = list(self.model.feature_names_in_)

    def connect_supabase(self) -> Client:
        if not SUPABASE_URL or not SUPABASE_KEY:
            raise RuntimeError("SUPABASE_URL and SUPABASE_SERVICE_KEY must be set in environment/.env")
        if self.supabase is None:
            self.supabase = create_client(SUPABASE_URL, SUPABASE_KEY)
        return self.supabase

    @property
    def is_ready(self) -> bool:
        return self.model is not None

    def score_with_gemini(self, title: str, description: str, category: str) -> tuple[dict, dict] | None:
        try:
            from google import genai
            client = genai.Client(api_key=GEMINI_API_KEY)
            prompt = SCORING_PROMPT.format(
                title=title or "Untitled",
                description=(description or "No description provided.")[:3000],
                category=category or "Other",
            )
            response = client.models.generate_content(
                model="gemini-2.5-flash",
                contents=prompt,
            )
            raw = re.sub(r"```json\s*|\s*```", "", response.text.strip()).strip()
            data = json.loads(raw)

            scores = data.get("scores", {})
            reasons = data.get("reasons", {})

            for key in LLM_FEATURES:
                if key not in scores:
                    raise ValueError(f"Missing score key: {key}")
                scores[key] = float(scores[key])

            for key in LLM_FEATURES:
                if key not in reasons or not reasons[key]:
                    reasons[key] = "No specific reasoning provided."

            print(f"  [OK] Gemini scored: {scores}")
            return scores, reasons
        except Exception as e:
            print(f"  [WARN] Gemini failed: {e}")
            return None

    def score_with_groq(self, title: str, description: str, category: str) -> tuple[dict, dict] | None:
        try:
            from groq import Groq
            client = Groq(api_key=GROQ_API_KEY)
            prompt = SCORING_PROMPT.format(
                title=title or "Untitled",
                description=(description or "No description provided.")[:3000],
                category=category or "Other",
            )
            response = client.chat.completions.create(
                model="llama-3.3-70b-versatile",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.1,
            )
            raw = re.sub(r"```json\s*|\s*```", "", response.choices[0].message.content.strip()).strip()
            data = json.loads(raw)

            scores = data.get("scores", {})
            reasons = data.get("reasons", {})

            for key in LLM_FEATURES:
                if key not in scores:
                    raise ValueError(f"Missing score key: {key}")
                scores[key] = float(scores[key])

            for key in LLM_FEATURES:
                if key not in reasons or not reasons[key]:
                    reasons[key] = "No specific reasoning provided."

            print(f"  [OK] Groq scored: {scores}")
            return scores, reasons
        except Exception as e:
            print(f"  [WARN] Groq failed: {e}")
            return None

    def get_llm_scores(self, title: str, description: str, category: str) -> tuple[dict, dict, str]:
        if GEMINI_API_KEY:
            res = self.score_with_gemini(title, description, category)
            if res:
                return res[0], res[1], "gemini"

        if GROQ_API_KEY:
            res = self.score_with_groq(title, description, category)
            if res:
                return res[0], res[1], "groq"

        print("  [WARN] All LLMs unavailable - using neutral defaults (5.0)")
        default_scores = {k: 5.0 for k in LLM_FEATURES}
        default_reasons = {k: "Default assessment given due to LLM api timeout or limit." for k in LLM_FEATURES}
        return default_scores, default_reasons, "default"

    @staticmethod
    def compute_prep_time_days(created_at_str: str | None) -> float:
        if not created_at_str:
            return 7.0
        try:
            created_at = datetime.fromisoformat(created_at_str.replace("Z", "+00:00"))
            return max(0.0, (datetime.now(timezone.utc) - created_at).total_seconds() / 86400)
        except Exception:
            return 7.0

    def build_feature_vector(self, campaign: dict, llm_scores: dict, prep_days: float) -> pd.DataFrame:
        row = {}

        goal_in_eth = float(campaign.get("funding_goal") or 0)
        row["goal"] = goal_in_eth * 3500

        for key in LLM_FEATURES:
            row[key] = llm_scores.get(key, 5.0)

        row["staff_pick"] = 0
        row["prelaunch_activated"] = 0
        has_video = bool(campaign.get("product_demo_url") or campaign.get("video"))
        row["video_present"] = 1 if has_video else 0
        row["duration_days"] = float(campaign.get("duration") or 30)
        row["prep_time_days"] = prep_days

        campaign_category = (campaign.get("category") or "Other").strip()
        row["ctg"] = campaign_category
        cat_col = f"industry_category_{campaign_category}"

        if self.feature_cols:
            for col in self.feature_cols:
                if col.startswith("industry_category_") and col not in row:
                    row[col] = 0

            if cat_col in self.feature_cols:
                row[cat_col] = 1

            df = pd.DataFrame([row])
            df = df.reindex(columns=self.feature_cols, fill_value=0)
            return df

        if cat_col:
            row[cat_col] = 1
        return pd.DataFrame([row])

    def predict_campaign(self, campaign: dict, force_rescore_llm: bool = False) -> dict:
        """Runs LLM extraction (or reuses DB scores) + RF inference without writing to DB."""
        if not self.is_ready:
            self.load_artifacts()

        title = campaign.get("title") or "Untitled"
        existing = {k: campaign.get(k) for k in LLM_FEATURES}
        has_existing = all(existing.get(k) is not None for k in LLM_FEATURES)
        existing_reasons = campaign.get("ai_reasons")
        has_existing_reasons = isinstance(existing_reasons, dict) and len(existing_reasons) > 0

        if not force_rescore_llm and has_existing and has_existing_reasons:
            llm_scores = {k: float(existing[k]) for k in LLM_FEATURES}
            llm_reasons = existing_reasons
            llm_source = "database"
            print("  [OK] Using existing scores and reasons from database.")
        else:
            print("  [LLM] Missing scores or reasons - calling Gemini/Groq...")
            llm_scores, llm_reasons, llm_source = self.get_llm_scores(
                title=title,
                description=campaign.get("description") or "",
                category=campaign.get("category") or "Other",
            )

        prep_days = self.compute_prep_time_days(campaign.get("created_at"))
        X = self.build_feature_vector(campaign, llm_scores, prep_days)
        prob_success = float(self.model.predict_proba(X)[0][1])
        risk_score = round((1 - prob_success) * 10, 4)

        risk_label = "Low" if risk_score < 4 else "Medium" if risk_score < 7 else "High"

        return {
            "risk_score": risk_score,
            "risk_label": risk_label,
            "success_probability": round(prob_success, 4),
            "ai_prep_time_days": float(prep_days),
            "llm_source": llm_source,
            "scores": llm_scores,
            "ai_reasons": llm_reasons,
            "used_existing_llm": (not force_rescore_llm and has_existing and has_existing_reasons),
        }

    def score_and_persist_batch(
        self,
        campaign_id: str | None = None,
        score_all: bool = False,
        test_only: bool = False,
        rate_limit_sleep: float = 4.0,
    ) -> dict:
        """Fetches matching campaigns from Supabase, scores each, and updates Supabase."""
        if not self.is_ready:
            self.load_artifacts()
        sb = self.connect_supabase()

        query = sb.table("campaigns").select(
            "id, title, description, category, funding_goal, duration, "
            "created_at, product_demo_url, risk_score, ai_reasons, "
            "problem_statement, proof_of_capability, idea_clarity, "
            "differentiation, gtm_strategy, business_model, vagueness, credibility"
        )

        if campaign_id:
            query = query.eq("id", campaign_id)

        if not score_all:
            query = query.is_("risk_score", "null")

        campaigns = query.execute().data or []

        if not campaigns:
            return {"scored_count": 0, "failed_count": 0, "results": []}

        if test_only:
            campaigns = campaigns[:1]

        success_count = 0
        fail_count = 0
        results = []

        for i, campaign in enumerate(campaigns, 1):
            cid = str(campaign["id"])
            title = campaign.get("title") or "Untitled"
            print(f"\n[{i}/{len(campaigns)}] Scoring: \"{title}\" (id: {cid[:8]}...)")

            try:
                pred = self.predict_campaign(campaign)
                print(f"  [DATA] Risk Score: {pred['risk_score']:.2f}/10 ({pred['risk_label']} Risk)")

                update_payload = {
                    "risk_score": pred["risk_score"],
                    "ai_prep_time_days": pred["ai_prep_time_days"],
                    "ai_reasons": pred["ai_reasons"],
                }

                if not pred["used_existing_llm"]:
                    update_payload.update(pred["scores"])

                sb.table("campaigns").update(update_payload).eq("id", cid).execute()
                print("  [OK] Saved to Supabase")

                success_count += 1
                results.append({
                    "campaign_id": cid,
                    "title": title,
                    "status": "scored",
                    "risk_score": pred["risk_score"],
                    "risk_label": pred["risk_label"],
                    "success_probability": pred["success_probability"],
                    "llm_source": pred["llm_source"],
                    "scores": pred["scores"],
                    "ai_reasons": pred["ai_reasons"],
                })
            except Exception as e:
                print(f"  [FAIL] Failed to score campaign {cid[:8]}: {e}")
                fail_count += 1
                results.append({
                    "campaign_id": cid,
                    "title": title,
                    "status": "failed",
                    "error": str(e),
                })

            if i < len(campaigns) and rate_limit_sleep > 0:
                time.sleep(rate_limit_sleep)

        return {
            "scored_count": success_count,
            "failed_count": fail_count,
            "results": results,
        }