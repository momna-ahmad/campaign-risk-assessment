"""
score_campaigns.py
------------------
CLI wrapper around RiskScoringEngine so existing batch commands remain unchanged.
"""

import sys
import argparse
from scorer import RiskScoringEngine, GEMINI_API_KEY, GROQ_API_KEY


def main():
    parser = argparse.ArgumentParser(description="FundXProut AI Risk Scorer")
    parser.add_argument("--test", action="store_true",
                        help="Score only the first unscored campaign (for testing)")
    parser.add_argument("--all", action="store_true",
                        help="Re-score ALL campaigns, even those already scored")
    parser.add_argument("--campaign-id", type=str, default=None,
                        help="Score one specific campaign by id")
    args = parser.parse_args()

    if not GEMINI_API_KEY and not GROQ_API_KEY:
        print("[WARN] WARNING: No LLM API keys found. Will use default scores (5.0).")

    engine = RiskScoringEngine()
    try:
        print("\n[*] Loading model files...")
        engine.load_artifacts()
        print(f"   [OK] Model loaded - expects {len(engine.feature_cols)} features")
        print("\n[*] Connecting to Supabase...")
        engine.connect_supabase()
    except Exception as e:
        print(f"❌ ERROR: {e}")
        sys.exit(1)

    summary = engine.score_and_persist_batch(
        campaign_id=args.campaign_id,
        score_all=args.all,
        test_only=args.test,
    )

    if summary["scored_count"] == 0 and summary["failed_count"] == 0:
        print("[OK] No campaigns need scoring. All done!")
        return

    print("\n" + "=" * 60)
    print(f"[DONE] Scored {summary['scored_count']} campaign(s). Failed: {summary['failed_count']}")
    if summary["failed_count"] > 0:
        print("   Failed campaigns still have risk_score = null in Supabase.")
        print("   Re-run the script to retry them.")


if __name__ == "__main__":
    main()