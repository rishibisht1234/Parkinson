import os
import logging
from groq import Groq

logger = logging.getLogger("llm")
logging.basicConfig(level=logging.INFO)

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

_client = None

def _get_client():
    global _client

    if _client is not None:
        return _client

    if not GROQ_API_KEY:
        logger.warning("GROQ_API_KEY not set")
        return None

    try:
        _client = Groq(api_key=GROQ_API_KEY)
        logger.info("Groq client initialized")
        return _client

    except Exception:
        logger.exception("Failed to initialize Groq client")
        return None


def call_llm(facts: dict) -> str:
    client = _get_client()
    if client is None:
        return _fallback_explanation(facts)

    system_prompt = (
        "You are a medical AI explanation assistant.\n\n"
        "STRICT RULES:\n"
        "- Do NOT diagnose any disease\n"
        "- Do NOT give medical advice\n"
        "- Do NOT suggest treatment or medication\n"
        "- Do NOT mention biomarkers or tests\n"
        "- Do NOT introduce new facts\n"
        "- Only explain what the risk level generally means\n"
        "- Use calm, non-alarming language\n"
        "- Always include a disclaimer\n"
    )

    user_prompt = (
        f"Risk score: {facts.get('risk_score')}\n"
        f"Risk band: {facts.get('risk_band')}\n\n"
        "Explain what this risk level generally means for a user.\n"
        "You may suggest only general, non-medical next steps.\n"
    )

    try:
        response = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.2,
            max_tokens=220,
        )

        return response.choices[0].message.content.strip()

    except Exception:
        logger.exception("Groq call failed")
        return _fallback_explanation(facts)


def _fallback_explanation(facts: dict) -> str:
    band = facts.get("risk_band", "Unknown Risk")

    return (
        f"The assessed risk level is {band}. "
        "This result is based on an AI-driven screening process "
        "and does not represent a medical diagnosis. "
        "If you have concerns, consider seeking guidance from "
        "a qualified healthcare professional."
    )
