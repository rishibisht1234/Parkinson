import os
import logging
from openai import AzureOpenAI

# -------------------------------------------------
# Logging (shows up in Azure App Service logs)
# -------------------------------------------------
logger = logging.getLogger("azure_llm")
logging.basicConfig(level=logging.INFO)

# -------------------------------------------------
# Environment variables
# -------------------------------------------------
AZURE_OPENAI_API_KEY = os.getenv("AZURE_OPENAI_API_KEY")
AZURE_OPENAI_ENDPOINT = os.getenv("AZURE_OPENAI_ENDPOINT")
AZURE_OPENAI_DEPLOYMENT = os.getenv("AZURE_OPENAI_DEPLOYMENT")
AZURE_OPENAI_API_VERSION = os.getenv(
    "AZURE_OPENAI_API_VERSION", "2024-02-15-preview"
)

# -------------------------------------------------
# Lazy Azure OpenAI client (important for Azure)
# -------------------------------------------------
_client = None


def _get_client():
    global _client

    if _client is not None:
        return _client

    if not AZURE_OPENAI_API_KEY:
        logger.warning("AZURE_OPENAI_API_KEY not set")
        return None

    if not AZURE_OPENAI_ENDPOINT:
        logger.warning("AZURE_OPENAI_ENDPOINT not set")
        return None

    if not AZURE_OPENAI_DEPLOYMENT:
        logger.warning("AZURE_OPENAI_DEPLOYMENT not set")
        return None

    try:
        _client = AzureOpenAI(
            api_key=AZURE_OPENAI_API_KEY,
            api_version=AZURE_OPENAI_API_VERSION,
            azure_endpoint=AZURE_OPENAI_ENDPOINT,
        )
        logger.info("Azure OpenAI client initialized")
        return _client

    except Exception:
        logger.exception("Failed to initialize Azure OpenAI client")
        return None


# -------------------------------------------------
# Public LLM call (SAFE + GUARDED)
# -------------------------------------------------
def call_llm(facts: dict) -> str:
    """
    Uses Azure OpenAI to generate a cautious explanation
    using ONLY risk_score and risk_band.

    Falls back safely if LLM is unavailable.
    """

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
            model=AZURE_OPENAI_DEPLOYMENT,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.2,
            max_tokens=220,
        )

        return response.choices[0].message.content.strip()

    except Exception:
        logger.exception("Azure OpenAI call failed")
        return _fallback_explanation(facts)


# -------------------------------------------------
# Deterministic fallback (CRITICAL)
# -------------------------------------------------
def _fallback_explanation(facts: dict) -> str:
    """
    Safe explanation when LLM is unavailable.
    Deterministic, non-medical, and compliant.
    """

    band = facts.get("risk_band", "Unknown Risk")

    return (
        f"The assessed risk level is {band}. "
        "This result is based on an AI-driven screening process "
        "and does not represent a medical diagnosis. "
        "If you have concerns, consider seeking guidance from "
        "a qualified healthcare professional."
    )
