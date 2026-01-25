import os
import logging
from groq import Groq

logger = logging.getLogger("educational_llm")

_client = None


def _get_client():
    global _client

    if _client is not None:
        return _client

    api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        logger.warning("GROQ_API_KEY not set for educational chat")
        return None

    try:
        _client = Groq(api_key=api_key)
        logger.info("Groq client initialized for educational chat")
        return _client
    except Exception:
        logger.exception("Failed to initialize Groq client")
        return None


def educational_chat(question: str) -> str:
    client = _get_client()
    if client is None:
        return _fallback_answer()

    system_prompt = (
        "You are an educational health assistant.\n\n"
        "RULES:\n"
        "- Provide general educational information only\n"
        "- Do NOT provide medical advice\n"
        "- Do NOT diagnose conditions\n"
        "- Do NOT personalize responses\n"
        "- Use neutral, factual language\n"
        "- Always include an educational disclaimer\n"
    )

    user_prompt = (
        f"Question: {question}\n\n"
        "Answer this question in a general, educational manner."
    )

    try:
        response = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.3,
            max_tokens=300,
        )

        return response.choices[0].message.content.strip()

    except Exception:
        logger.exception("Educational LLM call failed")
        return _fallback_answer()


def _fallback_answer() -> str:
    return (
        "This system can provide general educational information about neurological "
        "conditions and AI-based screening. It cannot provide medical advice or diagnoses."
    )
