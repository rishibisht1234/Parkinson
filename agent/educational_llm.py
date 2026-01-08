import os
import logging
from openai import AzureOpenAI

logger = logging.getLogger("educational_llm")

_client = None


def _get_client():
    global _client

    if _client is not None:
        return _client

    api_key = os.getenv("AZURE_OPENAI_API_KEY")
    endpoint = os.getenv("AZURE_OPENAI_ENDPOINT")
    deployment = os.getenv("AZURE_OPENAI_DEPLOYMENT")

    if not all([api_key, endpoint, deployment]):
        logger.warning("Azure OpenAI not configured for educational chat")
        return None

    try:
        _client = AzureOpenAI(
            api_key=api_key,
            api_version="2024-02-15-preview",
            azure_endpoint=endpoint,
        )
        return _client
    except Exception:
        logger.exception("Failed to initialize Azure OpenAI client")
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
            model=os.getenv("AZURE_OPENAI_DEPLOYMENT"),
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
