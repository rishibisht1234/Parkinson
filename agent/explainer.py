from agent.azure_llm import call_llm

class NeuroRiskAgent:
    """
    Lightweight agent that delegates explanation
    to an LLM using only model outputs.
    """

    def explain(self, prediction: dict):
        """
        prediction must contain:
        - risk_score (float)
        - risk_band (str)
        """

        facts = {
            "risk_score": prediction.get("risk_score"),
            "risk_band": prediction.get("risk_band")
        }

        try:
            llm_text = call_llm(facts)
            return {
                "risk_score": facts["risk_score"],
                "risk_band": facts["risk_band"],
                "explanation": llm_text,
                "source": "llm"
            }

        except Exception as e:
            # Hard fail-safe (should rarely trigger now)
            return {
                "risk_score": facts["risk_score"],
                "risk_band": facts["risk_band"],
                "explanation": self._fallback_text(facts),
                "source": "fallback"
            }

    def _fallback_text(self, facts: dict) -> str:
        band = facts.get("risk_band", "Unknown")

        return (
            f"The assessed risk level is {band}. "
            "This result represents an AI-based screening outcome "
            "and is not a medical diagnosis."
        )
