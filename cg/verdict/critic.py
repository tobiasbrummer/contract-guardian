"""
LLM-based critic for final verdict via OpenAI-compatible API.

This module provides the LLM-based final evaluation stage. It takes the
evidence collected from all analysis modules and generates a human-readable
verdict with risk classification.

API Backend:
    llama.cpp server with OpenAI-compatible API (via router)
    Supports any model the router can serve

Evaluation Process:
    1. Build prompt from evidence and context
    2. Send to llama.cpp server via OpenAI API
    3. Parse JSON response (GBNF grammar ensures valid structure)
    4. Return ChangeVerdict with classification and explanation

GBNF Grammar:
    Uses grammar-constrained decoding to force valid JSON output.
    The grammar enforces chain-of-thought by requiring "reasoning"
    field BEFORE "label" and "severity" fields.

Output Format:
    ChangeVerdict with:
    - change_type: TRIVIAL, SEMANTIC, CONTENT, or CRITICAL
    - risk_score: 0.0 to 1.0
    - explanation: German text explaining the verdict
    - evidence_summary: Summary of input evidence

Example:
    >>> from cg.models import Settings
    >>> settings = Settings()
    >>> critic = LLMCritic(settings)
    >>> verdict = critic.evaluate(evidence, context_before="", context_after="")
    >>> print(f"{verdict.change_type}: {verdict.explanation}")
    >>> print(f"Risk: {verdict.risk_score:.0%}")
"""

from __future__ import annotations

import json
import logging
import re
from enum import Enum
from pathlib import Path
from typing import Any

import httpx

from cg.models.config import Settings
from cg.models.evidence import ChangeType, ChangeVerdict, SentenceEvidence
from cg.verdict.prompts import (
    CRITIC_SYSTEM_PROMPT,
    build_full_prompt,
    format_evidence_summary,
)

# Load GBNF grammar
GRAMMAR_PATH = Path(__file__).parent / "grammar.gbnf"
if not GRAMMAR_PATH.exists():
    raise FileNotFoundError(f"Grammar file not found at {GRAMMAR_PATH}")
VERDICT_GRAMMAR = GRAMMAR_PATH.read_text()

logger = logging.getLogger(__name__)


class ChatTemplate(str, Enum):
    """Supported chat templates for different model families."""

    QWEN3 = "qwen3"
    MISTRAL = "mistral"
    CHATML = "chatml"


def detect_template(model_name: str) -> ChatTemplate:
    """Auto-detect chat template from model name."""
    name_lower = model_name.lower()

    if "qwen" in name_lower:
        return ChatTemplate.QWEN3
    elif "mistral" in name_lower or "ministral" in name_lower:
        return ChatTemplate.MISTRAL
    else:
        return ChatTemplate.CHATML


class LLMCritic:
    """
    OpenAI-compatible critic using llama.cpp server API.

    Uses an external llama.cpp server (via router) to evaluate contract
    changes and produce human-readable verdicts.

    Attributes:
        settings: Configuration with LLM API settings
        _http_client: HTTP client for API calls
        template: Auto-detected chat template for the model

    Example:
        >>> critic = LLMCritic(settings)
        >>> verdict = critic.evaluate(evidence)
        >>> print(verdict.change_type, verdict.risk_score)
    """

    def __init__(self, settings: Settings) -> None:
        """
        Initialize LLM critic.

        Args:
            settings: Settings with llm.base_url, llm.model, etc.
        """
        self.settings = settings
        self._http_client = httpx.Client(timeout=600.0)
        self._completion_url = f"{settings.llm.base_url}/completion"
        self.template = detect_template(settings.llm.model)

        logger.info(
            "LLMCritic initialized: model=%s, template=%s",
            settings.llm.model,
            self.template.value,
        )

    def evaluate(
        self,
        evidence: SentenceEvidence,
        context_before: str = "",  # noqa: ARG002
        context_after: str = "",  # noqa: ARG002
    ) -> ChangeVerdict:
        """
        Evaluate a change based on collected evidence using a THINK/JSON pattern.

        Builds prompt, calls LLM API with GBNF grammar constraint,
        and parses the guaranteed-valid JSON response.

        Args:
            evidence: SentenceEvidence from analysis pipeline
            context_before: Optional preceding sentence
            context_after: Optional following sentence

        Returns:
            ChangeVerdict with classification and explanation
        """
        user_prompt_text = build_full_prompt(evidence)

        # Build prompt with appropriate chat template
        full_prompt = self._build_chat_prompt(CRITIC_SYSTEM_PROMPT, user_prompt_text)

        #logger.debug(full_prompt)
        #logger.debug(VERDICT_GRAMMAR)

        # Prepare Payload
        payload = {
            "prompt": full_prompt,
            "grammar": VERDICT_GRAMMAR,
            "temperature": 0.1,
            "n_predict": 4096,
            "stream": False,
            "stop": ["}"],
        }

        if self.settings.llm.model:
            payload["model"] = self.settings.llm.model

        logger.debug("Sending request with <think> pattern to %s", self._completion_url)

        full_text = ""
        try:
            response = self._http_client.post(self._completion_url, json=payload)
            response.raise_for_status()
            result = response.json()
            generated_text = result.get("content", "")

            #logger.debug(response)

            # Combine and Parse
            # The full text contains the thinking block and the JSON
            full_text = generated_text
            if "}" not in full_text:  # Append closing brace if stop token stripped it
                full_text += "}"

            logger.debug("LLM raw response: %s", full_text)

            # The _parse_response method is robust enough to find the JSON
            parsed_result = self._parse_response(full_text)

        except (httpx.HTTPError, json.JSONDecodeError) as e:
            logger.error("LLM evaluation failed: %s", e)
            # Fallback to neutral verdict on error
            parsed_result = {
                "change_type": ChangeType.TRIVIAL,
                "risk_score": 0.0,
                "explanation": f"Fehler bei der Evaluation: {e!s}",
            }

        # The 'explanation' from JSON is now the primary reasoning
        explanation = parsed_result.get("explanation", "Keine Begründung vom LLM erhalten.")

        # Optional: Extract the thinking block for logging/debugging
        match = re.search(r"<think>(.*?)</think>", full_text, re.DOTALL)
        if match:
            thinking_monologue = match.group(1).strip()
            logger.debug("LLM thinking: %s", thinking_monologue)
            # Prepend thinking to the final explanation for full context
            explanation = f"LLM-Analyse:\n{thinking_monologue}\n\nFazit:\n{explanation}"

        return ChangeVerdict(
            change_type=parsed_result["change_type"],
            risk_score=parsed_result["risk_score"],
            explanation=explanation,
            evidence_summary=format_evidence_summary(evidence),
            sentence_idx_old=evidence.old_sentence_idx,
            sentence_idx_new=evidence.new_sentence_idx,
        )

    def _build_chat_prompt(self, system: str, user: str) -> str:
        """
        Constructs the chat prompt with appropriate template.

        Args:
            system: System message
            user: User message

        Returns:
            Formatted prompt string ending ready for assistant response/prefill
        """
        if self.template == ChatTemplate.QWEN3:
            # Qwen3 uses ChatML format
            return (
                f"<|im_start|>system\n{system}<|im_end|>\n"
                f"<|im_start|>user\n{user}<|im_end|>\n"
                f"<|im_start|>assistant\n"
            )
        elif self.template == ChatTemplate.MISTRAL:
            # Mistral/Ministral format
            return f"<s>[INST] {system}\n\n{user} [/INST]"
        else:
            # Default ChatML
            return (
                f"<|im_start|>system\n{system}<|im_end|>\n"
                f"<|im_start|>user\n{user}<|im_end|>\n"
                f"<|im_start|>assistant\n"
            )

    def evaluate_batch(
        self,
        evidences: list[SentenceEvidence],
        contexts: list[tuple[str, str]] | None = None,
    ) -> list[ChangeVerdict]:
        """
        Evaluate multiple changes sequentially.

        Args:
            evidences: List of SentenceEvidence from analysis pipeline
            contexts: Optional list of (before, after) context tuples

        Returns:
            List of ChangeVerdict, one per input evidence
        """
        if contexts is None:
            contexts = [("", "") for _ in evidences]

        return [self.evaluate(ev, ctx[0], ctx[1]) for ev, ctx in zip(evidences, contexts, strict=False)]

    def _parse_response(self, text: str) -> dict[str, Any]:
        """
        Parse LLM response to structured result.

        With GBNF grammar, the response is guaranteed valid JSON with:
        - reasoning: str (chain-of-thought)
        - change_type: str (trivial|paraphrase|modification|contradiction)
        - severity: int (0-100)

        Falls back to keyword detection if parsing still fails.

        Args:
            text: Raw LLM response text

        Returns:
            Dict with change_type (ChangeType), risk_score (float),
            and explanation (str)
        """
        # Clean up markdown code blocks if present
        clean_text = text.strip()

        # Remove <think> block if present to avoid confusing the JSON parser
        if "<think>" in clean_text:
            clean_text = re.sub(r"<think>.*?</think>", "", clean_text, flags=re.DOTALL).strip()

        if clean_text.startswith("```json"):
            clean_text = clean_text[7:]
        if clean_text.startswith("```"):
            clean_text = clean_text[3:]
        if clean_text.endswith("```"):
            clean_text = clean_text[:-3]

        clean_text = clean_text.strip()

        # Try direct parse first
        try:
            data = json.loads(clean_text)
            return self._validate_gbnf_result(data)
        except json.JSONDecodeError:
            pass

        # Try to extract JSON from wrapper text
        try:
            # Find JSON object
            start = clean_text.find("{")
            end = clean_text.rfind("}") + 1
            if start >= 0 and end > start:
                json_str = clean_text[start:end]
                # Attempt to sanitize unescaped newlines in strings
                try:
                    data = json.loads(json_str)
                except json.JSONDecodeError:
                    # Naive sanitizer: replace real newlines with \n inside the string

                    def escape_newlines(match: re.Match[str]) -> str:
                        content = match.group(2)
                        escaped = content.replace("\n", "\\n").replace("\r", "")
                        return f'{match.group(1)}"{escaped}"'

                    sanitized = re.sub(
                        r'("reasoning"\s*:\s*)"((?:[^"\\]|\\.)*)"',
                        escape_newlines,
                        json_str,
                        flags=re.DOTALL,
                    )
                    data = json.loads(sanitized)

                return self._validate_gbnf_result(data)
        except (json.JSONDecodeError, ValueError):
            pass

        # Fallback: keyword detection
        logger.warning("Failed to parse JSON, using fallback: %s", text[:100])
        return self._fallback_parse(text)

    def _validate_gbnf_result(self, data: dict[str, Any]) -> dict[str, Any]:
        """
        Validate GBNF-constrained result.

        Maps the GBNF output format to our internal format:
        - reasoning -> explanation
        - change_type -> change_type (ChangeType enum)
        - severity (0-100) -> risk_score (0.0-1.0)

        Args:
            data: Parsed JSON dict from GBNF-constrained LLM response

        Returns:
            Normalized dict ready for ChangeVerdict construction
        """
        # Map change_type to ChangeType
        change_type_str = data.get("change_type", "modification").lower()
        try:
            change_type = ChangeType(change_type_str)
        except ValueError:
            change_type = ChangeType.MODIFICATION

        # Map severity (0-100) to risk_score (0.0-1.0)
        # Handle edge cases: LLM might return very large integers or invalid values
        try:
            severity = int(data.get("severity", 50))
            # Clamp to valid range before conversion
            severity = max(0, min(100, severity))
            risk_score = severity / 100.0
        except (ValueError, TypeError, OverflowError):
            risk_score = 0.5  # Default to medium risk on error

        # Use reasoning as explanation
        explanation = data.get("reasoning", "Keine Begründung")

        return {
            "change_type": change_type,
            "risk_score": risk_score,
            "explanation": explanation,
        }

    def _fallback_parse(self, text: str) -> dict[str, Any]:
        """
        Fallback parsing when JSON fails.

        Uses keyword detection to infer change_type and risk_score
        from the response text.

        Args:
            text: Raw LLM response that failed JSON parsing

        Returns:
            Best-effort dict with inferred values
        """
        text_lower = text.lower()

        # Detect change type from keywords
        if "widerspruch" in text_lower or "contradiction" in text_lower:
            change_type = ChangeType.CONTRADICTION
            risk_score = 0.9
        elif "trivial" in text_lower or "geringfügig" in text_lower:
            change_type = ChangeType.TRIVIAL
            risk_score = 0.1
        elif (
            "paraphrase" in text_lower
            or "umformulierung" in text_lower
            or "semantisch" in text_lower
        ):
            change_type = ChangeType.PARAPHRASE
            risk_score = 0.3
        else:
            change_type = ChangeType.MODIFICATION
            risk_score = 0.6

        return {
            "change_type": change_type,
            "risk_score": risk_score,
            "explanation": text[:200].strip(),
        }

    def load_model(self) -> None:
        """
        Explicitly load the LLM model into VRAM.

        Sends a load request to the router. Useful for pre-loading
        before batch processing.
        """
        llm_config = self.settings.llm
        url = f"{llm_config.base_url}/models/load"
        payload = {"model": llm_config.model}

        try:
            response = self._http_client.post(url, json=payload)
            response.raise_for_status()
            logger.info("Loaded LLM model: %s", llm_config.model)
        except httpx.HTTPError as e:
            logger.warning("Failed to load LLM model: %s", e)

    def unload_model(self) -> None:
        """
        Unload the LLM model from VRAM.

        Sends an unload request to the router to free GPU memory
        for other models.
        """
        llm_config = self.settings.llm
        url = f"{llm_config.base_url}/models/unload"
        payload = {"model": llm_config.model}

        try:
            response = self._http_client.post(url, json=payload)
            response.raise_for_status()
            logger.info("Unloaded LLM model: %s", llm_config.model)
        except httpx.HTTPError as e:
            logger.warning("Failed to unload LLM model: %s", e)

    def close(self) -> None:
        """Close the HTTP client and unload model."""
        self.unload_model()
        self._http_client.close()

    def __enter__(self) -> LLMCritic:
        self.load_model()
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()
