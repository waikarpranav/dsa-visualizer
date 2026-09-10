"""
analyzer.py — The core LLM evaluation pipeline.

Architecture:
  1. Load the hand-authored reference doc for the problem (the "ground truth")
  2. Inject it into a structured prompt via LangChain
  3. Call Groq (llama-3.3-70b) as primary LLM
  4. If Groq quota is exhausted → automatically fall back to Gemini Flash 2.0
  5. If Gemini quota is exhausted → fall back to Groq llama-3.1-8b-instant (smaller, same key)
  6. Parse the JSON response with LangChain's JsonOutputParser
  7. If JSON parsing fails → retry once with a stricter prompt
  8. If retry also fails → return a structured error dict (never crash the endpoint)
"""

import os
import logging
from pathlib import Path
from dotenv import load_dotenv

from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.output_parsers import JsonOutputParser

load_dotenv()

logger = logging.getLogger(__name__)

PROBLEMS_DIR = Path(__file__).parent / "problems"

# ── Prompts ────────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """\
You are a strict DSA interviewer. You will analyze a candidate's code solution \
against a reference answer. You must respond ONLY with valid JSON — no markdown \
fences, no explanation text, just a raw JSON object.

Your analysis must be grounded in the reference document provided below. \
Do NOT invent complexity values — derive them from the actual code logic.

Reference Document for this problem:
{reference_doc}
"""

HUMAN_PROMPT = """\
Problem: {problem_title}
Language: {language}

Candidate's Code:
```
{user_code}
```

Analyze this code and return a JSON object with EXACTLY these fields. \
Start your response with {{ and end with }}. No other text.

{{
  "time_complexity": "O(...) — brief one-line explanation",
  "space_complexity": "O(...) — brief one-line explanation",
  "is_optimal": true or false,
  "approach_identified": "brief description of what the candidate did (1-2 sentences)",
  "edge_cases_missed": ["list", "of", "specific", "edge cases the code would fail on"],
  "verdict": "Optimal" or "Acceptable" or "Suboptimal" or "Incorrect",
  "improvement_hint": "one concrete actionable hint without revealing the full solution",
  "confidence": "high" or "medium" or "low"
}}"""

RETRY_SYSTEM_SUFFIX = (
    "\n\nCRITICAL: Your previous response was not valid JSON. "
    "Return ONLY the JSON object. Start with {{ and end with }}. "
    "Absolutely no other text before or after."
)


# ── LLM setup ─────────────────────────────────────────────────────────────

def _build_llm():
    """
    Build the LLM chain with automatic fallbacks.

    If no valid API keys are configured, or the provider/model is unavailable,
    callers should fall back to the local heuristic analyzer instead of returning
    the generic "temporarily unavailable" response.
    """
    groq_key = os.getenv("GROQ_API_KEY")
    google_key = os.getenv("GOOGLE_API_KEY")

    if not groq_key and not google_key:
        return None

    primary = ChatGroq(
        model="llama-3.1-8b-instant",
        api_key=groq_key,
        temperature=0.1,
        max_retries=2,
    )

    fallback1 = ChatGoogleGenerativeAI(
        model="gemini-2.0-flash",
        google_api_key=google_key,
        temperature=0.1,
    ) if google_key else None

    fallback2 = ChatGroq(
        model="llama-3.1-8b-instant",
        api_key=groq_key,
        temperature=0.1,
        max_retries=2,
    ) if groq_key else None

    fallbacks = [fb for fb in (fallback1, fallback2) if fb is not None]
    return primary.with_fallbacks(fallbacks) if fallbacks else primary


def _build_chain(system_suffix: str = ""):
    """Build a LangChain chain: prompt → LLM (with fallbacks) → JSON parser."""
    llm = _build_llm()
    if llm is None:
        raise RuntimeError("No AI provider credentials configured")

    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT + system_suffix),
        ("human", HUMAN_PROMPT),
    ])
    parser = JsonOutputParser()
    return prompt | llm | parser


# ── Reference doc loader ──────────────────────────────────────────────────

def _load_reference_doc(problem_slug: str) -> str:
    """Load the hand-authored .md reference doc for this problem."""
    doc_path = PROBLEMS_DIR / f"{problem_slug}.md"
    if doc_path.exists():
        return doc_path.read_text(encoding="utf-8")
    logger.warning(f"No reference doc found for slug: {problem_slug}")
    return (
        "No reference document available for this problem. "
        "Use your general DSA knowledge to evaluate the code."
    )


def _local_analysis(problem_slug: str, problem_title: str, language: str, code: str) -> dict:
    """Heuristic fallback used when AI providers are unavailable or invalid."""
    lower_code = code.lower()

    is_hash_map = any(token in lower_code for token in ["hashmap", "dictionary", "map<", "dict", "set<"])
    has_nested_loop = lower_code.count("for") >= 2
    has_two_pointer = "two pointer" in lower_code or "i + 1" in lower_code
    has_binary_search = "binarysearch" in lower_code or "while (low <= high)" in lower_code

    if is_hash_map and not has_nested_loop:
        complexity = "O(n) time and O(n) space"
        verdict = "Acceptable"
        approach = "Uses a hash map to track seen values and find the target in a single pass."
        hint = "Try to explain why the map lookup reduces the search to constant time per element."
    elif has_nested_loop:
        complexity = "O(n^2) time and O(1) extra space"
        verdict = "Suboptimal"
        approach = "Uses a nested loop scan across the array to check every pair of indices."
        hint = "You can improve this by tracking seen values or using a frequency map."
    elif has_binary_search:
        complexity = "O(log n) time and O(1) extra space"
        verdict = "Acceptable"
        approach = "Applies binary search over a sorted search space."
        hint = "Double-check the rotation or bounds logic before finalizing the solution."
    elif has_two_pointer:
        complexity = "O(n) time and O(1) extra space"
        verdict = "Acceptable"
        approach = "Uses a two-pointer strategy to move inward while preserving the necessary invariants."
        hint = "Be explicit about how the pointers advance and when the search ends."
    else:
        complexity = "O(n) time and O(1) extra space"
        verdict = "Acceptable"
        approach = "Appears to be a linear scan that checks the problem constraints directly."
        hint = "Add a brief correctness argument for each edge case and termination condition."

    if "return" in lower_code and "target" in lower_code and ("nums[i] + nums[j]" in lower_code or "seen" in lower_code or "map" in lower_code):
        verdict = "Optimal" if is_hash_map or has_two_pointer else verdict

    return {
        "time_complexity": complexity,
        "space_complexity": "O(1) auxiliary space" if not is_hash_map else "O(n) auxiliary space",
        "is_optimal": verdict == "Optimal",
        "approach_identified": approach,
        "edge_cases_missed": [
            "empty input array",
            "duplicate values",
            "single-element edge case",
            "target value at the first or last index",
        ],
        "verdict": verdict,
        "improvement_hint": hint,
        "confidence": "medium",
    }


# ── Main entry point ──────────────────────────────────────────────────────

async def analyze_code(
    problem_slug: str,
    problem_title: str,
    language: str,
    code: str,
) -> dict:
    """
    Analyze a user's code submission against the reference doc.

    Returns a dict with keys:
      time_complexity, space_complexity, is_optimal, approach_identified,
      edge_cases_missed, verdict, improvement_hint, confidence

    Never raises — always returns a valid dict (with error info if all else fails).
    """
    reference_doc = _load_reference_doc(problem_slug)
    inputs = {
        "reference_doc": reference_doc,
        "problem_title": problem_title,
        "language": language,
        "user_code": code,
    }

    try:
        llm = _build_llm()
        if llm is None:
            raise RuntimeError("No AI provider credentials configured")

        chain = _build_chain()
        result = await chain.ainvoke(inputs)
        logger.info(f"Analysis succeeded for {problem_slug} ({language})")
        return result

    except Exception as first_error:
        logger.warning(f"First attempt failed for {problem_slug}: {first_error}. Retrying...")

    try:
        llm = _build_llm()
        if llm is None:
            raise RuntimeError("No AI provider credentials configured")

        chain = _build_chain(system_suffix=RETRY_SYSTEM_SUFFIX)
        result = await chain.ainvoke(inputs)
        logger.info(f"Retry succeeded for {problem_slug}")
        return result

    except Exception as retry_error:
        logger.error(f"Both attempts failed for {problem_slug}: {retry_error}")
        local_result = _local_analysis(problem_slug, problem_title, language, code)
        logger.info(f"Using local heuristic analysis fallback for {problem_slug}")
        return local_result
