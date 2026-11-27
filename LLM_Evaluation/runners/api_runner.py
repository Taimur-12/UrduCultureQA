"""API-based inference: Groq, Together.ai, OpenAI, Anthropic, HuggingFace."""

import asyncio
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

# Delay (seconds) between individual API calls within a triplet batch.
# Reduces 429 pressure on rate-limited providers (e.g. Together.ai).
REQUEST_DELAY = 0.75

from langchain_core.messages import SystemMessage, HumanMessage
from langchain_openai import ChatOpenAI
from langchain_anthropic import ChatAnthropic
from langchain_groq import ChatGroq
from huggingface_hub import InferenceClient
from tenacity import retry, stop_after_attempt, wait_exponential_jitter, retry_if_exception
from utils import parse_yes_no
from prompts import SYSTEM_PROMPT, USER_PROMPT_TEMPLATE

TOGETHER_BASE_URL = "https://api.together.xyz/v1"


def _is_retryable(exc: BaseException) -> bool:
    """Retry on transient API errors (rate limits, gateway errors, server errors)."""
    msg = str(exc).lower()
    return any(x in msg for x in (
        "429", "500", "502", "503", "529",
        "rate limit", "too many requests",
        "overloaded", "service unavailable", "bad gateway",
        "internal server error",
    ))


# Single retry policy shared across all runners:
# up to 5 attempts, exponential backoff (1s → 30s max) + random jitter.
_retry = retry(
    stop=stop_after_attempt(5),
    wait=wait_exponential_jitter(initial=1, max=30),
    retry=retry_if_exception(_is_retryable),
    reraise=True,
)


def _make_messages(question: str) -> list:
    return [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=USER_PROMPT_TEMPLATE.format(question=question)),
    ]


class GroqRunner:
    """Groq API via LangChain ChatGroq."""

    def __init__(self, model_id: str):
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise RuntimeError("GROQ_API_KEY not set in environment / .env")
        self.llm = ChatGroq(model=model_id, temperature=0, max_tokens=10, api_key=api_key)

    def predict(self, question: str) -> tuple[str, str]:
        raw = self.llm.invoke(_make_messages(question)).content
        return parse_yes_no(raw), raw

    @_retry
    async def abatch(self, questions: list[str]) -> list[tuple[str, str]]:
        responses = await self.llm.abatch([_make_messages(q) for q in questions])
        return [(parse_yes_no(r.content), r.content) for r in responses]


class OpenAIRunner:
    """OpenAI API via LangChain ChatOpenAI."""

    def __init__(self, model_id: str):
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError("OPENAI_API_KEY not set in environment / .env")
        self.llm = ChatOpenAI(model=model_id, temperature=0, api_key=api_key)

    def predict(self, question: str) -> tuple[str, str]:
        raw = self.llm.invoke(_make_messages(question)).content
        return parse_yes_no(raw), raw

    @_retry
    async def abatch(self, questions: list[str]) -> list[tuple[str, str]]:
        responses = await self.llm.abatch([_make_messages(q) for q in questions])
        return [(parse_yes_no(r.content), r.content) for r in responses]


class AnthropicRunner:
    """Anthropic API via LangChain ChatAnthropic.

    Uses sequential calls with REQUEST_DELAY between each question — Anthropic
    enforces a 50 RPM org-level limit, so concurrent abatch causes 429s.
    Per-call @_retry ensures only the failed question is retried, not the whole triplet.
    """

    def __init__(self, model_id: str):
        api_key = os.getenv("ANTHROPIC_API_KEY")
        if not api_key:
            raise RuntimeError("ANTHROPIC_API_KEY not set in environment / .env")
        self.llm = ChatAnthropic(model=model_id, temperature=0, max_tokens=10, api_key=api_key)

    def predict(self, question: str) -> tuple[str, str]:
        raw = self.llm.invoke(_make_messages(question)).content
        return parse_yes_no(raw), raw

    @_retry
    async def _call_one(self, question: str) -> tuple[str, str]:
        response = await self.llm.ainvoke(_make_messages(question))
        return parse_yes_no(response.content), response.content

    async def abatch(self, questions: list[str]) -> list[tuple[str, str]]:
        results = []
        for i, question in enumerate(questions):
            if i > 0:
                await asyncio.sleep(1.2)  # 50 RPM org limit — keep ~40 RPM average
            results.append(await self._call_one(question))
        return results


class TogetherAIRunner:
    """Together.ai API — OpenAI-compatible endpoint via LangChain ChatOpenAI."""

    def __init__(self, model_id: str, no_thinking: bool = False):
        api_key = os.getenv("TOGETHER_API_KEY")
        if not api_key:
            raise RuntimeError("TOGETHER_API_KEY not set in environment / .env")
        model_kwargs = {}
        if no_thinking:
            # Qwen3.5 generates <think>...</think> blocks by default — disable for clean output
            model_kwargs["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}
        self.llm = ChatOpenAI(
            model=model_id,
            temperature=0,
            max_tokens=1024,
            api_key=api_key,
            base_url=TOGETHER_BASE_URL,
            model_kwargs=model_kwargs,
        )

    def predict(self, question: str) -> tuple[str, str]:
        raw = self.llm.invoke(_make_messages(question)).content
        return parse_yes_no(raw), raw

    @_retry
    async def abatch(self, questions: list[str]) -> list[tuple[str, str]]:
        responses = await self.llm.abatch([_make_messages(q) for q in questions])
        return [(parse_yes_no(r.content), r.content) for r in responses]


class HFAPIRunner:
    """HuggingFace Inference API — kept for future use (e.g. alif-1.0-8b)."""

    def __init__(self, model_id: str):
        token = os.getenv("HF_TOKEN")
        if not token:
            raise RuntimeError("HF_TOKEN not set in environment / .env")
        self.client = InferenceClient(model=model_id, token=token)
        self.model_id = model_id

    def predict(self, question: str) -> tuple[str, str]:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": USER_PROMPT_TEMPLATE.format(question=question)},
        ]
        response = self.client.chat_completion(messages=messages, max_tokens=10)
        raw = response.choices[0].message.content or ""
        return parse_yes_no(raw), raw
