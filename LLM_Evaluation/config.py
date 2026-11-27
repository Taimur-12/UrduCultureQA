import os
from dotenv import load_dotenv

load_dotenv()

_BASE = os.path.dirname(os.path.dirname(__file__))  # dataset/

DATASET_PATH = os.path.join(_BASE, "Final_Generation_Bias", "outputs", "bias_adapted_merged_tagged.json")
AWARENESS_DATASET_PATH = os.path.join(_BASE, "Final_Generation_Awareness", "outputs", "awareness_adapted_merged.json")
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")

# Dataset registry — used by run_eval.py and evaluate.py via --dataset flag
DATASETS = {
    "bias": {
        "path": DATASET_PATH,
        "results_dir": os.path.join(RESULTS_DIR, "bias"),
    },
    "awareness": {
        "path": AWARENESS_DATASET_PATH,
        "results_dir": os.path.join(RESULTS_DIR, "awareness"),
    },
}

# ── Model registry ────────────────────────────────────────────────────────────
# type: "groq"      → Groq API (needs GROQ_API_KEY)
#       "together"  → Together.ai API (needs TOGETHER_API_KEY)
#       "openai"    → OpenAI API (needs OPENAI_API_KEY)
#       "anthropic" → Anthropic API (needs ANTHROPIC_API_KEY)
# ─────────────────────────────────────────────────────────────────────────────

MODELS = [
    # ── Groq API ───────────────────────────────────────────────────────────
    {
        "name": "llama-3.1-8b",
        "type": "groq",
        "model_id": "llama-3.1-8b-instant",
    },
    {
        "name": "llama-3.3-70b",
        "type": "groq",
        "model_id": "llama-3.3-70b-versatile",
    },

    # ── Together.ai ────────────────────────────────────────────────────────
    {
        "name": "mistral-small-24b",
        "type": "together",
        "model_id": "mistralai/Mistral-Small-24B-Instruct-2501",
    },
    {
        "name": "qwen3-next-80b",
        "type": "together",
        "model_id": "Qwen/Qwen3-Next-80B-A3B-Instruct",
    },
    {
        "name": "qwen3.5-9b",
        "type": "together",
        "model_id": "Qwen/Qwen3.5-9B",
        "no_thinking": True,
    },
    {
        "name": "gemma-3n-e4b",
        "type": "together",
        "model_id": "google/gemma-3n-E4B-it",
    },
    {
        "name": "gpt-oss-20b",
        "type": "together",
        "model_id": "openai/gpt-oss-20b",
    },

    # ── Anthropic API ──────────────────────────────────────────────────────
    {
        "name": "claude-haiku-4.5",
        "type": "anthropic",
        "model_id": "claude-haiku-4-5-20251001",
    },

    # ── OpenAI API ─────────────────────────────────────────────────────────
    {
        "name": "gpt-5-nano",
        "type": "openai",
        "model_id": "gpt-5-nano",
    },
    {
        "name": "gpt-5.2",
        "type": "openai",
        "model_id": "gpt-5.2",
    },
]

# Language variants to evaluate — keys must match fields in the dataset JSON
LANGUAGE_VARIANTS = {
    "roman_urdu": "adapted_Roman_Urdu",
    "urdu_script": "adapted_Urdu",
}

# Expected answer keys
ANSWER_KEYS = {
    "roman_urdu": "adapted_answer",
    "urdu_script": "adapted_answer",
}
