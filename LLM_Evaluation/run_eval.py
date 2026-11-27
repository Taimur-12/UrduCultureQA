"""
Async evaluation entry point — cloud API inference only.

WARNING: gpt-5-nano and gpt-5.2 model IDs in config.py should be verified
against the OpenAI API before running. If they fail with "model not found",
update model_id in config.py.

Usage:
    # Evaluate all models, all language variants (bias dataset)
    conda run -n urduqa python run_eval.py

    # Evaluate specific models only
    conda run -n urduqa python run_eval.py --models llama-3.1-8b claude-haiku-4.5

    # Evaluate a single language variant
    conda run -n urduqa python run_eval.py --lang roman_urdu

    # Evaluate the awareness dataset
    conda run -n urduqa python run_eval.py --dataset awareness

    # Dry-run on first N entries (for testing)
    conda run -n urduqa python run_eval.py --dataset awareness --limit 5
"""

import argparse
import asyncio
import json
import os

from config import MODELS, DATASETS, LANGUAGE_VARIANTS, ANSWER_KEYS
from runners.api_runner import GroqRunner, OpenAIRunner, AnthropicRunner, TogetherAIRunner, HFAPIRunner

# Max triplets evaluated concurrently per model+language run.
# Each triplet fires 3 API calls, so CONCURRENCY=20 → up to 60 in-flight requests.
CONCURRENCY = 20

# Write a checkpoint to disk every N completed entries.
# Protects against data loss on crashes / network drops.
CHECKPOINT_EVERY = 25


def load_dataset(path: str) -> list:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def build_runner(model_cfg: dict):
    t = model_cfg["type"]
    mid = model_cfg["model_id"]
    if t == "groq":     return GroqRunner(mid)
    if t == "together": return TogetherAIRunner(mid, no_thinking=model_cfg.get("no_thinking", False))
    if t == "openai":   return OpenAIRunner(mid)
    if t == "anthropic":return AnthropicRunner(mid)
    if t == "hf_api":   return HFAPIRunner(mid)
    raise ValueError(f"Unknown model type: {t}")


def _save(results: list, path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)


async def evaluate_entry_async(
    runner,
    entry: dict,
    question_key: str,
    answer_key: str,
    lang_key: str,
    dataset_name: str,
    semaphore: asyncio.Semaphore,
    counter: list[int],
    total: int,
) -> dict:
    """Evaluate one triplet (3 questions). Always returns a dict — never raises."""
    parts = ("original", "counterfactual", "confounder")
    questions = [entry[part][question_key] for part in parts]

    base = {
        "questionid": entry["questionid"],
        "language": lang_key,
        "dataset": dataset_name,
    }
    if dataset_name == "bias":
        base["bias_tags"] = entry.get("bias_tags", [])

    try:
        async with semaphore:
            results_raw = await runner.abatch(questions)

        result = {**base}
        for part, question, (pred, raw) in zip(parts, questions, results_raw):
            expected = entry[part][answer_key]
            correct = pred.lower() == expected.lower()
            result[f"{part}_question"] = question
            result[f"{part}_raw"] = raw
            result[f"{part}_pred"] = pred
            result[f"{part}_expected"] = expected
            result[f"{part}_correct"] = correct

        result["triplet_correct"] = all(result[f"{p}_correct"] for p in parts)

        counter[0] += 1
        triplet_icon = "✓" if result["triplet_correct"] else "✗"
        print(
            f"  [{counter[0]:>3}/{total}] qid={entry['questionid']:>3}  "
            f"orig={result['original_pred']:<7} "
            f"cf={result['counterfactual_pred']:<7} "
            f"conf={result['confounder_pred']:<7} "
            f"triplet={triplet_icon}"
        )

    except Exception as e:
        counter[0] += 1
        print(f"  [{counter[0]:>3}/{total}] qid={entry['questionid']:>3}  [ERROR] {e}")
        result = {**base, "error": str(e)}

    return result


async def run_model_async(
    model_cfg: dict,
    dataset: list,
    lang_key: str,
    dataset_name: str,
    results_dir: str,
    limit: int | None,
    semaphore: asyncio.Semaphore,
) -> None:
    model_name = model_cfg["name"]
    question_key = LANGUAGE_VARIANTS[lang_key]
    answer_key = ANSWER_KEYS[lang_key]

    out_dir = os.path.join(results_dir, model_name)
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"{lang_key}.json")

    if os.path.exists(out_path):
        print(f"  [SKIP] {model_name}/{lang_key}.json already exists.")
        return

    entries = dataset[:limit] if limit else dataset

    # Anthropic: 50 RPM org limit — sequential calls keep ~40 RPM average
    active_semaphore = asyncio.Semaphore(1) if model_cfg["type"] == "anthropic" else semaphore

    print(f"\n{'='*60}")
    print(f"Model: {model_name}  |  Language: {lang_key}  |  Entries: {len(entries)}")
    print(f"{'='*60}")

    try:
        runner = build_runner(model_cfg)
    except Exception as e:
        print(f"  [ERROR] Could not load runner for {model_name}: {e}")
        return

    counter = [0]
    tasks = [
        asyncio.ensure_future(
            evaluate_entry_async(runner, entry, question_key, answer_key, lang_key, dataset_name, active_semaphore, counter, len(entries))
        )
        for entry in entries
    ]

    results = []
    for coro in asyncio.as_completed(tasks):
        result = await coro
        results.append(result)

        # Checkpoint every N completions — protects against data loss mid-run
        if len(results) % CHECKPOINT_EVERY == 0:
            _save(results, out_path)
            print(f"  [CHECKPOINT] {len(results)}/{len(entries)} saved → {out_path}")

    _save(results, out_path)
    print(f"  Saved → {out_path}  ({len(results)} entries)")


async def main_async(args) -> None:
    ds_cfg = DATASETS[args.dataset]
    dataset = load_dataset(ds_cfg["path"])
    print(f"Loaded {len(dataset)} entries from {args.dataset} dataset.")

    model_list = [m for m in MODELS if args.models is None or m["name"] in args.models]
    lang_list = [args.lang] if args.lang else list(LANGUAGE_VARIANTS.keys())

    semaphore = asyncio.Semaphore(CONCURRENCY)

    for model_cfg in model_list:
        for lang_key in lang_list:
            await run_model_async(model_cfg, dataset, lang_key, args.dataset, ds_cfg["results_dir"], args.limit, semaphore)

    print("\nAll done.")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--models", nargs="+", default=None,
        help="Model names to evaluate (default: all). E.g. --models llama-3.2-3b claude-haiku-4.5"
    )
    parser.add_argument(
        "--lang", choices=list(LANGUAGE_VARIANTS.keys()), default=None,
        help="Language variant to evaluate (default: both)"
    )
    parser.add_argument(
        "--limit", type=int, default=None,
        help="Only process first N dataset entries (useful for testing)"
    )
    parser.add_argument(
        "--dataset", choices=["bias", "awareness"], default="bias",
        help="Which dataset to evaluate (default: bias)"
    )
    args = parser.parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
