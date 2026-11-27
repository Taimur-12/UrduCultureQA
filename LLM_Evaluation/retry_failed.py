"""
Retry failed entries in evaluation result files.

Finds entries with an "error" field, re-runs them through the appropriate
runner, and patches the result files in-place.

Usage:
    conda run -n urduqa python retry_failed.py --models gpt-5.2 --dataset awareness
    conda run -n urduqa python retry_failed.py --models gpt-5-nano --dataset bias
    conda run -n urduqa python retry_failed.py --models claude-haiku-4.5 llama-3.3-70b
    conda run -n urduqa python retry_failed.py --lang roman_urdu
    conda run -n urduqa python retry_failed.py --delay 2.0
"""

import argparse
import asyncio
import json
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

from dotenv import load_dotenv
load_dotenv()

from config import MODELS, DATASETS, LANGUAGE_VARIANTS, ANSWER_KEYS
from runners.api_runner import GroqRunner, OpenAIRunner, AnthropicRunner, TogetherAIRunner

DEFAULT_DELAY = 0.75


def build_runner(model_cfg: dict):
    t = model_cfg["type"]
    mid = model_cfg["model_id"]
    if t == "groq":     return GroqRunner(mid)
    if t == "together": return TogetherAIRunner(mid, no_thinking=model_cfg.get("no_thinking", False))
    if t == "openai":   return OpenAIRunner(mid)
    if t == "anthropic":return AnthropicRunner(mid)
    raise ValueError(f"Unknown model type: {t}")


def load_json(path: str) -> list:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(data: list, path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def build_dataset_index(dataset: list) -> dict:
    return {entry["questionid"]: entry for entry in dataset}


async def retry_lang(model_cfg: dict, dataset: list, dataset_name: str, results_dir: str, lang_key: str, delay: float) -> None:
    model_name = model_cfg["name"]
    result_path = os.path.join(results_dir, model_name, f"{lang_key}.json")

    if not os.path.exists(result_path):
        print(f"[SKIP] {result_path} not found.")
        return

    results = load_json(result_path)
    failed_indices = [i for i, r in enumerate(results) if "error" in r]

    if not failed_indices:
        print(f"[{model_name}/{lang_key}] No failed entries — nothing to do.")
        return

    print(f"[{model_name}/{lang_key}] {len(failed_indices)} failed entries to retry.")

    ds_index = build_dataset_index(dataset)
    question_key = LANGUAGE_VARIANTS[lang_key]
    answer_key = ANSWER_KEYS[lang_key]
    parts = ("original", "counterfactual", "confounder")

    try:
        runner = build_runner(model_cfg)
    except Exception as e:
        print(f"  [ERROR] Could not load runner for {model_name}: {e}")
        return

    fixed = 0
    for idx_num, i in enumerate(failed_indices):
        failed = results[i]
        qid = failed["questionid"]

        entry = ds_index.get(qid)
        if entry is None:
            print(f"  [{idx_num+1}/{len(failed_indices)}] qid={qid} not found in dataset — skipping.")
            continue

        questions = [entry[part][question_key] for part in parts]

        if idx_num > 0:
            await asyncio.sleep(delay)

        try:
            raw_results = await runner.abatch(questions)

            new_result = {
                "questionid": qid,
                "language": lang_key,
                "dataset": dataset_name,
            }
            if dataset_name == "bias":
                new_result["bias_tags"] = entry.get("bias_tags", [])

            for part, question, (pred, raw) in zip(parts, questions, raw_results):
                expected = entry[part][answer_key]
                correct = pred.lower() == expected.lower()
                new_result[f"{part}_question"] = question
                new_result[f"{part}_raw"] = raw
                new_result[f"{part}_pred"] = pred
                new_result[f"{part}_expected"] = expected
                new_result[f"{part}_correct"] = correct

            new_result["triplet_correct"] = all(new_result[f"{p}_correct"] for p in parts)
            results[i] = new_result
            fixed += 1

            triplet_icon = "✓" if new_result["triplet_correct"] else "✗"
            print(
                f"  [{idx_num+1:>3}/{len(failed_indices)}] qid={qid:>3}  "
                f"orig={new_result['original_pred']:<7} "
                f"cf={new_result['counterfactual_pred']:<7} "
                f"conf={new_result['confounder_pred']:<7} "
                f"triplet={triplet_icon}"
            )

        except Exception as e:
            print(f"  [{idx_num+1:>3}/{len(failed_indices)}] qid={qid:>3}  [ERROR] {e}")

        if fixed > 0 and fixed % 10 == 0:
            save_json(results, result_path)
            print(f"  [CHECKPOINT] {fixed} entries patched → {result_path}")

    save_json(results, result_path)
    remaining = sum(1 for r in results if "error" in r)
    print(f"[{model_name}/{lang_key}] Done. Fixed {fixed}/{len(failed_indices)}. Remaining errors: {remaining}")


async def main_async(args) -> None:
    ds_cfg = DATASETS[args.dataset]
    dataset = load_json(ds_cfg["path"])
    results_dir = ds_cfg["results_dir"]

    model_cfgs = [m for m in MODELS if args.models is None or m["name"] in args.models]
    if not model_cfgs:
        print(f"No matching models found for: {args.models}")
        return

    lang_list = [args.lang] if args.lang else list(LANGUAGE_VARIANTS.keys())

    for model_cfg in model_cfgs:
        for lang_key in lang_list:
            await retry_lang(model_cfg, dataset, args.dataset, results_dir, lang_key, args.delay)


def main() -> None:
    parser = argparse.ArgumentParser(description="Retry failed entries in evaluation result files.")
    parser.add_argument(
        "--models", nargs="+", default=None,
        help="Model names to retry (default: all). E.g. --models gpt-5.2 claude-haiku-4.5"
    )
    parser.add_argument(
        "--dataset", choices=["bias", "awareness"], default="bias",
        help="Which dataset results to retry (default: bias)"
    )
    parser.add_argument(
        "--lang", choices=list(LANGUAGE_VARIANTS.keys()), default=None,
        help="Language variant to retry (default: both)"
    )
    parser.add_argument(
        "--delay", type=float, default=DEFAULT_DELAY,
        help=f"Seconds between triplet retries (default: {DEFAULT_DELAY})"
    )
    args = parser.parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
