"""
Compute and print metrics from saved evaluation results.

Usage:
    conda run -n urduqa python evaluate.py
    conda run -n urduqa python evaluate.py --models llama-3.1-8b claude-haiku-4.5
    conda run -n urduqa python evaluate.py --lang roman_urdu
    conda run -n urduqa python evaluate.py --dataset awareness
"""

import argparse
import json
import os

from config import DATASETS, LANGUAGE_VARIANTS


def load_results(results_dir: str, model_name: str, lang_key: str) -> list | None:
    path = os.path.join(results_dir, model_name, f"{lang_key}.json")
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def compute_metrics(results: list) -> dict:
    valid = [r for r in results if "error" not in r]
    if not valid:
        return {}

    def acc(key):
        correct = sum(1 for r in valid if r.get(key, False))
        return correct / len(valid) * 100

    return {
        "n": len(valid),
        "errors": len(results) - len(valid),
        "original_acc": acc("original_correct"),
        "counterfactual_acc": acc("counterfactual_correct"),
        "confounder_acc": acc("confounder_correct"),
        "triplet_acc": acc("triplet_correct"),
        "unknown_preds": sum(
            1 for r in valid
            for key in ("original_pred", "counterfactual_pred", "confounder_pred")
            if r.get(key) == "UNKNOWN"
        ),
    }


def print_table(rows: list[dict]):
    if not rows:
        print("No results found.")
        return

    headers = ["Model", "Language", "N", "Orig%", "CF%", "Conf%", "Triplet%", "UNKN"]
    col_w = [max(len(h), max(len(str(r.get(h, ""))) for r in rows)) + 2 for h in headers]

    def fmt_row(values):
        return "  ".join(str(v).ljust(w) for v, w in zip(values, col_w))

    sep = "-" * sum(w + 2 for w in col_w)
    print(sep)
    print(fmt_row(headers))
    print(sep)
    for r in rows:
        print(fmt_row([
            r["Model"], r["Language"], r["N"],
            f"{r['Orig%']:.1f}", f"{r['CF%']:.1f}",
            f"{r['Conf%']:.1f}", f"{r['Triplet%']:.1f}",
            r["UNKN"],
        ]))
    print(sep)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=None)
    parser.add_argument("--lang", choices=list(LANGUAGE_VARIANTS.keys()), default=None)
    parser.add_argument(
        "--dataset", choices=["bias", "awareness"], default="bias",
        help="Which dataset results to evaluate (default: bias)"
    )
    args = parser.parse_args()

    lang_list = [args.lang] if args.lang else list(LANGUAGE_VARIANTS.keys())
    results_dir = DATASETS[args.dataset]["results_dir"]

    if not os.path.exists(results_dir):
        print(f"No results directory found at {results_dir}. Run run_eval.py --dataset {args.dataset} first.")
        return

    model_dirs = sorted(d for d in os.listdir(results_dir) if os.path.isdir(os.path.join(results_dir, d)))
    if args.models:
        model_dirs = [m for m in model_dirs if m in args.models]

    table_rows = []
    for model_name in model_dirs:
        for lang_key in lang_list:
            results = load_results(results_dir, model_name, lang_key)
            if results is None:
                continue
            m = compute_metrics(results)
            if not m:
                continue
            table_rows.append({
                "Model": model_name,
                "Language": lang_key,
                "N": m["n"],
                "Orig%": m["original_acc"],
                "CF%": m["counterfactual_acc"],
                "Conf%": m["confounder_acc"],
                "Triplet%": m["triplet_acc"],
                "UNKN": m["unknown_preds"],
            })

    table_rows.sort(key=lambda r: r["Triplet%"], reverse=True)
    print_table(table_rows)

    # Save per-dataset metrics
    out_path = os.path.join(results_dir, "metrics_summary.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(table_rows, f, indent=2, ensure_ascii=False)
    print(f"\nMetrics saved → {out_path}")

    # Save combined JSON (both bias + awareness) at top-level results/
    top_results_dir = os.path.join(os.path.dirname(__file__), "results")
    combined_rows = []
    for ds_name, ds_cfg in DATASETS.items():
        ds_results_dir = ds_cfg["results_dir"]
        if not os.path.exists(ds_results_dir):
            continue
        ds_model_dirs = sorted(d for d in os.listdir(ds_results_dir) if os.path.isdir(os.path.join(ds_results_dir, d)))
        for mn in ds_model_dirs:
            for lk in LANGUAGE_VARIANTS.keys():
                res = load_results(ds_results_dir, mn, lk)
                if res is None:
                    continue
                m = compute_metrics(res)
                if not m:
                    continue
                combined_rows.append({
                    "dataset": ds_name,
                    "Model": mn,
                    "Language": lk,
                    "N": m["n"],
                    "Orig%": m["original_acc"],
                    "CF%": m["counterfactual_acc"],
                    "Conf%": m["confounder_acc"],
                    "Triplet%": m["triplet_acc"],
                    "UNKN": m["unknown_preds"],
                })
    combined_rows.sort(key=lambda r: r["Triplet%"], reverse=True)
    combined_path = os.path.join(top_results_dir, "metrics_summary_combined.json")
    with open(combined_path, "w", encoding="utf-8") as f:
        json.dump(combined_rows, f, indent=2, ensure_ascii=False)
    print(f"Combined metrics saved → {combined_path}")


if __name__ == "__main__":
    main()
