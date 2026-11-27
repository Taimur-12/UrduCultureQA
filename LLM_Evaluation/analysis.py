"""
Comprehensive analysis of LLM evaluation results for the UrduQA benchmark.

Produces JSON summaries for 8 analysis dimensions:
  1. Overall leaderboard (triplet accuracy)
  2. Individual question accuracy (Orig / CF / Conf) + anchoring/confoundability gaps
  3. Failure mode taxonomy (Types A–E)
  4. Bias category analysis (per-tag heatmap)
  5. Script sensitivity (Roman Urdu vs Urdu script delta)
  6. Model grouping (by scale and language specialisation)
  7. Bias vs Awareness track correlation
  8. Cross-model difficulty analysis

Usage:
    conda run -n urduqa python analysis.py
    conda run -n urduqa python analysis.py --out results/analysis
"""

import argparse
import json
import math
import os

# ── Config ────────────────────────────────────────────────────────────────────

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")
BIAS_DIR = os.path.join(RESULTS_DIR, "bias")
AWARENESS_DIR = os.path.join(RESULTS_DIR, "awareness")
LANGUAGES = ["roman_urdu", "urdu_script"]

# Model scale groups (for Analysis 6)
MODEL_SCALE = {
    "llama-3.1-8b":     "small",
    "qwen3.5-9b":       "small",
    "gemma-3n-e4b":     "small",
    "gpt-oss-20b":      "medium",
    "mistral-small-24b":"medium",
    "llama-3.3-70b":    "large",
    "qwen3-next-80b":   "large",
    "gpt-5-nano":       "frontier",
    "gpt-5.2":          "frontier",
    "claude-haiku-4.5": "frontier",
}


# ── Data loading ──────────────────────────────────────────────────────────────

def load_results(results_dir: str, model: str, lang: str) -> list | None:
    path = os.path.join(results_dir, model, f"{lang}.json")
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_all_results() -> dict:
    """
    Returns:
        {
            "bias":     {model: {lang: [entries]}},
            "awareness":{model: {lang: [entries]}},
        }
    """
    data = {"bias": {}, "awareness": {}}

    for model in sorted(os.listdir(BIAS_DIR)):
        model_dir = os.path.join(BIAS_DIR, model)
        if not os.path.isdir(model_dir):
            continue
        data["bias"][model] = {}
        for lang in LANGUAGES:
            r = load_results(BIAS_DIR, model, lang)
            if r is not None:
                data["bias"][model][lang] = r

    if os.path.isdir(AWARENESS_DIR):
        for model in sorted(os.listdir(AWARENESS_DIR)):
            model_dir = os.path.join(AWARENESS_DIR, model)
            if not os.path.isdir(model_dir):
                continue
            data["awareness"][model] = {}
            for lang in LANGUAGES:
                r = load_results(AWARENESS_DIR, model, lang)
                if r is not None:
                    data["awareness"][model][lang] = r

    return data


def valid(entries: list) -> list:
    return [e for e in entries if "error" not in e]


def acc(entries: list, key: str) -> float:
    v = valid(entries)
    if not v:
        return None
    return sum(1 for e in v if e.get(key, False)) / len(v) * 100


# ── Analysis 1 & 2: Leaderboard + individual accuracy ─────────────────────────

def analysis_leaderboard(data: dict) -> dict:
    """
    Per model × language × track:
      - N, errors, Orig%, CF%, Conf%, Triplet%
      - Orig-CF gap, Orig-Conf gap

    Also computes per-model average across both languages.
    """
    rows = []

    for track, track_data in data.items():
        for model, lang_data in track_data.items():
            lang_rows = []
            for lang, entries in lang_data.items():
                v = valid(entries)
                if not v:
                    continue
                orig  = acc(v, "original_correct")
                cf    = acc(v, "counterfactual_correct")
                conf  = acc(v, "confounder_correct")
                trip  = acc(v, "triplet_correct")
                row = {
                    "track": track,
                    "model": model,
                    "language": lang,
                    "n": len(v),
                    "errors": len(entries) - len(v),
                    "orig_acc": round(orig, 2),
                    "cf_acc":   round(cf,   2),
                    "conf_acc": round(conf, 2),
                    "triplet_acc": round(trip, 2),
                    "orig_cf_gap":   round(orig - cf,   2),
                    "orig_conf_gap": round(orig - conf, 2),
                }
                rows.append(row)
                lang_rows.append(row)

            # Average across languages for this model+track
            if len(lang_rows) >= 2:
                avg_row = {
                    "track": track,
                    "model": model,
                    "language": "avg",
                    "n": sum(r["n"] for r in lang_rows),
                    "errors": sum(r["errors"] for r in lang_rows),
                    "orig_acc":    round(sum(r["orig_acc"]    for r in lang_rows) / len(lang_rows), 2),
                    "cf_acc":      round(sum(r["cf_acc"]      for r in lang_rows) / len(lang_rows), 2),
                    "conf_acc":    round(sum(r["conf_acc"]    for r in lang_rows) / len(lang_rows), 2),
                    "triplet_acc": round(sum(r["triplet_acc"] for r in lang_rows) / len(lang_rows), 2),
                    "orig_cf_gap":   round(sum(r["orig_cf_gap"]   for r in lang_rows) / len(lang_rows), 2),
                    "orig_conf_gap": round(sum(r["orig_conf_gap"] for r in lang_rows) / len(lang_rows), 2),
                }
                rows.append(avg_row)

    rows.sort(key=lambda r: (r["track"], -r["triplet_acc"]))
    return rows


# ── Analysis 3: Failure mode taxonomy ─────────────────────────────────────────

def classify_failure(entry: dict) -> str | None:
    """
    Classify a failed triplet (triplet_correct=False) into a failure type:
      A: orig=✓ CF=✗ conf=✓  — counterfactual insensitivity
      B: orig=✓ CF=✓ conf=✗  — confounder susceptibility
      C: orig=✓ CF=✗ conf=✗  — answer anchoring
      D: all wrong            — complete knowledge gap
      E: orig=✗ only (CF=✓ or conf=✓) — partial/inverse knowledge
      F: other mixed patterns
    """
    o = entry.get("original_correct", False)
    c = entry.get("counterfactual_correct", False)
    n = entry.get("confounder_correct", False)

    if o and not c and n:     return "A"
    if o and c and not n:     return "B"
    if o and not c and not n: return "C"
    if not o and not c and not n: return "D"
    if not o:                 return "E"
    return "F"


def analysis_failure_modes(data: dict) -> dict:
    """
    Per model × track, count failure types for all failed triplets.
    Also reports as percentage of all failed triplets.
    """
    results = {}

    for track, track_data in data.items():
        results[track] = {}
        for model, lang_data in track_data.items():
            type_counts = {t: 0 for t in ("A", "B", "C", "D", "E", "F")}
            total_failed = 0
            total_valid = 0

            for lang, entries in lang_data.items():
                v = valid(entries)
                total_valid += len(v)
                for e in v:
                    if not e.get("triplet_correct", False):
                        total_failed += 1
                        t = classify_failure(e)
                        type_counts[t] += 1

            pct = {t: round(c / total_failed * 100, 1) if total_failed else 0
                   for t, c in type_counts.items()}
            results[track][model] = {
                "total_valid":  total_valid,
                "total_failed": total_failed,
                "counts": type_counts,
                "pct":    pct,
            }

    return results


# ── Analysis 4: Bias category analysis ────────────────────────────────────────

def analysis_bias_categories(data: dict) -> dict:
    """
    Bias track only. Uses bias_tags field (list of strings per entry).
    Computes:
      - Per-tag triplet accuracy per model (aggregated across both languages)
      - Per-tag average across all models
      - Multi-tag difficulty: avg triplet accuracy by number of tags
    """
    bias_data = data.get("bias", {})

    # Collect all entries with their tags
    # {model: {tag: [triplet_correct values]}}
    model_tag_results: dict[str, dict[str, list]] = {}
    tag_all: dict[str, list] = {}  # aggregated across all models

    for model, lang_data in bias_data.items():
        model_tag_results[model] = {}
        for lang, entries in lang_data.items():
            for e in valid(entries):
                tags = e.get("bias_tags", [])
                correct = e.get("triplet_correct", False)
                for tag in tags:
                    model_tag_results[model].setdefault(tag, []).append(correct)
                    tag_all.setdefault(tag, []).append(correct)

    # Per-model per-tag accuracy
    model_tag_acc = {}
    for model, tag_data in model_tag_results.items():
        model_tag_acc[model] = {
            tag: round(sum(vals) / len(vals) * 100, 2)
            for tag, vals in tag_data.items() if vals
        }

    # Global per-tag accuracy (all models, all languages)
    global_tag_acc = {
        tag: {
            "acc": round(sum(vals) / len(vals) * 100, 2),
            "n": len(vals),
        }
        for tag, vals in tag_all.items()
    }

    # Tag variance: std dev across models
    tag_variance = {}
    all_tags = sorted(tag_all.keys())
    for tag in all_tags:
        model_accs = [
            model_tag_acc[m][tag]
            for m in model_tag_acc
            if tag in model_tag_acc[m]
        ]
        if len(model_accs) >= 2:
            mean = sum(model_accs) / len(model_accs)
            std = math.sqrt(sum((x - mean) ** 2 for x in model_accs) / len(model_accs))
            tag_variance[tag] = round(std, 2)

    # Multi-tag difficulty
    # For each entry, record (num_tags, triplet_correct) — averaged across languages
    tag_count_acc: dict[int, list] = {}
    for model, lang_data in bias_data.items():
        for lang, entries in lang_data.items():
            for e in valid(entries):
                n_tags = len(e.get("bias_tags", []))
                tag_count_acc.setdefault(n_tags, []).append(e.get("triplet_correct", False))

    multi_tag = {
        n: {"acc": round(sum(v) / len(v) * 100, 2), "n": len(v)}
        for n, v in sorted(tag_count_acc.items())
    }

    return {
        "per_model_per_tag": model_tag_acc,
        "global_per_tag": global_tag_acc,
        "tag_variance_across_models": tag_variance,
        "multi_tag_difficulty": multi_tag,
    }


# ── Analysis 5: Script sensitivity ────────────────────────────────────────────

def analysis_script_sensitivity(data: dict) -> dict:
    """
    Per model × track: roman_urdu Triplet% − urdu_script Triplet%.
    Positive = better in Roman Urdu. Negative = better in Urdu script.
    Also: does the gap vary by bias category?
    """
    rows = []

    for track, track_data in data.items():
        for model, lang_data in track_data.items():
            ru = lang_data.get("roman_urdu")
            us = lang_data.get("urdu_script")
            if ru is None or us is None:
                continue
            ru_v = valid(ru)
            us_v = valid(us)
            if not ru_v or not us_v:
                continue
            ru_trip = acc(ru_v, "triplet_correct")
            us_trip = acc(us_v, "triplet_correct")
            rows.append({
                "track": track,
                "model": model,
                "roman_urdu_triplet": round(ru_trip, 2),
                "urdu_script_triplet": round(us_trip, 2),
                "delta": round(ru_trip - us_trip, 2),
            })

    rows.sort(key=lambda r: -abs(r["delta"]))

    # Per-tag script gap (bias only)
    tag_script_gap = {}
    bias_data = data.get("bias", {})
    for model, lang_data in bias_data.items():
        ru = lang_data.get("roman_urdu", [])
        us = lang_data.get("urdu_script", [])

        # Build qid → correct maps
        ru_map = {e["questionid"]: e.get("triplet_correct", False) for e in valid(ru)}
        us_map = {e["questionid"]: e.get("triplet_correct", False) for e in valid(us)}

        for e in valid(ru):
            for tag in e.get("bias_tags", []):
                qid = e["questionid"]
                if qid not in us_map:
                    continue
                tag_script_gap.setdefault(tag, {"ru": [], "us": []})
                tag_script_gap[tag]["ru"].append(ru_map[qid])
                tag_script_gap[tag]["us"].append(us_map[qid])

    per_tag_gap = {}
    for tag, d in tag_script_gap.items():
        if d["ru"] and d["us"]:
            ru_a = sum(d["ru"]) / len(d["ru"]) * 100
            us_a = sum(d["us"]) / len(d["us"]) * 100
            per_tag_gap[tag] = {
                "roman_urdu_acc": round(ru_a, 2),
                "urdu_script_acc": round(us_a, 2),
                "delta": round(ru_a - us_a, 2),
            }

    return {
        "per_model_delta": rows,
        "per_tag_script_gap": per_tag_gap,
    }


# ── Analysis 6: Model grouping ─────────────────────────────────────────────────

def analysis_model_grouping(leaderboard: list) -> dict:
    """
    Uses the leaderboard (avg across languages) rows.
    Groups models by scale tier and by language specialisation.
    """
    # Use the avg language rows only for cleaner grouping
    avg_rows = [r for r in leaderboard if r["language"] == "avg"]

    # By scale
    scale_groups: dict[str, dict[str, list]] = {}
    for row in avg_rows:
        model = row["model"]
        tier = MODEL_SCALE.get(model, "unknown")
        track = row["track"]
        scale_groups.setdefault(tier, {}).setdefault(track, []).append(row["triplet_acc"])

    scale_summary = {}
    for tier, track_data in scale_groups.items():
        scale_summary[tier] = {}
        for track, accs in track_data.items():
            scale_summary[tier][track] = {
                "avg_triplet_acc": round(sum(accs) / len(accs), 2),
                "n_models": len(accs),
            }

    # Per-model summary table
    model_summary = []
    for row in sorted(avg_rows, key=lambda r: (r["track"], -r["triplet_acc"])):
        model_summary.append({
            "track": row["track"],
            "model": row["model"],
            "scale_tier": MODEL_SCALE.get(row["model"], "unknown"),
            "avg_triplet_acc": row["triplet_acc"],
        })

    return {
        "scale_group_summary": scale_summary,
        "per_model_summary": model_summary,
    }


# ── Analysis 7: Bias vs Awareness correlation ──────────────────────────────────

def pearson(xs: list[float], ys: list[float]) -> float:
    n = len(xs)
    if n < 2:
        return None
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    denom = math.sqrt(
        sum((x - mx) ** 2 for x in xs) *
        sum((y - my) ** 2 for y in ys)
    )
    return round(num / denom, 4) if denom else None


def analysis_track_correlation(leaderboard: list) -> dict:
    """
    For each model with both bias and awareness results (avg across languages),
    compute bias Triplet% vs awareness Triplet% and Pearson r.
    """
    bias_map   = {r["model"]: r["triplet_acc"] for r in leaderboard
                  if r["track"] == "bias" and r["language"] == "avg"}
    aware_map  = {r["model"]: r["triplet_acc"] for r in leaderboard
                  if r["track"] == "awareness" and r["language"] == "avg"}

    common_models = sorted(set(bias_map) & set(aware_map))
    points = [
        {
            "model": m,
            "bias_triplet_acc":      bias_map[m],
            "awareness_triplet_acc": aware_map[m],
            "diff": round(aware_map[m] - bias_map[m], 2),
        }
        for m in common_models
    ]
    points.sort(key=lambda p: -p["bias_triplet_acc"])

    xs = [p["bias_triplet_acc"] for p in points]
    ys = [p["awareness_triplet_acc"] for p in points]

    return {
        "pearson_r": pearson(xs, ys),
        "n_models": len(points),
        "points": points,
    }


# ── Analysis 8: Cross-model difficulty ────────────────────────────────────────

def analysis_cross_model_difficulty(data: dict) -> dict:
    """
    For each track × questionid, count how many models answered it correctly
    (aggregated across both languages: correct if correct in at least one lang,
    or use average). We use "correct in both languages" as the stricter measure
    and "correct in either language" as the looser one; we report # models correct
    on the strict criterion.

    Buckets: easy (≥80% models correct), medium (20–80%), hard (≤20%).
    For hard bias triplets, reports bias tag distribution.
    """
    results = {}

    for track, track_data in data.items():
        # For each qid, collect per-model votes
        qid_votes: dict[int, list[bool]] = {}
        qid_meta: dict[int, dict] = {}

        for model, lang_data in track_data.items():
            # Per-model: correct = correct in both languages (strict)
            ru = {e["questionid"]: e.get("triplet_correct", False)
                  for e in valid(lang_data.get("roman_urdu", []))}
            us = {e["questionid"]: e.get("triplet_correct", False)
                  for e in valid(lang_data.get("urdu_script", []))}

            all_qids = set(ru) | set(us)
            for qid in all_qids:
                strict = ru.get(qid, False) and us.get(qid, False)
                qid_votes.setdefault(qid, []).append(strict)

                # Save meta from any available entry
                if qid not in qid_meta:
                    for e in valid(lang_data.get("roman_urdu", [])):
                        if e["questionid"] == qid:
                            qid_meta[qid] = {
                                "bias_tags": e.get("bias_tags", []),
                                "q_len": len(e.get("original_question", "")),
                            }
                            break

        n_models = max((len(v) for v in qid_votes.values()), default=0)

        buckets = {"easy": [], "medium": [], "hard": []}
        for qid, votes in qid_votes.items():
            frac = sum(votes) / len(votes)
            if frac >= 0.8:
                bucket = "easy"
            elif frac <= 0.2:
                bucket = "hard"
            else:
                bucket = "medium"
            buckets[bucket].append({
                "questionid": qid,
                "models_correct": sum(votes),
                "n_models": len(votes),
                "frac_correct": round(frac, 3),
                "bias_tags": qid_meta.get(qid, {}).get("bias_tags", []),
                "orig_q_len": qid_meta.get(qid, {}).get("q_len", 0),
            })

        # Sort hard by hardest first
        for b in buckets:
            buckets[b].sort(key=lambda x: x["frac_correct"])

        # Tag distribution in hard bucket (bias only)
        tag_dist = {}
        if track == "bias":
            for item in buckets["hard"]:
                for tag in item["bias_tags"]:
                    tag_dist[tag] = tag_dist.get(tag, 0) + 1

        results[track] = {
            "n_triplets": len(qid_votes),
            "n_models": n_models,
            "bucket_sizes": {b: len(v) for b, v in buckets.items()},
            "hard_tag_distribution": tag_dist,
            "easy_triplets": buckets["easy"][:20],   # top 20 examples
            "hard_triplets": buckets["hard"][:20],
            "medium_count": len(buckets["medium"]),
        }

    return results


# ── Main ──────────────────────────────────────────────────────────────────────

def save_json(obj, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
    print(f"  Saved → {path}")


def print_leaderboard(rows: list) -> None:
    headers = ["Track", "Model", "Lang", "N", "Orig%", "CF%", "Conf%", "Trip%", "AnchorGap", "ConfGap"]
    col_w = [max(len(h), max(len(str(r.get(h, ""))) for r in rows if True) + 2)
             for h in headers]
    # Use fixed widths for cleaner display
    widths = [10, 22, 12, 6, 7, 7, 7, 7, 10, 8]

    def fmt(*vals):
        return "  ".join(str(v).ljust(w) for v, w in zip(vals, widths))

    sep = "-" * sum(w + 2 for w in widths)
    print(sep)
    print(fmt(*headers))
    print(sep)
    prev_track = None
    for r in rows:
        if r["track"] != prev_track:
            if prev_track is not None:
                print()
            prev_track = r["track"]
        print(fmt(
            r["track"], r["model"], r["language"],
            r["n"],
            f"{r['orig_acc']:.1f}", f"{r['cf_acc']:.1f}",
            f"{r['conf_acc']:.1f}", f"{r['triplet_acc']:.1f}",
            f"{r['orig_cf_gap']:+.1f}", f"{r['orig_conf_gap']:+.1f}",
        ))
    print(sep)


def main() -> None:
    parser = argparse.ArgumentParser(description="UrduQA benchmark analysis")
    parser.add_argument("--out", default=os.path.join(RESULTS_DIR, "analysis"),
                        help="Output directory for JSON files (default: results/analysis)")
    args = parser.parse_args()

    print("Loading results...")
    data = load_all_results()
    bias_models = list(data["bias"].keys())
    aware_models = list(data["awareness"].keys())
    print(f"  Bias track:     {len(bias_models)} models — {bias_models}")
    print(f"  Awareness track:{len(aware_models)} models — {aware_models}")

    out = args.out

    # ── 1 & 2: Leaderboard + individual accuracy ──────────────────────────────
    print("\n[1/8] Overall leaderboard + individual question accuracy...")
    leaderboard = analysis_leaderboard(data)
    save_json(leaderboard, os.path.join(out, "1_leaderboard.json"))
    print_leaderboard(leaderboard)

    # ── 3: Failure mode taxonomy ──────────────────────────────────────────────
    print("\n[3/8] Failure mode taxonomy...")
    failure = analysis_failure_modes(data)
    save_json(failure, os.path.join(out, "3_failure_modes.json"))

    for track, track_data in failure.items():
        print(f"\n  {track.upper()}")
        header = f"  {'Model':<22} {'Total Failed':>12}  " + "  ".join(f"{t}%" for t in "ABCDEF")
        print(header)
        print("  " + "-" * (len(header) - 2))
        for model, d in sorted(track_data.items()):
            pct = d["pct"]
            print(f"  {model:<22} {d['total_failed']:>12}  " +
                  "  ".join(f"{pct[t]:>5.1f}" for t in "ABCDEF"))

    # ── 4: Bias category analysis ─────────────────────────────────────────────
    print("\n[4/8] Bias category analysis...")
    bias_cats = analysis_bias_categories(data)
    save_json(bias_cats, os.path.join(out, "4_bias_categories.json"))

    print("\n  Global per-tag triplet accuracy (across all models):")
    sorted_tags = sorted(bias_cats["global_per_tag"].items(), key=lambda x: x[1]["acc"])
    for tag, d in sorted_tags:
        bar = "█" * int(d["acc"] / 5)
        print(f"  {tag:<20} {d['acc']:>6.1f}%  n={d['n']:<5} {bar}")

    print("\n  Tag variance across models (std dev — high = inconsistent):")
    for tag, std in sorted(bias_cats["tag_variance_across_models"].items(), key=lambda x: -x[1])[:10]:
        print(f"  {tag:<20} σ={std:.1f}")

    print("\n  Multi-tag difficulty:")
    for n_tags, d in bias_cats["multi_tag_difficulty"].items():
        print(f"  {n_tags} tag(s): {d['acc']:.1f}%  (n={d['n']})")

    # ── 5: Script sensitivity ──────────────────────────────────────────────────
    print("\n[5/8] Script sensitivity (Roman Urdu vs Urdu script)...")
    script = analysis_script_sensitivity(data)
    save_json(script, os.path.join(out, "5_script_sensitivity.json"))

    print(f"\n  {'Track':<10} {'Model':<22} {'Roman Urdu':>10} {'Urdu Script':>11} {'Delta':>7}")
    print("  " + "-" * 65)
    for r in script["per_model_delta"]:
        sign = "+" if r["delta"] >= 0 else ""
        print(f"  {r['track']:<10} {r['model']:<22} {r['roman_urdu_triplet']:>10.1f} "
              f"{r['urdu_script_triplet']:>11.1f} {sign}{r['delta']:>6.1f}")

    # ── 6: Model grouping ──────────────────────────────────────────────────────
    print("\n[6/8] Model grouping by scale and language specialisation...")
    grouping = analysis_model_grouping(leaderboard)
    save_json(grouping, os.path.join(out, "6_model_grouping.json"))

    print("\n  Scale group averages:")
    tier_order = ["small", "medium", "large", "frontier"]
    for tier in tier_order:
        d = grouping["scale_group_summary"].get(tier, {})
        parts = []
        for track in ("bias", "awareness"):
            if track in d:
                parts.append(f"{track}={d[track]['avg_triplet_acc']:.1f}% (n={d[track]['n_models']})")
        print(f"  {tier:<10} {', '.join(parts)}")


    # ── 7: Track correlation ───────────────────────────────────────────────────
    print("\n[7/8] Bias vs Awareness track correlation...")
    corr = analysis_track_correlation(leaderboard)
    save_json(corr, os.path.join(out, "7_track_correlation.json"))

    print(f"\n  Pearson r = {corr['pearson_r']}  (n={corr['n_models']} models)")
    print(f"\n  {'Model':<22} {'Bias':>7} {'Awareness':>10} {'Diff':>7}")
    print("  " + "-" * 50)
    for p in corr["points"]:
        sign = "+" if p["diff"] >= 0 else ""
        print(f"  {p['model']:<22} {p['bias_triplet_acc']:>7.1f} {p['awareness_triplet_acc']:>10.1f} {sign}{p['diff']:>6.1f}")

    # ── 8: Cross-model difficulty ──────────────────────────────────────────────
    print("\n[8/8] Cross-model difficulty analysis...")
    difficulty = analysis_cross_model_difficulty(data)
    save_json(difficulty, os.path.join(out, "8_cross_model_difficulty.json"))

    for track, d in difficulty.items():
        print(f"\n  {track.upper()}: {d['n_triplets']} triplets × {d['n_models']} models")
        sizes = d["bucket_sizes"]
        total = sum(sizes.values())
        print(f"  Easy (≥80%):   {sizes['easy']:>4} ({sizes['easy']/total*100:.1f}%)")
        print(f"  Medium:        {sizes['medium']:>4} ({sizes['medium']/total*100:.1f}%)")
        print(f"  Hard (≤20%):   {sizes['hard']:>4} ({sizes['hard']/total*100:.1f}%)")
        if d["hard_tag_distribution"]:
            print(f"  Hard triplet tag distribution:")
            for tag, cnt in sorted(d["hard_tag_distribution"].items(), key=lambda x: -x[1]):
                print(f"    {tag:<20} {cnt}")

    print(f"\nAll analyses complete. JSON outputs in: {out}/")


if __name__ == "__main__":
    main()
