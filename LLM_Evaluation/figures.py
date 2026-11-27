"""
Generate paper-ready figures and LaTeX tables from analysis JSON outputs.

Reads from:   results/analysis/*.json  (produced by analysis.py)
Writes to:    results/figures/         (PDF figures + .tex table files)

Usage:
    conda run -n urduqa python figures.py
    conda run -n urduqa python figures.py --out results/figures
"""

import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import seaborn as sns

# ── Global style ──────────────────────────────────────────────────────────────

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.05,
})

# Consistent model display names (shorter for figures)
MODEL_LABELS = {
    "llama-3.1-8b":     "LLaMA-3.1-8B",
    "qwen3.5-9b":       "Qwen3.5-9B",
    "gemma-3n-e4b":     "Gemma-3n-E4B",
    "gpt-oss-20b":      "GPT-OSS-20B",
    "mistral-small-24b":"Mistral-Small-24B",
    "llama-3.3-70b":    "LLaMA-3.3-70B",
    "qwen3-next-80b":   "Qwen3-Next-80B",
    "gpt-5-nano":       "GPT-5-Nano",
    "gpt-5.2":          "GPT-5.2",
    "claude-haiku-4.5": "Claude-Haiku-4.5",
}

SCALE_ORDER = ["small", "medium", "large", "frontier"]
SCALE_LABELS = {"small": "Small (≤9B)", "medium": "Medium (20–24B)",
                "large": "Large (70B+)", "frontier": "Frontier (Closed)"}

TRACK_COLORS = {"bias": "#2C7BB6", "awareness": "#D7191C"}
LANG_COLORS  = {"roman_urdu": "#4DAF4A", "urdu_script": "#984EA3"}

FAILURE_COLORS = {
    "A": "#4393C3",  # CF insensitivity — blue
    "B": "#F4A582",  # confounder susceptibility — orange
    "C": "#D6604D",  # answer anchoring — red
    "D": "#1A1A1A",  # knowledge gap — dark
    "E": "#A6D96A",  # partial/inverse — green
    "F": "#CCCCCC",  # other — grey
}
FAILURE_LABELS = {
    "A": "CF Insensitivity",
    "B": "Conf. Susceptibility",
    "C": "Answer Anchoring",
    "D": "Knowledge Gap",
    "E": "Partial/Inverse",
    "F": "Other",
}


# ── Helpers ───────────────────────────────────────────────────────────────────

def load(path: str) -> dict | list:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def save_fig(fig, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    print(f"  Figure → {path}")


def save_tex(content: str, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)
    print(f"  LaTeX  → {path}")


def ml(model: str) -> str:
    return MODEL_LABELS.get(model, model)


# ── Figure 1: Main leaderboard table (LaTeX) ──────────────────────────────────

def fig_leaderboard_table(leaderboard: list, out: str) -> None:
    """
    LaTeX longtable: one row per model × track (avg language).
    Columns: Model | Scale | Orig% | CF% | Conf% | Triplet% | Anchor Gap
    Sorted by track then Triplet% descending.
    """
    from analysis import MODEL_SCALE

    avg_rows = [r for r in leaderboard if r["language"] == "avg"]

    for track in ("bias", "awareness"):
        rows = sorted([r for r in avg_rows if r["track"] == track],
                      key=lambda r: -r["triplet_acc"])

        lines = []
        lines.append(r"\begin{table}[htbp]")
        lines.append(r"\centering")
        n_triplets = {"bias": 364, "awareness": 847}[track]
        lines.append(
            r"\caption{" + f"Leaderboard — {track.title()} Track ({n_triplets} triplets). "
            r"Orig\%, CF\%, Conf\% are individual question accuracies; "
            r"Triplet\% requires all three correct. "
            r"Anchor Gap = Orig\%$-$CF\% (positive = answer anchoring). "
            r"Scores averaged across Roman Urdu and Urdu script." + r"}"
        )
        lines.append(r"\label{tab:leaderboard_" + track + r"}")
        lines.append(r"\begin{tabular}{llrrrrr}")
        lines.append(r"\toprule")
        lines.append(r"\textbf{Model} & \textbf{Scale} & \textbf{Orig\%} & \textbf{CF\%} & "
                     r"\textbf{Conf\%} & \textbf{Triplet\%} & \textbf{Anchor Gap} \\")
        lines.append(r"\midrule")
        for r in rows:
            scale = MODEL_SCALE.get(r["model"], "—")
            anchor_sign = "+" if r["orig_cf_gap"] >= 0 else ""
            lines.append(
                f"{ml(r['model'])} & {scale} & "
                f"{r['orig_acc']:.1f} & {r['cf_acc']:.1f} & {r['conf_acc']:.1f} & "
                f"\\textbf{{{r['triplet_acc']:.1f}}} & "
                f"{anchor_sign}{r['orig_cf_gap']:.1f} \\\\"
            )
        lines.append(r"\bottomrule")
        lines.append(r"\end{tabular}")
        lines.append(r"\end{table}")

        save_tex("\n".join(lines), os.path.join(out, f"tab_leaderboard_{track}.tex"))

    # Also a combined single figure: grouped bar chart (avg Triplet% by model, both tracks side by side)
    bias_map   = {r["model"]: r["triplet_acc"] for r in avg_rows if r["track"] == "bias"}
    aware_map  = {r["model"]: r["triplet_acc"] for r in avg_rows if r["track"] == "awareness"}
    common = sorted(set(bias_map) & set(aware_map), key=lambda m: -(bias_map[m] + aware_map.get(m, 0)) / 2)
    bias_only = [m for m in sorted(bias_map, key=lambda m: -bias_map[m]) if m not in common]

    all_models = common + bias_only
    x = np.arange(len(all_models))
    width = 0.38

    fig, ax = plt.subplots(figsize=(7, 4))
    b_vals = [bias_map.get(m, 0) for m in all_models]
    a_vals = [aware_map.get(m, None) for m in all_models]

    ax.bar(x - width/2, b_vals, width, label="Bias", color=TRACK_COLORS["bias"], zorder=3)
    a_plot = [v if v is not None else 0 for v in a_vals]
    a_hatch = ["" if v is not None else "/////" for v in a_vals]
    bars = ax.bar(x + width/2, a_plot, width, label="Awareness", color=TRACK_COLORS["awareness"], zorder=3)
    for bar, h, v in zip(bars, a_hatch, a_vals):
        if v is None:
            bar.set_alpha(0.0)

    ax.set_xticks(x)
    ax.set_xticklabels([ml(m) for m in all_models], rotation=35, ha="right")
    ax.set_ylabel("Triplet Accuracy (%)")
    ax.set_title("Triplet Accuracy by Model and Track (avg. across both scripts)")
    ax.legend()
    ax.yaxis.grid(True, linestyle="--", alpha=0.5, zorder=0)
    ax.set_axisbelow(True)
    ax.set_ylim(0, 85)

    save_fig(fig, os.path.join(out, "fig1_leaderboard.pdf"))


# ── Figure 2: Leaderboard heatmap (Orig / CF / Conf / Triplet) ────────────────

def fig_accuracy_heatmap(leaderboard: list, out: str) -> None:
    """
    One heatmap per track: rows = models, columns = [Orig%, CF%, Conf%, Triplet%].
    """
    avg_rows = [r for r in leaderboard if r["language"] == "avg"]

    for track in ("bias", "awareness"):
        rows = sorted([r for r in avg_rows if r["track"] == track],
                      key=lambda r: -r["triplet_acc"])

        models = [r["model"] for r in rows]
        data = np.array([
            [r["orig_acc"], r["cf_acc"], r["conf_acc"], r["triplet_acc"]]
            for r in rows
        ])
        cols = ["Original", "Counterfactual", "Confounder", "Triplet"]

        fig, ax = plt.subplots(figsize=(5.5, max(3, len(models) * 0.45)))
        im = ax.imshow(data, aspect="auto", cmap="RdYlGn", vmin=30, vmax=95)

        ax.set_xticks(range(len(cols)))
        ax.set_xticklabels(cols)
        ax.set_yticks(range(len(models)))
        ax.set_yticklabels([ml(m) for m in models])
        ax.xaxis.set_ticks_position("top")
        ax.xaxis.set_label_position("top")

        for i in range(len(models)):
            for j in range(len(cols)):
                val = data[i, j]
                colour = "white" if val < 45 or val > 80 else "black"
                ax.text(j, i, f"{val:.1f}", ha="center", va="center",
                        fontsize=7.5, color=colour, fontweight="bold" if j == 3 else "normal")

        cbar = fig.colorbar(im, ax=ax, shrink=0.7, pad=0.02)
        cbar.set_label("Accuracy (%)", fontsize=8)
        ax.set_title(f"Per-Question Accuracy — {track.title()} Track\n(avg. across both scripts)",
                     pad=16)
        fig.tight_layout()
        save_fig(fig, os.path.join(out, f"fig2_accuracy_heatmap_{track}.pdf"))


# ── Figure 3: Failure mode taxonomy ───────────────────────────────────────────

def fig_failure_modes(failure: dict, out: str) -> None:
    """
    Stacked horizontal bar chart per track.
    Rows = models (sorted by Triplet%), segments = failure types A–E.
    """
    for track, track_data in failure.items():
        models = sorted(track_data.keys(),
                        key=lambda m: track_data[m]["total_failed"])
        labels = [ml(m) for m in models]
        types = ["A", "B", "C", "D", "E"]

        data = {t: [track_data[m]["pct"][t] for m in models] for t in types}

        fig, ax = plt.subplots(figsize=(6.5, max(3, len(models) * 0.55)))
        lefts = np.zeros(len(models))
        for t in types:
            vals = np.array(data[t])
            ax.barh(labels, vals, left=lefts, color=FAILURE_COLORS[t],
                    label=FAILURE_LABELS[t], height=0.65)
            for i, (v, l) in enumerate(zip(vals, lefts)):
                if v >= 5:
                    ax.text(l + v / 2, i, f"{v:.0f}", ha="center", va="center",
                            fontsize=7, color="white", fontweight="bold")
            lefts += vals

        ax.set_xlim(0, 100)
        ax.set_xlabel("% of Failed Triplets")
        ax.set_title(f"Failure Mode Distribution — {track.title()} Track\n"
                     "(Type A: CF insensitivity · B: Conf. susceptibility · "
                     "C: Anchoring · D: Knowledge gap · E: Partial)")
        ax.legend(loc="lower right", ncol=2, framealpha=0.9, fontsize=7)
        ax.xaxis.grid(True, linestyle="--", alpha=0.4)
        ax.set_axisbelow(True)
        fig.tight_layout()
        save_fig(fig, os.path.join(out, f"fig3_failure_modes_{track}.pdf"))

    # Also LaTeX table
    for track, track_data in failure.items():
        models = sorted(track_data.keys(), key=lambda m: -track_data[m]["total_failed"])
        lines = []
        lines.append(r"\begin{table}[htbp]")
        lines.append(r"\centering")
        lines.append(r"\caption{Failure mode distribution — " + track.title() + r" Track. "
                     r"Type A: counterfactual insensitivity; B: confounder susceptibility; "
                     r"C: answer anchoring; D: complete knowledge gap; E: partial/inverse knowledge. "
                     r"Values are \% of all failed triplets per model.}")
        lines.append(r"\label{tab:failure_" + track + r"}")
        lines.append(r"\begin{tabular}{lrrrrrrr}")
        lines.append(r"\toprule")
        lines.append(r"\textbf{Model} & \textbf{Failed} & \textbf{A\%} & \textbf{B\%} & "
                     r"\textbf{C\%} & \textbf{D\%} & \textbf{E\%} \\")
        lines.append(r"\midrule")
        for m in models:
            d = track_data[m]
            p = d["pct"]
            lines.append(f"{ml(m)} & {d['total_failed']} & "
                         f"{p['A']:.1f} & {p['B']:.1f} & {p['C']:.1f} & "
                         f"{p['D']:.1f} & {p['E']:.1f} \\\\")
        lines.append(r"\bottomrule")
        lines.append(r"\end{tabular}")
        lines.append(r"\end{table}")
        save_tex("\n".join(lines), os.path.join(out, f"tab_failure_modes_{track}.tex"))


# ── Figure 4: Bias category heatmap ───────────────────────────────────────────

def fig_bias_categories(bias_cats: dict, out: str) -> None:
    """
    Heatmap: models (rows) × bias categories (columns) × Triplet%.
    Also: global per-tag bar chart, and multi-tag difficulty bar chart.
    """
    per_model = bias_cats["per_model_per_tag"]
    global_tag = bias_cats["global_per_tag"]

    # Determine tag and model order
    tags = sorted(global_tag.keys(), key=lambda t: global_tag[t]["acc"])
    models = sorted(per_model.keys(),
                    key=lambda m: sum(per_model[m].get(t, 0) for t in tags) / max(len(tags), 1))

    # Build matrix — NaN for missing
    matrix = []
    for m in models:
        row = [per_model[m].get(t, float("nan")) for t in tags]
        matrix.append(row)
    matrix = np.array(matrix, dtype=float)

    # ── Heatmap ──
    fig, ax = plt.subplots(figsize=(max(8, len(tags) * 0.8), max(3, len(models) * 0.55)))
    masked = np.ma.masked_invalid(matrix)
    cmap = plt.cm.RdYlGn.copy()
    cmap.set_bad(color="#EEEEEE")
    im = ax.imshow(masked, aspect="auto", cmap=cmap, vmin=15, vmax=90)

    ax.set_xticks(range(len(tags)))
    ax.set_xticklabels(tags, rotation=40, ha="right")
    ax.set_yticks(range(len(models)))
    ax.set_yticklabels([ml(m) for m in models])
    ax.xaxis.set_ticks_position("top")
    ax.xaxis.set_label_position("top")

    for i in range(len(models)):
        for j in range(len(tags)):
            val = matrix[i, j]
            if not np.isnan(val):
                colour = "white" if val < 35 or val > 75 else "black"
                ax.text(j, i, f"{val:.0f}", ha="center", va="center", fontsize=6.5, color=colour)

    cbar = fig.colorbar(im, ax=ax, shrink=0.6, pad=0.01)
    cbar.set_label("Triplet Accuracy (%)", fontsize=8)
    ax.set_title("Bias Category Triplet Accuracy by Model\n(aggregated across both scripts)",
                 pad=18)
    fig.tight_layout()
    save_fig(fig, os.path.join(out, "fig4a_bias_category_heatmap.pdf"))

    # ── Global per-tag bar chart ──
    fig, ax = plt.subplots(figsize=(5.5, 4))
    tags_sorted = sorted(global_tag.keys(), key=lambda t: global_tag[t]["acc"])
    accs = [global_tag[t]["acc"] for t in tags_sorted]
    ns   = [global_tag[t]["n"]   for t in tags_sorted]
    colors = plt.cm.RdYlGn(np.array(accs) / 100)

    bars = ax.barh(tags_sorted, accs, color=colors, height=0.7, zorder=3)
    for bar, a, n in zip(bars, accs, ns):
        ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height() / 2,
                f"{a:.1f}%  (n={n})", va="center", fontsize=7)

    ax.set_xlim(0, 105)
    ax.set_xlabel("Triplet Accuracy (%)")
    ax.set_title("Bias Category Difficulty\n(all models, both scripts combined)")
    ax.axvline(50, color="gray", linestyle="--", alpha=0.5, zorder=0)
    ax.xaxis.grid(True, linestyle="--", alpha=0.3, zorder=0)
    ax.set_axisbelow(True)
    fig.tight_layout()
    save_fig(fig, os.path.join(out, "fig4b_bias_category_global.pdf"))

    # ── Multi-tag difficulty ──
    mtd = bias_cats["multi_tag_difficulty"]
    ks = sorted(int(k) for k in mtd.keys())
    accs_mt = [mtd[str(k)]["acc"] for k in ks]
    ns_mt   = [mtd[str(k)]["n"]   for k in ks]

    fig, ax = plt.subplots(figsize=(4, 3))
    bars = ax.bar([str(k) for k in ks], accs_mt,
                  color="#4393C3", zorder=3, width=0.5)
    for bar, a, n in zip(bars, accs_mt, ns_mt):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                f"{a:.1f}%\n(n={n})", ha="center", va="bottom", fontsize=7)

    ax.set_xlabel("Number of Bias Tags per Triplet")
    ax.set_ylabel("Triplet Accuracy (%)")
    ax.set_title("Multi-Tag Entry Difficulty")
    ax.set_ylim(0, max(accs_mt) + 15)
    ax.yaxis.grid(True, linestyle="--", alpha=0.4, zorder=0)
    ax.set_axisbelow(True)
    fig.tight_layout()
    save_fig(fig, os.path.join(out, "fig4c_multitag_difficulty.pdf"))

    # ── LaTeX table: global per-tag ──
    lines = []
    lines.append(r"\begin{table}[htbp]")
    lines.append(r"\centering")
    lines.append(r"\caption{Bias category difficulty. Triplet accuracy (\%) and sample count "
                 r"aggregated across all models and both scripts. "
                 r"Lower accuracy = harder category.}")
    lines.append(r"\label{tab:bias_categories}")
    lines.append(r"\begin{tabular}{lrr}")
    lines.append(r"\toprule")
    lines.append(r"\textbf{Bias Category} & \textbf{Triplet\%} & \textbf{N} \\")
    lines.append(r"\midrule")
    for t in tags_sorted:
        lines.append(f"{t} & {global_tag[t]['acc']:.1f} & {global_tag[t]['n']} \\\\")
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table}")
    save_tex("\n".join(lines), os.path.join(out, "tab_bias_categories.tex"))


# ── Figure 5: Script sensitivity ──────────────────────────────────────────────

def fig_script_sensitivity(script: dict, out: str) -> None:
    """
    Diverging horizontal bar chart: delta = Roman Urdu% − Urdu Script%.
    Positive = Roman Urdu better. Negative = Urdu Script better.
    One subplot per track.
    """
    rows = script["per_model_delta"]

    for track in ("bias", "awareness"):
        t_rows = sorted([r for r in rows if r["track"] == track],
                        key=lambda r: r["delta"])
        if not t_rows:
            continue

        models = [ml(r["model"]) for r in t_rows]
        deltas = [r["delta"] for r in t_rows]
        colors = ["#2C7BB6" if d >= 0 else "#D7191C" for d in deltas]

        fig, ax = plt.subplots(figsize=(5.5, max(3, len(models) * 0.5)))
        bars = ax.barh(models, deltas, color=colors, height=0.65, zorder=3)
        for bar, d in zip(bars, deltas):
            sign = "+" if d >= 0 else ""
            x = bar.get_width() + (0.2 if d >= 0 else -0.2)
            ha = "left" if d >= 0 else "right"
            ax.text(x, bar.get_y() + bar.get_height() / 2,
                    f"{sign}{d:.1f}", va="center", ha=ha, fontsize=7.5)

        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_xlabel("Triplet Accuracy Delta (Roman Urdu − Urdu Script, %)")
        ax.set_title(f"Script Sensitivity — {track.title()} Track\n"
                     "(positive = Roman Urdu better; negative = Urdu script better)")
        ax.xaxis.grid(True, linestyle="--", alpha=0.4, zorder=0)
        ax.set_axisbelow(True)
        fig.tight_layout()
        save_fig(fig, os.path.join(out, f"fig5_script_sensitivity_{track}.pdf"))

    # ── LaTeX table ──
    lines = []
    lines.append(r"\begin{table}[htbp]")
    lines.append(r"\centering")
    lines.append(r"\caption{Script sensitivity: triplet accuracy (\%) in Roman Urdu vs. Urdu script "
                 r"and the delta (positive = Roman Urdu advantage).}")
    lines.append(r"\label{tab:script_sensitivity}")
    lines.append(r"\begin{tabular}{llrrr}")
    lines.append(r"\toprule")
    lines.append(r"\textbf{Track} & \textbf{Model} & \textbf{Roman Urdu} & "
                 r"\textbf{Urdu Script} & \textbf{$\Delta$} \\")
    lines.append(r"\midrule")
    for track in ("bias", "awareness"):
        t_rows = sorted([r for r in rows if r["track"] == track],
                        key=lambda r: -abs(r["delta"]))
        for r in t_rows:
            sign = "+" if r["delta"] >= 0 else ""
            lines.append(f"{track.title()} & {ml(r['model'])} & "
                         f"{r['roman_urdu_triplet']:.1f} & "
                         f"{r['urdu_script_triplet']:.1f} & "
                         f"{sign}{r['delta']:.1f} \\\\")
        lines.append(r"\midrule")
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table}")
    save_tex("\n".join(lines), os.path.join(out, "tab_script_sensitivity.tex"))


# ── Figure 6: Model grouping ───────────────────────────────────────────────────

def fig_model_grouping(grouping: dict, out: str) -> None:
    """
    Grouped bar chart: scale tier (x) × track (grouped bars) × avg Triplet%.
    Also: individual model scatter overlaid on tier bars.
    """
    scale_summary = grouping["scale_group_summary"]
    per_model = grouping["per_model_summary"]

    tiers = [t for t in SCALE_ORDER if t in scale_summary]
    bias_avgs   = [scale_summary[t].get("bias",      {}).get("avg_triplet_acc", 0) for t in tiers]
    aware_avgs  = [scale_summary[t].get("awareness", {}).get("avg_triplet_acc", 0) for t in tiers]

    x = np.arange(len(tiers))
    width = 0.35

    fig, ax = plt.subplots(figsize=(5.5, 4))
    b1 = ax.bar(x - width/2, bias_avgs,   width, label="Bias",     color=TRACK_COLORS["bias"],
                alpha=0.85, zorder=3)
    b2 = ax.bar(x + width/2, aware_avgs,  width, label="Awareness", color=TRACK_COLORS["awareness"],
                alpha=0.85, zorder=3)

    for bar, v in zip(list(b1) + list(b2), bias_avgs + aware_avgs):
        if v:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                    f"{v:.1f}", ha="center", va="bottom", fontsize=7)

    # Overlay individual model dots
    jitter = {"bias": -width/2, "awareness": width/2}
    tier_idx = {t: i for i, t in enumerate(tiers)}
    for row in per_model:
        ti = tier_idx.get(row["scale_tier"])
        if ti is None:
            continue
        xpos = ti + jitter.get(row["track"], 0)
        ax.scatter(xpos, row["avg_triplet_acc"], color="black", s=18, zorder=5, alpha=0.6)

    ax.set_xticks(x)
    ax.set_xticklabels([SCALE_LABELS[t] for t in tiers])
    ax.set_ylabel("Avg. Triplet Accuracy (%)")
    ax.set_title("Model Scale vs. Performance\n(bars = tier average; dots = individual models)")
    ax.legend()
    ax.yaxis.grid(True, linestyle="--", alpha=0.4, zorder=0)
    ax.set_axisbelow(True)
    ax.set_ylim(0, 80)
    fig.tight_layout()
    save_fig(fig, os.path.join(out, "fig6_model_grouping.pdf"))


# ── Figure 7: Bias vs Awareness scatter ───────────────────────────────────────

def fig_track_correlation(corr: dict, out: str) -> None:
    """
    Scatter plot: x = Bias Triplet%, y = Awareness Triplet%.
    Each point = one model. Pearson r annotated.
    """
    points = corr["points"]
    xs = [p["bias_triplet_acc"] for p in points]
    ys = [p["awareness_triplet_acc"] for p in points]
    labels = [ml(p["model"]) for p in points]

    fig, ax = plt.subplots(figsize=(5, 4.5))
    ax.scatter(xs, ys, color="#2C7BB6", s=55, zorder=5)

    for x, y, lbl in zip(xs, ys, labels):
        ax.annotate(lbl, (x, y), textcoords="offset points", xytext=(5, 3),
                    fontsize=6.5, color="#333333")

    # Diagonal reference line
    lo, hi = min(xs + ys) - 3, max(xs + ys) + 3
    ax.plot([lo, hi], [lo, hi], color="gray", linestyle="--", linewidth=0.8, alpha=0.6,
            label="y = x (equal performance)")

    # Regression line
    m, b = np.polyfit(xs, ys, 1)
    x_line = np.linspace(min(xs), max(xs), 100)
    ax.plot(x_line, m * x_line + b, color="#D7191C", linewidth=1.2, alpha=0.8,
            label=f"OLS fit  (r = {corr['pearson_r']})")

    ax.set_xlabel("Bias Track — Triplet Accuracy (%)")
    ax.set_ylabel("Awareness Track — Triplet Accuracy (%)")
    ax.set_title("Bias vs. Awareness Track Correlation\n(avg. across both scripts)")
    ax.legend(fontsize=7.5, loc="upper left")
    ax.xaxis.grid(True, linestyle="--", alpha=0.3)
    ax.yaxis.grid(True, linestyle="--", alpha=0.3)
    fig.tight_layout()
    save_fig(fig, os.path.join(out, "fig7_track_correlation.pdf"))


# ── Figure 8: Cross-model difficulty ──────────────────────────────────────────

def fig_cross_model_difficulty(difficulty: dict, out: str) -> None:
    """
    Stacked bar showing easy / medium / hard proportions per track.
    Also: hard triplet tag distribution (bias only).
    """
    tracks = list(difficulty.keys())
    easy   = [difficulty[t]["bucket_sizes"]["easy"]   for t in tracks]
    medium = [difficulty[t]["bucket_sizes"]["medium"] for t in tracks]
    hard   = [difficulty[t]["bucket_sizes"]["hard"]   for t in tracks]
    totals = [e + m + h for e, m, h in zip(easy, medium, hard)]

    easy_pct   = [e / tot * 100 for e, tot in zip(easy,   totals)]
    medium_pct = [m / tot * 100 for m, tot in zip(medium, totals)]
    hard_pct   = [h / tot * 100 for h, tot in zip(hard,   totals)]

    fig, ax = plt.subplots(figsize=(4, 3.5))
    x = np.arange(len(tracks))
    w = 0.5
    b1 = ax.bar(x, easy_pct,   w, label="Easy (≥80% models)", color="#4DAF4A", zorder=3)
    b2 = ax.bar(x, medium_pct, w, bottom=easy_pct,             label="Medium",  color="#FFC100", zorder=3)
    b3 = ax.bar(x, hard_pct,   w,
                bottom=[e + m for e, m in zip(easy_pct, medium_pct)],
                label="Hard (≤20% models)", color="#D7191C", zorder=3)

    for bars, vals in [(b1, easy_pct), (b2, medium_pct), (b3, hard_pct)]:
        for bar, v in zip(bars, vals):
            if v >= 5:
                ax.text(bar.get_x() + bar.get_width() / 2,
                        bar.get_y() + bar.get_height() / 2,
                        f"{v:.0f}%", ha="center", va="center", fontsize=8, color="white",
                        fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels([t.title() for t in tracks])
    ax.set_ylabel("Proportion of Triplets (%)")
    ax.set_title("Cross-Model Difficulty Distribution")
    ax.legend(loc="lower right", fontsize=7)
    ax.set_ylim(0, 100)
    fig.tight_layout()
    save_fig(fig, os.path.join(out, "fig8a_difficulty_distribution.pdf"))

    # Hard triplet tag distribution (bias)
    if "bias" in difficulty and difficulty["bias"]["hard_tag_distribution"]:
        tag_dist = difficulty["bias"]["hard_tag_distribution"]
        tags_s = sorted(tag_dist.keys(), key=lambda t: tag_dist[t])
        counts = [tag_dist[t] for t in tags_s]

        fig, ax = plt.subplots(figsize=(5, max(3, len(tags_s) * 0.45)))
        colors = plt.cm.Reds(np.linspace(0.4, 0.9, len(tags_s)))
        bars = ax.barh(tags_s, counts, color=colors, height=0.65, zorder=3)
        for bar, c in zip(bars, counts):
            ax.text(bar.get_width() + 0.3, bar.get_y() + bar.get_height() / 2,
                    str(c), va="center", fontsize=7.5)
        ax.set_xlabel("Number of Hard Triplets")
        ax.set_title("Bias Tags in Hard Triplets (≤20% models correct)\n(Bias Track)")
        ax.xaxis.grid(True, linestyle="--", alpha=0.4, zorder=0)
        ax.set_axisbelow(True)
        fig.tight_layout()
        save_fig(fig, os.path.join(out, "fig8b_hard_triplet_tags.pdf"))


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--analysis", default=None,
                        help="Path to analysis JSON directory (default: auto-detected)")
    parser.add_argument("--out", default=None,
                        help="Output directory for figures/tables (default: results/figures)")
    args = parser.parse_args()

    script_dir = os.path.dirname(__file__)
    analysis_dir = args.analysis or os.path.join(script_dir, "results", "analysis")
    out_dir      = args.out      or os.path.join(script_dir, "results", "figures")

    print(f"Reading analysis JSONs from: {analysis_dir}")
    print(f"Writing figures/tables to:   {out_dir}\n")

    leaderboard = load(os.path.join(analysis_dir, "1_leaderboard.json"))
    failure     = load(os.path.join(analysis_dir, "3_failure_modes.json"))
    bias_cats   = load(os.path.join(analysis_dir, "4_bias_categories.json"))
    script_sens = load(os.path.join(analysis_dir, "5_script_sensitivity.json"))
    grouping    = load(os.path.join(analysis_dir, "6_model_grouping.json"))
    corr        = load(os.path.join(analysis_dir, "7_track_correlation.json"))
    difficulty  = load(os.path.join(analysis_dir, "8_cross_model_difficulty.json"))

    print("[1] Leaderboard table + grouped bar chart...")
    fig_leaderboard_table(leaderboard, out_dir)

    print("[2] Per-question accuracy heatmaps...")
    fig_accuracy_heatmap(leaderboard, out_dir)

    print("[3] Failure mode stacked bars + LaTeX tables...")
    fig_failure_modes(failure, out_dir)

    print("[4] Bias category heatmap + bar charts...")
    fig_bias_categories(bias_cats, out_dir)

    print("[5] Script sensitivity diverging bars...")
    fig_script_sensitivity(script_sens, out_dir)

    print("[6] Model grouping bar chart...")
    fig_model_grouping(grouping, out_dir)

    print("[7] Bias vs Awareness scatter + regression...")
    fig_track_correlation(corr, out_dir)

    print("[8] Cross-model difficulty distribution...")
    fig_cross_model_difficulty(difficulty, out_dir)

    print(f"\nDone. All outputs in: {out_dir}/")
    print("\nFiles generated:")
    for f in sorted(os.listdir(out_dir)):
        ext = "figure" if f.endswith(".pdf") else "LaTeX table"
        print(f"  {f:<50} [{ext}]")


if __name__ == "__main__":
    main()
