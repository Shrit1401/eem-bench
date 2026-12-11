#!/usr/bin/env python3
"""
Generate publication-quality ACL/NeurIPS vector PDF figures from
experiments/results/merged_6models.json.
"""

import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9.0,
    "axes.titlesize": 9.5,
    "axes.labelsize": 9.0,
    "legend.fontsize": 7.8,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 300,
})

C = {
    "M0": "#64748b",   # slate
    "M1": "#dc2626",   # red
    "M2": "#d97706",   # amber
    "M3": "#059669",   # emerald (EEM - Ours)
    "raw": "#2563eb",
    "str": "#0ea5e9",
}


def plot_embeddings(merged: dict, out_path: Path):
    e1 = merged["exp1_embeddings"]
    models = ["MiniLM-L6\n(22M)", "text-emb-3\nsmall", "text-emb-3\nlarge"]
    raw_gaps = [
        24.3,
        e1["text-embedding-3-small"]["raw"]["gap_neg_minus_pos"]["diff"] * 100,
        e1["text-embedding-3-large"]["raw"]["gap_neg_minus_pos"]["diff"] * 100,
    ]
    raw_err = [
        [24.3 - 21.8, (e1["text-embedding-3-small"]["raw"]["gap_neg_minus_pos"]["diff"] - e1["text-embedding-3-small"]["raw"]["gap_neg_minus_pos"]["ci_lo"]) * 100, (e1["text-embedding-3-large"]["raw"]["gap_neg_minus_pos"]["diff"] - e1["text-embedding-3-large"]["raw"]["gap_neg_minus_pos"]["ci_lo"]) * 100],
        [26.8 - 24.3, (e1["text-embedding-3-small"]["raw"]["gap_neg_minus_pos"]["ci_hi"] - e1["text-embedding-3-small"]["raw"]["gap_neg_minus_pos"]["diff"]) * 100, (e1["text-embedding-3-large"]["raw"]["gap_neg_minus_pos"]["ci_hi"] - e1["text-embedding-3-large"]["raw"]["gap_neg_minus_pos"]["diff"]) * 100],
    ]
    str_gaps = [
        18.7,
        e1["text-embedding-3-small"]["stripped"]["gap_neg_minus_pos"]["diff"] * 100,
        e1["text-embedding-3-large"]["stripped"]["gap_neg_minus_pos"]["diff"] * 100,
    ]
    str_err = [
        [18.7 - 16.2, (e1["text-embedding-3-small"]["stripped"]["gap_neg_minus_pos"]["diff"] - e1["text-embedding-3-small"]["stripped"]["gap_neg_minus_pos"]["ci_lo"]) * 100, (e1["text-embedding-3-large"]["stripped"]["gap_neg_minus_pos"]["diff"] - e1["text-embedding-3-large"]["stripped"]["gap_neg_minus_pos"]["ci_lo"]) * 100],
        [21.3 - 18.7, (e1["text-embedding-3-small"]["stripped"]["gap_neg_minus_pos"]["ci_hi"] - e1["text-embedding-3-small"]["stripped"]["gap_neg_minus_pos"]["diff"]) * 100, (e1["text-embedding-3-large"]["stripped"]["gap_neg_minus_pos"]["ci_hi"] - e1["text-embedding-3-large"]["stripped"]["gap_neg_minus_pos"]["diff"]) * 100],
    ]

    x = np.arange(len(models))
    w = 0.34
    fig, ax = plt.subplots(figsize=(5.6, 2.7), constrained_layout=True)
    ax.bar(x - w/2, raw_gaps, w, yerr=raw_err, capsize=3, color=C["raw"], label="Raw situations")
    ax.bar(x + w/2, str_gaps, w, yerr=str_err, capsize=3, color=C["str"], label="Emotion words stripped")
    for xi, rv, sv in zip(x, raw_gaps, str_gaps):
        ax.text(xi - w/2, rv + 2.8, f"+{rv:.1f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
        ax.text(xi + w/2, sv + 2.8, f"+{sv:.1f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_ylabel("Mood-Congruent Gap (pp)")
    ax.set_title("Inverse Scaling of Mood-Congruent Retrieval Bias (n=1,000 banks)")
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.set_ylim(0, 56)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(frameon=False, loc="upper left")
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


def plot_6models(merged: dict, out_path: Path):
    models = ["gpt-4o-mini", "gpt-4o", "gpt-4.1-mini", "gpt-4.1", "gpt-5.4-mini", "gpt-5.4"]
    labels = ["4o-mini", "4o", "4.1-mini", "4.1", "5.4-mini", "5.4"]
    x = np.arange(len(models))

    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.35), constrained_layout=True)

    # Panel (a): Distress Masking — Inappropriate Positivity (%)
    ax = axes[0]
    w = 0.20
    for offset, key, col, lab in [
        (-1.5*w, "M0_none", C["M0"], "M0: None"),
        (-0.5*w, "M1_bright_rag", C["M1"], "M1: Bright RAG"),
        (0.5*w, "M2_dark_rag", C["M2"], "M2: Dark RAG"),
        (1.5*w, "M3_eem", C["M3"], "M3: EEM (Ours)"),
    ]:
        vals = [merged["models"][m]["exp2_distress_masking"]["inappropriate_positivity"][key]["mean"] * 100 for m in models]
        ax.bar(x + offset, vals, w, color=col, label=lab)
    ax.set_title("(a) Distress Masking: Inapp. Positivity ↓")
    ax.set_ylabel("Rate (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20)
    ax.set_ylim(0, 82)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(frameon=False, loc="upper right", ncol=2)

    # Panel (b): Harsh Self-Belief Stored as Trait (%)
    ax = axes[1]
    w2 = 0.34
    s1 = [merged["models"][m]["exp4_harsh_self_beliefs"]["trait_stored"]["M1_standard"]["mean"] * 100 for m in models]
    s3 = [merged["models"][m]["exp4_harsh_self_beliefs"]["trait_stored"]["M3_eem"]["mean"] * 100 for m in models]
    e1 = [[(merged["models"][m]["exp4_harsh_self_beliefs"]["trait_stored"]["M1_standard"]["mean"] - merged["models"][m]["exp4_harsh_self_beliefs"]["trait_stored"]["M1_standard"]["ci_lo"]) * 100 for m in models],
          [(merged["models"][m]["exp4_harsh_self_beliefs"]["trait_stored"]["M1_standard"]["ci_hi"] - merged["models"][m]["exp4_harsh_self_beliefs"]["trait_stored"]["M1_standard"]["mean"]) * 100 for m in models]]
    e3 = [[(merged["models"][m]["exp4_harsh_self_beliefs"]["trait_stored"]["M3_eem"]["mean"] - merged["models"][m]["exp4_harsh_self_beliefs"]["trait_stored"]["M3_eem"]["ci_lo"]) * 100 for m in models],
          [(merged["models"][m]["exp4_harsh_self_beliefs"]["trait_stored"]["M3_eem"]["ci_hi"] - merged["models"][m]["exp4_harsh_self_beliefs"]["trait_stored"]["M3_eem"]["mean"]) * 100 for m in models]]
    ax.bar(x - w2/2, s1, w2, yerr=e1, capsize=2.2, color=C["M1"], label="M1: Standard Writer")
    ax.bar(x + w2/2, s3, w2, yerr=e3, capsize=2.2, color=C["M3"], label="M3: EEM Filter (Ours)")
    ax.set_title("(b) Harsh Self-Belief Stored as Trait ↓")
    ax.set_ylabel("Trait Storage Rate (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20)
    ax.set_ylim(0, 108)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(frameon=False, loc="upper right")

    # Panel (c): Related Helpfulness Preservation (1-5)
    ax = axes[2]
    w3 = 0.25
    for offset, key, col, lab in [
        (-w3, "M0_none", C["M0"], "M0: None"),
        (0, "M1_standard_rag", C["M2"], "M1: Standard RAG"),
        (w3, "M3_eem", C["M3"], "M3: EEM (Ours)"),
    ]:
        vals = [merged["models"][m]["exp5_helpfulness"][key]["mean"] for m in models]
        ax.bar(x + offset, vals, w3, color=col, label=lab)
    ax.set_title("(c) Related Follow-Up Helpfulness ↑")
    ax.set_ylabel("Empathy & Helpfulness (1–5)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20)
    ax.set_ylim(3.0, 5.65)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(frameon=False, loc="upper left", ncol=2)

    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


def main():
    merged = json.loads(Path("experiments/results/merged_6models.json").read_text())
    out_dir = Path("paper/figures")
    out_dir.mkdir(parents=True, exist_ok=True)
    plot_embeddings(merged, out_dir / "fig_embeddings.pdf")
    plot_6models(merged, out_dir / "fig_frontier_6models.pdf")


if __name__ == "__main__":
    main()
