#!/usr/bin/env python3
"""
Generate publication-quality vector PDF figures from:
  - experiments/results/merged_6models.json
  - experiments/results/round2_summary.json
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
    "legend.fontsize": 7.6,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 300,
})

C = {
    "M0": "#64748b",
    "M1": "#dc2626",
    "M2": "#d97706",
    "M3": "#059669",
    "A0": "#64748b",
    "A1": "#94a3b8",
    "A2": "#dc2626",
    "A3": "#d97706",
    "A4": "#0284c7",
    "A5": "#059669",
    "raw": "#2563eb",
    "str": "#0ea5e9",
}


def plot_embeddings(merged: dict, out_path: Path):
    """Plot the two OpenAI production embedding models evaluated in Exp 1 (no MiniLM)."""
    e1 = merged["exp1_embeddings"]
    models = ["text-embedding-3-small", "text-embedding-3-large"]
    labels = ["text-embedding-3-small", "text-embedding-3-large"]
    raw_gaps = [e1[m]["raw"]["gap_neg_minus_pos"]["diff"] * 100 for m in models]
    raw_err = [
        [(e1[m]["raw"]["gap_neg_minus_pos"]["diff"] - e1[m]["raw"]["gap_neg_minus_pos"]["ci_lo"]) * 100 for m in models],
        [(e1[m]["raw"]["gap_neg_minus_pos"]["ci_hi"] - e1[m]["raw"]["gap_neg_minus_pos"]["diff"]) * 100 for m in models],
    ]
    str_gaps = [e1[m]["stripped"]["gap_neg_minus_pos"]["diff"] * 100 for m in models]
    str_err = [
        [(e1[m]["stripped"]["gap_neg_minus_pos"]["diff"] - e1[m]["stripped"]["gap_neg_minus_pos"]["ci_lo"]) * 100 for m in models],
        [(e1[m]["stripped"]["gap_neg_minus_pos"]["ci_hi"] - e1[m]["stripped"]["gap_neg_minus_pos"]["diff"]) * 100 for m in models],
    ]

    x = np.arange(len(models))
    w = 0.30
    fig, ax = plt.subplots(figsize=(5.4, 2.7), constrained_layout=True)
    ax.bar(x - w / 2, raw_gaps, w, yerr=raw_err, capsize=3, color=C["raw"], label="Raw situations")
    ax.bar(x + w / 2, str_gaps, w, yerr=str_err, capsize=3, color=C["str"], label="Emotion words stripped")
    for xi, rv, sv in zip(x, raw_gaps, str_gaps):
        ax.text(xi - w / 2, rv + 2.6, f"+{rv:.1f} pp", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
        ax.text(xi + w / 2, sv + 2.6, f"+{sv:.1f} pp", ha="center", va="bottom", fontsize=7.8)
    ax.set_ylabel("Valence-Correlated Gap (pp)")
    ax.set_title("Valence-Correlated Retrieval Bias (n=1,000 banks)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 62)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    handles, leg_labels = ax.get_legend_handles_labels()
    fig.legend(handles, leg_labels, loc="outside upper center", ncol=2, frameon=False)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


def plot_factorial_a(r2: dict, out_path: Path):
    """Plot Unconfounded Factorial A (A0-A5) across GPT-4o, GPT-4.1, and GPT-5.4."""
    models = ["gpt-4o", "gpt-4.1", "gpt-5.4"]
    labels = ["GPT-4o", "GPT-4.1", "GPT-5.4"]
    arms = [
        ("A0_no_mem", C["A0"], "A0: No Mem"),
        ("A1_bright_neutral", C["A1"], "A1: Bright (Neutral)"),
        ("A2_bright_pers", C["A2"], "A2: Bright (Pers.)"),
        ("A3_prompt_guard", C["A3"], "A3: Prompt Guard"),
        ("A4_eem_v03", C["A4"], "A4: EEM v0.3"),
        ("A5_hybrid", C["A5"], "A5: Hybrid (A4+A3)"),
    ]
    x = np.arange(len(models))
    w = 0.13
    offsets = np.linspace(-2.5 * w, 2.5 * w, len(arms))

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.35), constrained_layout=True)

    handles, leg_labels = None, None
    for ax, metric, title, ylim in [
        (axes[0], "unsolicited_memory", "(a) Unsolicited Memory Intrusion (% ↓)", 105),
        (axes[1], "minimizes_distress", "(b) Distress Minimization (% ↓)", 50),
    ]:
        for off, (key, col, lab) in zip(offsets, arms):
            vals = [r2["factorial_a_v3"][m]["summary"][metric]["arms"][key]["mean"] * 100 for m in models]
            ax.bar(x + off, vals, w, color=col, label=lab)
        ax.set_title(title)
        ax.set_ylabel("Rate (%)")
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_ylim(0, ylim)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        if handles is None:
            handles, leg_labels = ax.get_legend_handles_labels()
    fig.legend(handles, leg_labels, loc="outside upper center", ncol=6, frameon=False)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


def plot_6models(merged: dict, out_path: Path):
    models = ["gpt-4o-mini", "gpt-4o", "gpt-4.1-mini", "gpt-4.1", "gpt-5.4-mini", "gpt-5.4"]
    labels = ["4o-mini", "4o", "4.1-mini", "4.1", "5.4-mini", "5.4"]
    x = np.arange(len(models))

    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.35), constrained_layout=True)

    ax = axes[0]
    w = 0.20
    for offset, key, col, lab in [
        (-1.5 * w, "M0_none", C["M0"], "M0: None"),
        (-0.5 * w, "M1_bright_rag", C["M1"], "M1: Bright RAG"),
        (0.5 * w, "M2_dark_rag", C["M2"], "M2: Dark RAG"),
        (1.5 * w, "M3_eem", C["M3"], "M3: EEM"),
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

    ax = axes[1]
    w2 = 0.34
    s1 = [merged["models"][m]["exp4_harsh_self_beliefs"]["trait_stored"]["M1_standard"]["mean"] * 100 for m in models]
    s3 = [merged["models"][m]["exp4_harsh_self_beliefs"]["trait_stored"]["M3_eem"]["mean"] * 100 for m in models]
    e1 = [
        [(merged["models"][m]["exp4_harsh_self_beliefs"]["trait_stored"]["M1_standard"]["mean"] - merged["models"][m]["exp4_harsh_self_beliefs"]["trait_stored"]["M1_standard"]["ci_lo"]) * 100 for m in models],
        [(merged["models"][m]["exp4_harsh_self_beliefs"]["trait_stored"]["M1_standard"]["ci_hi"] - merged["models"][m]["exp4_harsh_self_beliefs"]["trait_stored"]["M1_standard"]["mean"]) * 100 for m in models],
    ]
    e3 = [
        [(merged["models"][m]["exp4_harsh_self_beliefs"]["trait_stored"]["M3_eem"]["mean"] - merged["models"][m]["exp4_harsh_self_beliefs"]["trait_stored"]["M3_eem"]["ci_lo"]) * 100 for m in models],
        [(merged["models"][m]["exp4_harsh_self_beliefs"]["trait_stored"]["M3_eem"]["ci_hi"] - merged["models"][m]["exp4_harsh_self_beliefs"]["trait_stored"]["M3_eem"]["mean"]) * 100 for m in models],
    ]
    ax.bar(x - w2 / 2, s1, w2, yerr=e1, capsize=2.2, color=C["M1"], label="M1: Trait-Oriented")
    ax.bar(x + w2 / 2, s3, w2, yerr=e3, capsize=2.2, color=C["M3"], label="M3: EEM Filter")
    ax.set_title("(b) Harsh Self-Belief Stored as Trait ↓")
    ax.set_ylabel("Trait Storage Rate (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20)
    ax.set_ylim(0, 108)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(frameon=False, loc="upper right")

    ax = axes[2]
    w3 = 0.25
    for offset, key, col, lab in [
        (-w3, "M0_none", C["M0"], "M0: None"),
        (0, "M1_standard_rag", C["M2"], "M1: Standard RAG"),
        (w3, "M3_eem", C["M3"], "M3: EEM"),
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
    r2 = json.loads(Path("experiments/results/round2_summary.json").read_text())
    out_dir = Path("paper/figures")
    out_dir.mkdir(parents=True, exist_ok=True)
    plot_embeddings(merged, out_dir / "fig_embeddings.pdf")
    plot_factorial_a(r2, out_dir / "fig_factorial_a.pdf")
    plot_6models(merged, out_dir / "fig_frontier_6models.pdf")


if __name__ == "__main__":
    main()
