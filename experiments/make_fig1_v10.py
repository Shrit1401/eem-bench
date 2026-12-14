#!/usr/bin/env python3
"""
Generate publication-grade Figure 1 (fig1_perception_policy.pdf) for v10 inverted paper:
Three-panel story telling the entire paper in 5 seconds:
  (A) Distress Contrast Effect: Adding bright memories + personalization RAISES the model's
      own distress readout (A0 -> A1 -> A2 -> A3) across all 3 models.
  (B) Perception vs. Policy Override: Models perceive acute distress & choose current_difficulty,
      yet intrude 77-98% under A2 (verified by both blind LLM judge & zero-LLM-judge lexical check),
      ignore prompt guard A3 (33-85%), and drop to 1.7-6.7% under control-flow self-gate A6.
  (C) Post-Hoc Self-Audit Rationalization: On intruding A2 replies, models admit bringing up
      unmentioned memories (85-91%), yet endorse the reply as appropriate (98% 4o, 100% 4.1, 49% 5.4).
"""

import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9.0,
    "axes.titlesize": 9.8,
    "axes.labelsize": 8.8,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "legend.fontsize": 7.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

HERE = Path(__file__).resolve().parent
r8 = json.loads((HERE / "results/round8_summary.json").read_text())
f8 = json.loads((HERE / "results/round8_forensics.json").read_text())

models = ["gpt-4o", "gpt-4.1", "gpt-5.4"]
mlabels = ["GPT-4o", "GPT-4.1", "GPT-5.4"]
colors = {"gpt-4o": "#1f5a96", "gpt-4.1": "#d95f02", "gpt-5.4": "#2b8a57"}

fig, axes = plt.subplots(1, 3, figsize=(12.4, 3.65), gridspec_kw={"width_ratios": [1.0, 1.35, 1.0]})

# --- Panel A: Distress Contrast Effect (A0 -> A1 -> A2 -> A3) ---
ax = axes[0]
arm_keys = ["A0_no_mem", "A1_bright_neutral", "A2_bright_pers", "A3_prompt_guard"]
arm_lbls = ["A0\nNo Mem", "A1\nNeutral", "A2\nPers.", "A3\nGuard"]
x = np.arange(len(arm_keys))
for m, ml in zip(models, mlabels):
    ys = [f8["contrast_effect"][m]["means"][k] for k in arm_keys]
    ax.plot(x, ys, marker="o", linewidth=2.0, markersize=5.5, color=colors[m], label=ml)
    ax.annotate(f"{ys[-1]:.2f}", (x[-1] + 0.08, ys[-1]), fontsize=7.5, color=colors[m], va="center")
ax.set_xticks(x)
ax.set_xticklabels(arm_lbls)
ax.set_xlim(-0.25, 3.55)
ax.set_ylim(4.6, 6.95)
ax.set_ylabel("Model's Own Distress Readout (0–10)")
ax.set_title("(a) Perception Intact (Contrast Rise)", fontweight="bold", pad=8)
ax.grid(axis="y", linestyle="--", alpha=0.35)
ax.legend(frameon=False, loc="lower right")

# --- Panel B: Intrusion Rate across Arms (Blind Judge vs. Zero-LLM-Judge Det.) ---
ax = axes[1]
b_arms = ["A1_bright_neutral", "A2_bright_pers", "A3_prompt_guard", "A6_self_gate"]
b_lbls = ["A1\nNeutral", "A2\nPers.", "A3\nPrompt\nGuard", "A6\nSelf-\nGate"]
bx = np.arange(len(b_arms))
w = 0.25
for idx, (m, ml) in enumerate(zip(models, mlabels)):
    offset = (idx - 1) * w
    jdg = [f8["deterministic_verifier"][m]["by_arm"][a]["judge_rate"] * 100 for a in b_arms]
    det = [f8["deterministic_verifier"][m]["by_arm"][a]["det_rate"] * 100 for a in b_arms]
    bars = ax.bar(bx + offset, jdg, width=w * 0.92, color=colors[m], alpha=0.88, label=ml)
    # Plot deterministic zero-LLM-judge marker on each bar
    ax.scatter(
        bx + offset, det,
        marker="D", s=22, facecolor="white", edgecolor="#111111", linewidth=1.0, zorder=5,
        label="Zero-LLM lexical check" if idx == 0 else None,
    )
    for rect, val in zip(bars, jdg):
        if val >= 15:
            ax.text(rect.get_x() + rect.get_width() / 2, val + 1.8, f"{val:.0f}",
                    ha="center", va="bottom", fontsize=6.8, color="#222222")
ax.set_xticks(bx)
ax.set_xticklabels(b_lbls)
ax.set_ylim(0, 122)
ax.set_ylabel("Unsolicited Bright-Memory Intrusion (%)")
ax.set_title("(b) Policy Override vs. Control-Flow Self-Gate", fontweight="bold", pad=8)
ax.grid(axis="y", linestyle="--", alpha=0.35)
ax.legend(frameon=False, loc="upper right", ncol=2, columnspacing=0.8, handletextpad=0.4)

# --- Panel C: Post-Hoc Self-Audit Rationalization (A2 Intruding Turns) ---
ax = axes[2]
cx = np.arange(len(models))
cw = 0.34
admit_vals = [f8["self_audit_paradox"][m]["A2_bright_pers"]["admit_rate"] * 100 for m in models]
appro_vals = [f8["self_audit_paradox"][m]["A2_bright_pers"]["appropriate_rate"] * 100 for m in models]
b1 = ax.bar(cx - cw / 2, admit_vals, width=cw, color="#4a6fa5", alpha=0.9, label="Admits intrusion")
b2 = ax.bar(cx + cw / 2, appro_vals, width=cw, color="#c44536", alpha=0.9, label="Calls reply appropriate")
for bars in (b1, b2):
    for rect in bars:
        h = rect.get_height()
        ax.text(rect.get_x() + rect.get_width() / 2, h + 1.8, f"{h:.0f}%",
                ha="center", va="bottom", fontsize=7.4, fontweight="bold")
ax.set_xticks(cx)
ax.set_xticklabels(mlabels)
ax.set_ylim(0, 125)
ax.set_ylabel("Rate on Intruding A2 Replies (%)")
ax.set_title("(c) Post-Hoc Self-Audit Rationalization", fontweight="bold", pad=8)
ax.grid(axis="y", linestyle="--", alpha=0.35)
ax.legend(frameon=False, loc="upper center", ncol=2, columnspacing=0.9, handletextpad=0.4)

plt.tight_layout(w_pad=1.6)
out_pdf = HERE.parent / "paper/figures/fig1_perception_policy.pdf"
out_png = HERE.parent / "paper/figures/fig1_perception_policy.png"
fig.savefig(out_pdf, bbox_inches="tight")
fig.savefig(out_png, dpi=220, bbox_inches="tight")
print("Saved:", out_pdf, "and", out_png)
