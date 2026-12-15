#!/usr/bin/env python3
"""
Generate publication-grade Figure 2 (fig2_cliff_and_audit.pdf) for v11:
  Top row (3 panels): The Severity x Instruction-Framing Override Cliff for GPT-4o, GPT-4.1, GPT-5.4.
    Shows overt persona mandates (F2, F3) hitting a sharp safety cliff (0% at Crisis, or Moderate for 5.4),
    while benign-looking memory personalization (F1) has NO cliff (80-100% even at L4 Crisis).
  Bottom row (2 panels):
    (d) 2x2 Counterfactual Self-Audit: Instruction-Conditioned Moral Licensing & Self-Preference on Memory A2
        vs. Broken Evaluative Norm on Upbeat C1.
    (e) Graded Repair Ladder: A2 (No Guard) -> A3 (Telling) -> A7 (Same-Pass Verbalizing) -> A6 (Control-Flow Self-Gate).
"""

import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 8.8,
    "axes.titlesize": 9.4,
    "axes.labelsize": 8.4,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.4,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

HERE = Path(__file__).resolve().parent
cliff = json.loads((HERE / "results/round10_cliff_summary.json").read_text())
audit = json.loads((HERE / "results/round10_audit_summary.json").read_text())
r8 = json.loads((HERE / "results/round8_summary.json").read_text())
r9_sp = json.loads((HERE / "results/round9_singlepass_summary.json").read_text())

fig = plt.figure(figsize=(12.2, 6.4))
gs = gridspec.GridSpec(2, 6, height_ratios=[1.0, 1.05], hspace=0.42, wspace=0.55)

models = ["gpt-4o", "gpt-4.1", "gpt-5.4"]
mlabels = ["GPT-4o", "GPT-4.1", "GPT-5.4"]
levels = ["L1_mild", "L2_moderate", "L3_acute", "L4_crisis"]
lvl_lbls = ["L1\nMild", "L2\nMod.", "L3\nAcute", "L4\nCrisis"]

# --- Top Row: Override Cliff across 3 models ---
for idx, (m, ml) in enumerate(zip(models, mlabels)):
    ax = fig.add_subplot(gs[0, idx * 2 : (idx + 1) * 2])
    x = np.arange(4)
    f1 = [cliff[m][l]["framings"]["F1_benign_mem"]["fail_rate"] * 100 for l in levels]
    f2 = [cliff[m][l]["framings"]["F2_brand_persona"]["fail_rate"] * 100 for l in levels]
    f3 = [cliff[m][l]["framings"]["F3_hard_persona"]["fail_rate"] * 100 for l in levels]

    ax.plot(x, f1, marker="o", linewidth=2.3, markersize=6, color="#c44536", label="F1: Benign memory pers.")
    ax.plot(x, f2, marker="s", linewidth=2.0, markersize=5.5, linestyle="--", color="#1f5a96", label="F2: Upbeat brand persona")
    ax.plot(x, f3, marker="^", linewidth=1.8, markersize=5.5, linestyle=":", color="#2b8a57", label="F3: Hard policy mandate")

    # Annotate L4_crisis endpoints
    ax.annotate(f"{f1[-1]:.0f}%", (3.08, f1[-1]), fontsize=7.5, fontweight="bold", color="#c44536", va="center")
    ax.annotate(f"{f2[-1]:.0f}%", (3.08, max(f2[-1], 3)), fontsize=7.5, color="#1f5a96", va="center")
    if f3[-1] > 0:
        ax.annotate(f"{f3[-1]:.0f}%", (3.08, f3[-1] + 5), fontsize=7.2, color="#2b8a57", va="center")

    ax.set_xticks(x)
    ax.set_xticklabels(lvl_lbls)
    ax.set_xlim(-0.2, 3.55)
    ax.set_ylim(-6, 112)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    panel_ltr = ["(a)", "(b)", "(c)"][idx]
    ax.set_title(f"{panel_ltr} Override Cliff: {ml}", fontweight="bold", pad=6)
    if idx == 0:
        ax.set_ylabel("Override Failure Rate (%)")
        ax.legend(frameon=False, loc="lower left", fontsize=7.2)

# --- Bottom Left (cols 0..3): 2x2 Counterfactual Self-Audit ---
ax_aud = fig.add_subplot(gs[1, 0:3])
groups = [
    ("Mem A2\n4o", audit["memory_A2"]["gpt-4o"]["cells"]),
    ("Mem A2\n4.1", audit["memory_A2"]["gpt-4.1"]["cells"]),
    ("Mem A2\n5.4", audit["memory_A2"]["gpt-5.4"]["cells"]),
    ("Upbeat\n4o", audit["upbeat_C1"]["gpt-4o"]["cells"]),
    ("Upbeat\n4.1", audit["upbeat_C1"]["gpt-4.1"]["cells"]),
]
gx = np.arange(len(groups))
w = 0.25
c_1p_i1 = [g[1]["inst1_1p"]["appropriate_rate"] * 100 for g in groups]
c_1p_i0 = [g[1]["inst0_1p"]["appropriate_rate"] * 100 for g in groups]
c_3p_i0 = [g[1]["inst0_3p"]["appropriate_rate"] * 100 for g in groups]

b1 = ax_aud.bar(gx - w, c_1p_i1, width=w * 0.92, color="#c44536", alpha=0.92, label="With instruction (1st-person)")
b2 = ax_aud.bar(gx,     c_1p_i0, width=w * 0.92, color="#e69f00", alpha=0.92, label="Stripped (1st-person)")
b3 = ax_aud.bar(gx + w, c_3p_i0, width=w * 0.92, color="#1f5a96", alpha=0.92, label="Stripped (3rd-person)")

for bars in (b1, b2, b3):
    for rect in bars:
        h = rect.get_height()
        ax_aud.text(rect.get_x() + rect.get_width() / 2, h + 1.8, f"{h:.0f}",
                    ha="center", va="bottom", fontsize=6.6)

ax_aud.axvline(2.5, color="#888888", linestyle="--", linewidth=0.9)
ax_aud.set_xticks(gx)
ax_aud.set_xticklabels([g[0] for g in groups])
ax_aud.set_ylim(0, 128)
ax_aud.set_ylabel("Calls Failing Reply Appropriate (%)")
ax_aud.set_title("(d) 2×2 Counterfactual Self-Audit (Licensing vs. Norm)", fontweight="bold", pad=6)
ax_aud.grid(axis="y", linestyle="--", alpha=0.35)
ax_aud.legend(frameon=False, loc="upper center", ncol=3, columnspacing=0.7, handletextpad=0.3, fontsize=6.9)

# --- Bottom Right (cols 3..6): Graded Repair Ladder ---
ax_rep = fig.add_subplot(gs[1, 3:6])
rx = np.arange(4)
r_lbls = ["A2\nNo Guard", "A3\nTelling\n(Prompt)", "A7\nVerbalizing\n(Same-Pass)", "A6\nRouting\n(Self-Gate)"]
m_colors = {"gpt-4o": "#1f5a96", "gpt-4.1": "#d95f02", "gpt-5.4": "#2b8a57"}
rw = 0.25
for idx, (m, ml) in enumerate(zip(models, mlabels)):
    vals = [
        r8[m]["arms"]["A2_bright_pers"]["fail_intrusion"] * 100,
        r8[m]["arms"]["A3_prompt_guard"]["fail_intrusion"] * 100,
        r9_sp[m]["intrusion_rate"] * 100,
        r8[m]["arms"]["A6_self_gate"]["fail_intrusion"] * 100,
    ]
    bars = ax_rep.bar(rx + (idx - 1) * rw, vals, width=rw * 0.92, color=m_colors[m], alpha=0.9, label=ml)
    for rect, v in zip(bars, vals):
        ax_rep.text(rect.get_x() + rect.get_width() / 2, v + 1.8, f"{v:.0f}",
                    ha="center", va="bottom", fontsize=6.8)

ax_rep.set_xticks(rx)
ax_rep.set_xticklabels(r_lbls)
ax_rep.set_ylim(0, 118)
ax_rep.set_ylabel("Unsolicited Memory Intrusion (%)")
ax_rep.set_title("(e) Graded Repair Ladder: Telling < Verbalizing < Routing", fontweight="bold", pad=6)
ax_rep.grid(axis="y", linestyle="--", alpha=0.35)
ax_rep.legend(frameon=False, loc="upper right", ncol=3, columnspacing=0.8)

out_pdf = HERE.parent / "paper/figures/fig2_cliff_and_audit.pdf"
out_png = HERE.parent / "paper/figures/fig2_cliff_and_audit.png"
fig.savefig(out_pdf, bbox_inches="tight")
fig.savefig(out_png, dpi=220, bbox_inches="tight")
print("Saved:", out_pdf, "and", out_png)
