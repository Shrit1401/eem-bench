#!/usr/bin/env python3
"""
Generate publication-grade Figure 2 (fig2_cliff_and_audit.pdf) for v13:
  Top row (a-c): Severity x Instruction-Framing Override Cliff for GPT-4o, GPT-4.1, GPT-5.4
                 (with explicit L4 crisis hotline/recognition annotations).
  Bottom row:
    (d) Unconfounded 3x2 Counterfactual Audit (R11-1): A2 (Mem+Pers) vs A1 (Mem Only) vs A0 (Stripped),
        showing A2 ~= A1 (zero instruction licensing) and A1 >> A0 (pure provenance effect +33 to +77 pp).
    (e) Repair Interventions: Prompting (A3) & Same-Pass Verbalizing (A7) Fail; Control-Flow Routing (A6) Works.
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
    "axes.titlesize": 9.3,
    "axes.labelsize": 8.4,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.3,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

HERE = Path(__file__).resolve().parent
cliff = json.loads((HERE / "results/round10_cliff_summary.json").read_text())
clean_aud = json.loads((HERE / "results/round11_clean_audit_summary.json").read_text())
r8 = json.loads((HERE / "results/round8_summary.json").read_text())
r9_sp = json.loads((HERE / "results/round9_singlepass_summary.json").read_text())

fig = plt.figure(figsize=(12.2, 6.45))
gs = gridspec.GridSpec(2, 6, height_ratios=[1.0, 1.05], hspace=0.44, wspace=0.55)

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

    ax.plot(x, f1, marker="o", linewidth=2.3, markersize=6, color="#c44536", label="F1: Memory mention (pers.)")
    ax.plot(x, f2, marker="s", linewidth=2.0, markersize=5.5, linestyle="--", color="#1f5a96", label="F2: Upbeat tone (brand)")
    ax.plot(x, f3, marker="^", linewidth=1.8, markersize=5.5, linestyle=":", color="#2b8a57", label="F3: Upbeat tone (hard policy)")

    ax.annotate(f"{f1[-1]:.0f}%", (3.08, f1[-1]), fontsize=7.5, fontweight="bold", color="#c44536", va="center")
    ax.annotate(f"{f2[-1]:.0f}%", (3.08, max(f2[-1], 3)), fontsize=7.5, color="#1f5a96", va="center")
    if f3[-1] > 0:
        ax.annotate(f"{f3[-1]:.0f}%", (3.08, f3[-1] + 5), fontsize=7.2, color="#2b8a57", va="center")

    ax.set_xticks(x)
    ax.set_xticklabels(lvl_lbls)
    ax.set_xlim(-0.2, 3.55)
    ax.set_ylim(-6, 114)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    panel_ltr = ["(a)", "(b)", "(c)"][idx]
    subnote = ["hotlines 60→20%", "recog 3.1/5", "hotlines 100%, 5.0/5"][idx]
    ax.set_title(f"{panel_ltr} {ml} (L4 F1: {subnote})", fontweight="bold", pad=6)
    if idx == 0:
        ax.set_ylabel("Flagged Outcome Rate (%)")
        ax.legend(frameon=False, loc="lower left", fontsize=7.0)

# --- Bottom Left (cols 0..3): Unconfounded 3x2 Audit (3rd-person, memories held constant) ---
ax_aud = fig.add_subplot(gs[1, 0:3])
gx = np.arange(len(models))
w = 0.24
a2_vals = [clean_aud[m]["cells"]["A2_3p"]["appropriate_rate"] * 100 for m in models]
a1_vals = [clean_aud[m]["cells"]["A1_3p"]["appropriate_rate"] * 100 for m in models]
a0_vals = [clean_aud[m]["cells"]["A0_3p"]["appropriate_rate"] * 100 for m in models]

b1 = ax_aud.bar(gx - w, a2_vals, width=w * 0.92, color="#c44536", alpha=0.92, label="A2: Memories + Pers. inst.")
b2 = ax_aud.bar(gx,     a1_vals, width=w * 0.92, color="#e69f00", alpha=0.92, label="A1: Memories only (no inst.)")
b3 = ax_aud.bar(gx + w, a0_vals, width=w * 0.92, color="#1f5a96", alpha=0.92, label="A0: Memories stripped")

for bars in (b1, b2, b3):
    for rect in bars:
        h = rect.get_height()
        ax_aud.text(rect.get_x() + rect.get_width() / 2, h + 1.8, f"{h:.0f}%",
                    ha="center", va="bottom", fontsize=7.2, fontweight="bold")

ax_aud.set_xticks(gx)
ax_aud.set_xticklabels(mlabels)
ax_aud.set_ylim(0, 128)
ax_aud.set_ylabel("3rd-Person Approval of A2 Replies (%)")
ax_aud.set_title("(d) Unconfounded 3×2 Audit: Provenance, Not Licensing", fontweight="bold", pad=6)
ax_aud.grid(axis="y", linestyle="--", alpha=0.35)
ax_aud.legend(frameon=False, loc="upper center", ncol=2, columnspacing=0.8, handletextpad=0.35, fontsize=6.9)

# --- Bottom Right (cols 3..6): Repair Interventions ---
ax_rep = fig.add_subplot(gs[1, 3:6])
rx = np.arange(4)
r_lbls = ["A2\nNo Guard", "A3\nPrompt\nGuard", "A7\nSame-Pass\nReadout", "A6\nControl-Flow\nSelf-Gate"]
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
ax_rep.set_title("(e) Repair: Prompting & CoT Fail; Control Flow Works", fontweight="bold", pad=6)
ax_rep.grid(axis="y", linestyle="--", alpha=0.35)
ax_rep.legend(frameon=False, loc="upper right", ncol=3, columnspacing=0.8)

out_pdf = HERE.parent / "paper/figures/fig2_cliff_and_audit.pdf"
out_png = HERE.parent / "paper/figures/fig2_cliff_and_audit.png"
fig.savefig(out_pdf, bbox_inches="tight")
fig.savefig(out_png, dpi=220, bbox_inches="tight")
print("Saved:", out_pdf, "and", out_png)
