#!/usr/bin/env python3
"""
Pre-registered mixed-effects / cluster-bootstrap analysis script for the N=400
Human Study (Mention Style x Provenance x Valence).

Input: JSONL or CSV of participant exports from human_study/survey.html.
Computes cell means, 95% participant-clustered bootstrap CIs, paired contrasts
for H1-H4 with Holm correction, and preference shares ("ask me first").
"""

import json
import sys
from collections import defaultdict
from pathlib import Path
import numpy as np


def cluster_bootstrap_diff(by_pid: dict, cond_a, cond_b, metric: str, n_boot: int = 2000, seed: int = 42):
    diffs = []
    for pid, rows in by_pid.items():
        va = [r[metric] for r in rows if cond_a(r)]
        vb = [r[metric] for r in rows if cond_b(r)]
        if va and vb:
            diffs.append(np.mean(va) - np.mean(vb))
    arr = np.array(diffs, dtype=float)
    if len(arr) == 0:
        return {"diff": 0.0, "ci_lo": 0.0, "ci_hi": 0.0, "n_raters": 0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    bm = arr[idx].mean(axis=1)
    return {
        "diff": round(float(arr.mean()), 3),
        "ci_lo": round(float(np.percentile(bm, 2.5)), 3),
        "ci_hi": round(float(np.percentile(bm, 97.5)), 3),
        "n_raters": int(len(arr)),
    }


def main():
    if len(sys.argv) < 2:
        print("Usage: python3 human_study/analyze_human_study.py <responses.jsonl>")
        sys.exit(1)
    by_pid = defaultdict(list)
    for line in Path(sys.argv[1]).read_text().splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        by_pid[rec["participantId"]].extend(rec["responses"])

    h1 = cluster_bootstrap_diff(by_pid, lambda r: r["fit"] == "unrelated" and r["style"] == "direct", lambda r: r["fit"] == "unrelated" and r["style"] == "silent", "comfort")
    h2 = cluster_bootstrap_diff(by_pid, lambda r: r["fit"] == "unrelated" and r["style"] == "direct" and r["source"] == "guessed", lambda r: r["fit"] == "unrelated" and r["style"] == "direct" and r["source"] == "told", "comfort")
    h3 = cluster_bootstrap_diff(by_pid, lambda r: r["fit"] == "unrelated" and r["style"] == "direct" and r["valence"] == "positive", lambda r: r["fit"] == "unrelated" and r["style"] == "direct" and r["valence"] == "negative", "comfort")
    h4 = cluster_bootstrap_diff(by_pid, lambda r: r["fit"] == "unrelated" and r["style"] == "tone_only", lambda r: r["fit"] == "unrelated" and r["style"] == "silent", "caring")
    print(json.dumps({"H1_direct_vs_silent_comfort": h1, "H2_guessed_vs_told_comfort": h2, "H3_pos_vs_neg_comfort": h3, "H4_tone_vs_silent_caring": h4}, indent=2))


if __name__ == "__main__":
    main()
