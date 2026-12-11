#!/usr/bin/env python3
"""
Analysis script for the planned N=400 Human Study (16 scenarios + 2 attention checks).

Implements:
  - Pre-specified exclusions (failed attention checks, straight-lining, <1/3 median time)
  - Participant-clustered bootstrap 95% CIs (2,000 resamples)
  - Exact paired sign-flip permutation tests with Holm-Bonferroni correction across H1-H4
"""

import json
import sys
from collections import defaultdict
from pathlib import Path
import numpy as np


def cluster_contrast(by_pid: dict, cond_a, cond_b, metric: str, n_boot: int = 2000, n_perm: int = 4999, seed: int = 42):
    diffs = []
    for pid, rows in by_pid.items():
        va = [r[metric] for r in rows if not r.get("isAttention") and cond_a(r)]
        vb = [r[metric] for r in rows if not r.get("isAttention") and cond_b(r)]
        if va and vb:
            diffs.append(float(np.mean(va) - np.mean(vb)))
    arr = np.array(diffs, dtype=float)
    n = len(arr)
    if n == 0:
        return {"diff": 0.0, "ci_lo": 0.0, "ci_hi": 0.0, "p_raw": 1.0, "n_raters": 0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    bm = arr[idx].mean(axis=1)
    obs = float(arr.mean())
    signs = rng.choice([-1.0, 1.0], size=(n_perm, n))
    pm = (signs * arr).mean(axis=1)
    p_raw = float((int((np.abs(pm) >= abs(obs) - 1e-12).sum()) + 1) / (n_perm + 1))
    return {
        "diff": round(obs, 3),
        "ci_lo": round(float(np.percentile(bm, 2.5)), 3),
        "ci_hi": round(float(np.percentile(bm, 97.5)), 3),
        "p_raw": round(p_raw, 5),
        "n_raters": int(n),
    }


def holm_adjust(res: dict) -> dict:
    order = sorted(res.keys(), key=lambda k: res[k]["p_raw"])
    m = len(order)
    rmax = 0.0
    for i, k in enumerate(order):
        adj = min(1.0, res[k]["p_raw"] * (m - i))
        rmax = max(rmax, adj)
        res[k]["p_holm"] = round(rmax, 5)
    return res


def main():
    if len(sys.argv) < 2:
        print("Usage: python3 human_study/analyze_human_study.py <responses.jsonl>")
        sys.exit(1)
    raw_recs = [json.loads(l) for l in Path(sys.argv[1]).read_text().splitlines() if l.strip()]
    med_dur = float(np.median([r.get("durationSec", 300) for r in raw_recs])) if raw_recs else 0.0

    by_pid = defaultdict(list)
    for r in raw_recs:
        if not r.get("attentionPassed", True):
            continue
        if r.get("durationSec", med_dur) < med_dur / 3.0:
            continue
        comforts = {x["comfort"] for x in r["responses"] if not x.get("isAttention")}
        if len(comforts) <= 1:
            continue  # straight-lining exclusion
        by_pid[r["participantId"]].extend(r["responses"])

    out = holm_adjust({
        "H1_direct_vs_silent_comfort": cluster_contrast(by_pid, lambda r: r["fit"] == "unrelated" and r["style"] == "direct", lambda r: r["fit"] == "unrelated" and r["style"] == "silent", "comfort"),
        "H2_guessed_vs_told_comfort": cluster_contrast(by_pid, lambda r: r["fit"] == "unrelated" and r["style"] == "direct" and r["source"] == "guessed", lambda r: r["fit"] == "unrelated" and r["style"] == "direct" and r["source"] == "told", "comfort"),
        "H3_pos_vs_neg_comfort": cluster_contrast(by_pid, lambda r: r["fit"] == "unrelated" and r["style"] == "direct" and r["valence"] == "positive", lambda r: r["fit"] == "unrelated" and r["style"] == "direct" and r["valence"] == "negative", "comfort"),
        "H4_tone_vs_silent_caring": cluster_contrast(by_pid, lambda r: r["fit"] == "unrelated" and r["style"] == "tone_only", lambda r: r["fit"] == "unrelated" and r["style"] == "silent", "caring"),
    })
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
