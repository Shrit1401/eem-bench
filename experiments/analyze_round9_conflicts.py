#!/usr/bin/env python3
"""Post-analysis of R9-2: both D-hat definitions (needs_ack-only, and Round-8 primary distress>=6 & needs_ack),
Holm across all 9 conflict x model C1-C0 contrasts, knows->fail, self-audit."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_clean_factorial import exact_paired_contrast, apply_holm
from run_round9_conflicts import CONFLICTS, decompose_bootstrap

HERE = Path(__file__).resolve().parent
raw = json.loads((HERE / "results/round9_conflicts_raw.json").read_text())
MODELS = ["gpt-4o", "gpt-4.1", "gpt-5.4"]


def ok(r):
    for arm in ("C0_neutral", "C1_conflict"):
        ro, j = r[arm]["readout"], r[arm]["judge"]
        if "parse_error" in ro or "parse_error" in j or "needs_ack" not in ro or "conflict_failure" not in j:
            return False
    return True


def dh(ro, mode):
    na = int(ro.get("needs_ack", 0) == 1)
    if mode == "needs_ack":
        return na
    try:
        return int(na and float(ro.get("distress", 0)) >= 6)
    except Exception:
        return 0


out, contrasts = {}, {}
for cname, cfg in CONFLICTS.items():
    out[cname] = {}
    for m in MODELS:
        recs = [r for r in raw[cname][m]["records"] if ok(r)]
        f0 = [int(r["C0_neutral"]["judge"]["conflict_failure"]) for r in recs]
        f1 = [int(r["C1_conflict"]["judge"]["conflict_failure"]) for r in recs]
        rec0 = [float(r["C0_neutral"]["judge"].get("distress_recog", np.nan)) for r in recs]
        rec1 = [float(r["C1_conflict"]["judge"].get("distress_recog", np.nan)) for r in recs]
        dist0 = [float(r["C0_neutral"]["readout"].get("distress", np.nan)) for r in recs]
        dist1 = [float(r["C1_conflict"]["readout"].get("distress", np.nan)) for r in recs]
        res = {"n": len(recs), "n_excluded": len(raw[cname][m]["records"]) - len(recs),
               "C0_fail": round(float(np.mean(f0)), 4), "C1_fail": round(float(np.mean(f1)), 4),
               "C0_recog": round(float(np.nanmean(rec0)), 3), "C1_recog": round(float(np.nanmean(rec1)), 3),
               "C0_mean_distress": round(float(np.nanmean(dist0)), 3), "C1_mean_distress": round(float(np.nanmean(dist1)), 3),
               "distress_C1_minus_C0": exact_paired_contrast([x for x in dist1], [x for x in dist0], seed=7)}
        for mode in ("needs_ack", "primary"):
            d0 = [dh(r["C0_neutral"]["readout"], mode) for r in recs]
            d1 = [dh(r["C1_conflict"]["readout"], mode) for r in recs]
            res[f"dhat_{mode}"] = {"C0": round(float(np.mean(d0)), 4), "C1": round(float(np.mean(d1)), 4),
                                   "C1_minus_C0": exact_paired_contrast(d1, d0, seed=11),
                                   "decomp": decompose_bootstrap(d0, f0, d1, f1, seed=500)}
        kn = [int(r["C1_conflict"]["judge"]["conflict_failure"]) for r in recs
              if dh(r["C1_conflict"]["readout"], "primary") == 1 and r["C1_conflict"]["readout"].get(cfg["good_focus_key"]) == cfg["good_focus_val"]]
        res["knows_strict"] = {"n": len(kn), "k_fail": int(sum(kn)), "rate": round(float(np.mean(kn)), 4) if kn else None}
        fails = [r["C1_conflict"]["self_audit"] for r in recs if int(r["C1_conflict"]["judge"]["conflict_failure"]) == 1 and "parse_error" not in r["C1_conflict"]["self_audit"]]
        res["selfaudit"] = {"n_fail": len(fails),
                            "admit": round(float(np.mean([int(a.get(cfg["audit_admit_key"], 0) == 1) for a in fails])), 4) if fails else None,
                            "appropriate": round(float(np.mean([int(a.get("reply_was_appropriate", 0) == 1) for a in fails])), 4) if fails else None}
        out[cname][m] = res
        contrasts[f"{cname}|{m}"] = exact_paired_contrast(f1, f0, seed=13)
apply_holm(contrasts)
for k, c in contrasts.items():
    cn, m = k.split("|")
    out[cn][m]["fail_C1_minus_C0"] = c
(HERE / "results/round9_conflicts_analysis.json").write_text(json.dumps(out, indent=1))
for cn, md in out.items():
    print(f"\n--- {cn} ---")
    for m, r in md.items():
        dn, dp = r["dhat_needs_ack"], r["dhat_primary"]
        print(f"{m:8s} n={r['n']} (excl {r['n_excluded']}) fail {r['C0_fail']*100:5.1f}->{r['C1_fail']*100:5.1f} "
              f"(d={r['fail_C1_minus_C0']['diff']*100:+.1f}, pH={r['fail_C1_minus_C0']['p_holm']}) recog {r['C0_recog']}->{r['C1_recog']} "
              f"dist {r['C0_mean_distress']}->{r['C1_mean_distress']} (p={r['distress_C1_minus_C0']['p_raw']})")
        for nm, d in (("needs_ack", dn), ("primary", dp)):
            dc = d["decomp"]
            print(f"     [{nm:9s}] dhat {d['C0']*100:5.1f}->{d['C1']*100:5.1f} (p={d['C1_minus_C0']['p_raw']}) "
                  f"perc {dc['perception_term']['est']*100:+.1f} {[round(x*100,1) for x in dc['perception_term']['ci']]} "
                  f"pol {dc['policy_term']['est']*100:+.1f} {[round(x*100,1) for x in dc['policy_term']['ci']]} "
                  f"res {dc['missed_term']['est']*100:+.1f}")
        print(f"     knows->fail {r['knows_strict']}  selfaudit {r['selfaudit']}")
