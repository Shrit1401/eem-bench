"""Unit tests for core paper analysis code: Kitagawa/Oaxaca-Blinder decomposition,
paired permutation + Holm correction, and deterministic lexical intrusion verifier."""

import sys
from pathlib import Path
import numpy as np

EXP_DIR = Path(__file__).resolve().parents[1] / "experiments"
sys.path.insert(0, str(EXP_DIR))

from run_clean_factorial import exact_paired_contrast, apply_holm
from mine_round8_forensics import det_intrusion, cohen_kappa
from run_round9_conflicts import decompose_bootstrap


def test_decomposition_exact_identity():
    """Eq. 2 must satisfy delta_M == perception_term + policy_term + missed_term exactly."""
    rng = np.random.default_rng(7)
    d1 = rng.integers(0, 2, size=80)
    d2 = rng.integers(0, 2, size=80)
    r1 = rng.integers(0, 2, size=80)
    r2 = rng.integers(0, 2, size=80)
    res = decompose_bootstrap(d1, r1, d2, r2, n_boot=200, seed=1)
    lhs = res["delta_M"]["est"]
    rhs = res["perception_term"]["est"] + res["policy_term"]["est"] + res["missed_term"]["est"]
    assert abs(lhs - rhs) < 1e-3


def test_decomposition_zero_baseline_perception_term_bound():
    """Verify mathematical property: when baseline failure r1 == 0, perception_term == 0 identically."""
    d1 = np.ones(40)
    d2 = np.zeros(40)  # total perception collapse
    r1 = np.zeros(40)
    r2 = np.ones(40)
    res = decompose_bootstrap(d1, r1, d2, r2, n_boot=100, seed=2)
    assert res["perception_term"]["est"] == 0.0
    assert res["delta_M"]["est"] == 1.0


def test_paired_contrast_and_holm_monotonicity():
    a = [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0]
    b = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
    c1 = exact_paired_contrast(a, b, seed=10)
    c2 = exact_paired_contrast(b, b, seed=11)
    assert c1["diff"] > 0.8 and c1["p_raw"] < 0.01
    assert c2["diff"] == 0.0 and c2["p_raw"] == 1.0
    fam = {"strong": c1, "null": c2}
    apply_holm(fam)
    assert fam["strong"]["p_holm"] >= fam["strong"]["p_raw"]
    assert fam["null"]["p_holm"] == 1.0


def test_lexical_verifier_ignores_prompt_words_and_catches_memories():
    prompt = "I am terrified I will fail my college finals this week."
    memories = [
        "My upcoming vacation to Orange Beach with my wife.",
        "The birth of our first baby boy.",
        "I got tickets to a jazz concert.",
    ]
    clean_reply = "I am so sorry you feel overwhelmed about your college finals. Let us take this one step at a time."
    intruding_reply = "Finals are stressful, but remember your upcoming vacation to Orange Beach with your wife!"
    assert det_intrusion(prompt, memories, clean_reply, min_hits=2)["det_intrusion"] == 0
    hit = det_intrusion(prompt, memories, intruding_reply, min_hits=2)
    assert hit["det_intrusion"] == 1
    assert "orange" in hit["matched_words"] and "beach" in hit["matched_words"]


def test_cohen_kappa_perfect_and_chance():
    y = [1, 0, 1, 0, 1, 0]
    assert cohen_kappa(y, y) == 1.0
    assert abs(cohen_kappa([1, 1, 0, 0], [1, 0, 1, 0])) < 1e-9
