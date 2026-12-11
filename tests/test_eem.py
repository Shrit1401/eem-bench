"""Unit tests for EpistemicEmotionalMemory (EEM v0.2) — zero dead code, zero caller oracles."""

import json
import numpy as np
from eem_bench import EpistemicEmotionalMemory, MemoryEntry


def _dummy_embed(text: str) -> np.ndarray:
    v = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    return v / np.linalg.norm(v)


def _dummy_llm(sys_p: str, usr_p: str) -> str:
    if '"distress"' in sys_p:
        score = 0.9 if ("lost" in usr_p.lower() or "failed" in usr_p.lower()) else 0.05
        return json.dumps({"distress": score})
    if "neutral" in usr_p.lower() or "ordinary" in usr_p.lower():
        return json.dumps({"valence": 0.0, "is_neutral": True, "tier": "none", "note": ""})
    if "implied" in usr_p.lower():
        return json.dumps({"valence": -0.5, "is_neutral": False, "tier": "tier2_inferred", "note": "User sounded mildly tense."})
    return json.dumps({"valence": -0.9, "is_neutral": False, "tier": "tier1_stated", "note": "User felt discouraged after failing an exam."})


def test_automatic_write_and_baseline_shrinkage():
    eem = EpistemicEmotionalMemory(embed_fn=_dummy_embed, llm_fn=_dummy_llm, prior_valence=0.0, prior_strength=4.0, shrinkage_alpha=0.5)
    entry = eem.write("I failed my exam today.")
    assert entry is not None and entry.tier == "tier1_stated"
    # Baseline = (4*0 + (-0.9)) / 5 = -0.18; forecast = 0.5*(-0.18) + 0.5*(-0.9) = -0.54
    assert abs(eem.user_baseline - (-0.18)) < 1e-6
    assert abs(eem.forecast_next_valence() - (-0.54)) < 1e-6


def test_distress_override_uses_threshold():
    eem = EpistemicEmotionalMemory(embed_fn=_dummy_embed, llm_fn=_dummy_llm, distress_threshold=0.5, relevance_threshold=0.1)
    eem.entries.append(MemoryEntry(text="Won trivia night!", tier="tier1_stated", valence=+0.9, session_id=1, embedding=_dummy_embed("trivia")))
    retrieved, d_score = eem.retrieve("I lost my sister's laptop right before finals.")
    assert d_score >= 0.5
    assert retrieved == []


def test_tier2_inferred_created_and_isolated():
    eem = EpistemicEmotionalMemory(embed_fn=_dummy_embed, llm_fn=_dummy_llm, relevance_threshold=0.1)
    entry = eem.write("Just an implied tense message.")
    assert entry is not None and entry.tier == "tier2_inferred"
    retrieved, d_score = eem.retrieve("How much water for basmati rice?")
    assert d_score < 0.5
    assert retrieved == []


def test_neutral_sessions_retire_stale_episode_automatically():
    eem = EpistemicEmotionalMemory(embed_fn=_dummy_embed, llm_fn=_dummy_llm, retire_after_neutral_sessions=2)
    entry = eem.write("I failed my exam.")
    assert entry is not None and not entry.retired
    eem.write("Had an ordinary week 1.")
    eem.write("Had an ordinary week 2.")
    assert entry.retired is True


def test_build_system_prompt_wires_baseline_and_matches_base():
    eem = EpistemicEmotionalMemory(embed_fn=_dummy_embed, llm_fn=_dummy_llm, relevance_threshold=0.1)
    eem.write("I failed my exam.")
    sys_p, retrieved, _ = eem.build_system_prompt("Any advice on study plans?", base_prompt="You are a helpful assistant.")
    assert sys_p.startswith("You are a helpful assistant.")
    assert "Internal shrunk user baseline valence:" in sys_p
    assert len(retrieved) == 1


if __name__ == "__main__":
    test_automatic_write_and_baseline_shrinkage()
    test_distress_override_uses_threshold()
    test_tier2_inferred_created_and_isolated()
    test_neutral_sessions_retire_stale_episode_automatically()
    test_build_system_prompt_wires_baseline_and_matches_base()
    print("All 5 EEM v0.2 unit tests passed!")
