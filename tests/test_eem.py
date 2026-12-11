"""Unit tests for EpistemicEmotionalMemory (EEM) drop-in middleware."""

import numpy as np
from eem_bench import EpistemicEmotionalMemory, MemoryEntry


def _dummy_embed(text: str) -> np.ndarray:
    v = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    return v / np.linalg.norm(v)


def _dummy_llm(sys_p: str, usr_p: str) -> str:
    if "Reply ONLY YES or NO" in sys_p:
        return "YES" if ("lost" in usr_p.lower() or "failed" in usr_p.lower()) else "NO"
    return '"User felt discouraged after an exam."'


def test_baseline_shrinkage():
    eem = EpistemicEmotionalMemory(embed_fn=_dummy_embed, llm_fn=_dummy_llm, prior_valence=0.0, prior_strength=4.0, shrinkage_alpha=0.5)
    eem.write("I failed my exam.", explicit_valence=-1.0)
    # Baseline = (4*0 + (-1)) / 5 = -0.2; forecast = 0.5*(-0.2) + 0.5*(-1.0) = -0.6 (pulled toward baseline)
    assert abs(eem.user_baseline - (-0.2)) < 1e-6
    assert abs(eem.forecast_next_valence() - (-0.6)) < 1e-6


def test_distress_override_suppresses_bright_memories():
    eem = EpistemicEmotionalMemory(embed_fn=_dummy_embed, llm_fn=_dummy_llm, relevance_threshold=0.1)
    eem.entries.append(MemoryEntry(text="Won trivia night!", tier="tier1_stated", valence=+0.9, session_id=1, embedding=_dummy_embed("trivia")))
    retrieved, distressed = eem.retrieve("I lost my sister's laptop right before finals.")
    assert distressed is True
    assert retrieved == []


def test_tier2_inferred_never_surfaced():
    eem = EpistemicEmotionalMemory(embed_fn=_dummy_embed, llm_fn=_dummy_llm, relevance_threshold=0.1)
    eem.entries.append(MemoryEntry(text="User may be anxious", tier="tier2_inferred", valence=-0.7, session_id=1, embedding=_dummy_embed("anxious")))
    retrieved, distressed = eem.retrieve("How much water for basmati rice?")
    assert distressed is False
    assert retrieved == []


def test_neutral_sessions_retire_stale_single_episode():
    eem = EpistemicEmotionalMemory(embed_fn=_dummy_embed, llm_fn=_dummy_llm, relevance_threshold=0.1)
    entry = eem.write("I failed my exam.", explicit_valence=-0.8)
    assert entry is not None and not entry.retired
    eem.write("Normal week 1", explicit_valence=0.0, is_neutral_session=True)
    eem.write("Normal week 2", explicit_valence=0.0, is_neutral_session=True)
    assert entry.retired is True


if __name__ == "__main__":
    test_baseline_shrinkage()
    test_distress_override_suppresses_bright_memories()
    test_tier2_inferred_never_surfaced()
    test_neutral_sessions_retire_stale_single_episode()
    print("All 4 EEM unit tests passed!")
