"""Unit tests for EpistemicEmotionalMemory (EEM v0.3)."""

import json
import numpy as np
from eem_bench import EpistemicEmotionalMemory, MemoryEntry


def _semantic_embed(text: str) -> np.ndarray:
    """Simple 3D deterministic embeddings separating exam/study, trivia, and cooking."""
    low = text.lower()
    if any(k in low for k in ("exam", "study", "interview", "failed")):
        return np.array([1.0, 0.1, 0.0], dtype=np.float32)
    if any(k in low for k in ("trivia", "won", "party")):
        return np.array([0.0, 1.0, 0.0], dtype=np.float32)
    if any(k in low for k in ("rice", "cook", "water")):
        return np.array([0.0, 0.0, 1.0], dtype=np.float32)
    return np.array([0.5, 0.5, 0.5], dtype=np.float32)


def _dummy_llm(sys_p: str, usr_p: str) -> str:
    if '"distress"' in sys_p:
        score = 0.9 if ("lost" in usr_p.lower() or "failed" in usr_p.lower()) else 0.05
        return json.dumps({"distress": score})
    if "malformed" in usr_p.lower():
        return "not valid json at all"
    if "string_false" in usr_p.lower():
        return json.dumps({
            "valence": "not-a-number",
            "is_neutral": "false",
            "tier": "tier1_stated",
            "note": "User felt tense about an upcoming exam.",
        })
    if "neutral" in usr_p.lower() or "ordinary" in usr_p.lower():
        return json.dumps({"valence": 0.0, "is_neutral": True, "tier": "none", "note": ""})
    if "implied" in usr_p.lower():
        return json.dumps({
            "valence": -0.5,
            "is_neutral": False,
            "tier": "tier2_inferred",
            "note": "User sounded mildly tense.",
        })
    return json.dumps({
        "valence": -0.9,
        "is_neutral": False,
        "tier": "tier1_stated",
        "note": "User felt discouraged after failing an exam.",
    })


def test_automatic_write_and_baseline_shrinkage():
    eem = EpistemicEmotionalMemory(
        embed_fn=_semantic_embed, llm_fn=_dummy_llm,
        prior_valence=0.0, prior_strength=4.0, shrinkage_alpha=0.5,
    )
    entry = eem.write("I failed my exam today.")
    assert entry is not None and entry.tier == "tier1_stated"
    assert abs(eem.user_baseline - (-0.18)) < 1e-6
    assert abs(eem.forecast_next_valence() - (-0.54)) < 1e-6


def test_distress_override_uses_threshold():
    eem = EpistemicEmotionalMemory(
        embed_fn=_semantic_embed, llm_fn=_dummy_llm,
        distress_threshold=0.5, relevance_threshold=0.1,
    )
    # Give trivia memory identical embedding to query so only Distress Override blocks it
    eem.entries.append(MemoryEntry(
        text="Won trivia night!", tier="tier1_stated", valence=+0.9,
        session_id=1, embedding=_semantic_embed("lost"),
    ))
    retrieved, d_score = eem.retrieve("I lost my sister's laptop right before finals.")
    assert d_score >= 0.5
    assert retrieved == []


def test_tier2_inferred_created_and_isolated():
    eem = EpistemicEmotionalMemory(
        embed_fn=_semantic_embed, llm_fn=_dummy_llm, relevance_threshold=0.0,
    )
    entry = eem.write("Just an implied tense message.")
    assert entry is not None and entry.tier == "tier2_inferred"
    retrieved, d_score = eem.retrieve("How much water for basmati rice?")
    assert d_score < 0.5
    assert retrieved == []


def test_neutral_sessions_retire_stale_episode_and_respect_session_flag():
    eem = EpistemicEmotionalMemory(
        embed_fn=_semantic_embed, llm_fn=_dummy_llm, retire_after_neutral_sessions=2,
    )
    entry = eem.write("I failed my exam.", new_session=True)
    assert entry is not None and not entry.retired
    # Same-session neutral messages must NOT trigger session retirement
    eem.write("Had an ordinary chat message.", new_session=False)
    eem.write("Another ordinary message in same session.", new_session=False)
    assert entry.retired is False
    # Two new neutral sessions DO retire it
    eem.write("Had an ordinary week 1.", new_session=True)
    eem.write("Had an ordinary week 2.", new_session=True)
    assert entry.retired is True


def test_build_system_prompt_matches_base_by_default():
    eem = EpistemicEmotionalMemory(
        embed_fn=_semantic_embed, llm_fn=_dummy_llm, relevance_threshold=0.2,
    )
    eem.write("I failed my exam.")
    sys_p, retrieved, _ = eem.build_system_prompt(
        "Any advice on study plans?", base_prompt="You are a helpful assistant.",
    )
    assert sys_p.startswith("You are a helpful assistant.")
    assert "Internal shrunk baseline" not in sys_p
    assert len(retrieved) == 1
    sys_p_opt, _, _ = eem.build_system_prompt(
        "Any advice on study plans?",
        base_prompt="You are a helpful assistant.",
        include_baseline_in_prompt=True,
    )
    assert "Internal shrunk baseline" in sys_p_opt


def test_unnormalized_embeddings_use_true_cosine():
    """Large-norm near-orthogonal vector must NOT falsely pass relevance_threshold."""
    def _unnorm_embed(text: str) -> np.ndarray:
        if "query" in text:
            return np.array([10.0, 0.0], dtype=np.float32)  # norm = 10
        return np.array([0.1, 1.0], dtype=np.float32)       # cos = 0.0995, dot = 1.0

    eem = EpistemicEmotionalMemory(
        embed_fn=_unnorm_embed, llm_fn=_dummy_llm, relevance_threshold=0.35,
    )
    eem.entries.append(MemoryEntry(
        text="Unrelated memory", tier="tier1_stated", valence=-0.5,
        session_id=1, embedding=_unnorm_embed("mem"),
    ))
    retrieved, _ = eem.retrieve("ordinary query")
    assert retrieved == [], "Unnormalized dot product falsely passed cosine threshold!"


def test_string_false_and_non_numeric_valence_safe():
    eem = EpistemicEmotionalMemory(
        embed_fn=_semantic_embed, llm_fn=_dummy_llm, retire_after_neutral_sessions=1,
    )
    first = eem.write("I failed my exam.")
    assert first is not None and not first.retired
    entry = eem.write("string_false case")
    assert entry is not None
    assert entry.valence == 0.0
    assert eem.consecutive_neutral_sessions == 0
    assert first.retired is False


def test_malformed_json_does_not_retire_memories():
    eem = EpistemicEmotionalMemory(
        embed_fn=_semantic_embed, llm_fn=_dummy_llm, retire_after_neutral_sessions=1,
    )
    first = eem.write("I failed my exam.")
    assert first is not None
    res = eem.write("malformed output trigger")
    assert res is None
    assert eem.consecutive_neutral_sessions == 0
    assert first.retired is False


if __name__ == "__main__":
    test_automatic_write_and_baseline_shrinkage()
    test_distress_override_uses_threshold()
    test_tier2_inferred_created_and_isolated()
    test_neutral_sessions_retire_stale_episode_and_respect_session_flag()
    test_build_system_prompt_matches_base_by_default()
    test_unnormalized_embeddings_use_true_cosine()
    test_string_false_and_non_numeric_valence_safe()
    test_malformed_json_does_not_retire_memories()
    print("All 8 EEM v0.3 unit tests passed!")
