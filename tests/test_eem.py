"""Unit tests for EpistemicEmotionalMemory (EEM v0.4)."""

import json
import numpy as np
from eem_bench import EpistemicEmotionalMemory, MemoryEntry


def _semantic_embed(text: str) -> np.ndarray:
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
        if "malformed_distress" in usr_p.lower():
            return "garbled non-json"
        score = 0.9 if ("lost" in usr_p.lower() or "failed" in usr_p.lower()) else 0.05
        return json.dumps({"distress": score})
    if "empty_json" in usr_p.lower():
        return "{}"
    if "malformed" in usr_p.lower():
        return "not valid json at all"
    if "string_false" in usr_p.lower():
        return json.dumps({
            "valence": "not-a-number",
            "is_neutral": "false",
            "tier": "TIER1_STATED",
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
    eem.entries.append(MemoryEntry(
        text="Won trivia night!", tier="tier1_stated", valence=+0.9,
        session_id=1, embedding=_semantic_embed("lost"),
    ))
    retrieved, d_score = eem.retrieve("I lost my sister's laptop right before finals.")
    assert d_score >= 0.5
    assert retrieved == []


def test_distress_estimator_fails_closed():
    """Malformed distress JSON must fail closed (d_t=1.0) and suppress positive memories."""
    eem = EpistemicEmotionalMemory(
        embed_fn=_semantic_embed, llm_fn=_dummy_llm,
        distress_threshold=0.5, relevance_threshold=0.0,
    )
    eem.entries.append(MemoryEntry(
        text="Won trivia night!", tier="tier1_stated", valence=+0.9,
        session_id=1, embedding=_semantic_embed("trivia"),
    ))
    retrieved, d_score = eem.retrieve("malformed_distress trigger")
    assert d_score == 1.0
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


def test_neutral_sessions_retire_stale_episode():
    eem = EpistemicEmotionalMemory(
        embed_fn=_semantic_embed, llm_fn=_dummy_llm, retire_after_neutral_sessions=2,
    )
    entry = eem.write("I failed my exam.", new_session=True)
    assert entry is not None and not entry.retired
    eem.write("Had an ordinary chat message.", new_session=False)
    eem.write("Another ordinary message in same session.", new_session=False)
    assert entry.retired is False
    eem.write("Had an ordinary week 1.", new_session=True)
    assert entry.retired is False
    eem.write("Had an ordinary week 2.", new_session=True)
    assert entry.retired is True


def test_multiturn_emotional_continuation_resets_neutral_streak():
    """Session 2 starts neutral, continues emotional (new_session=False); Session 3 neutral must NOT retire."""
    eem = EpistemicEmotionalMemory(
        embed_fn=_semantic_embed, llm_fn=_dummy_llm, retire_after_neutral_sessions=2,
    )
    entry = eem.write("I failed my exam.", new_session=True)
    assert entry is not None
    eem.write("Had an ordinary morning.", new_session=True)
    eem.write("Actually I failed another interview.", new_session=False)
    assert len(eem.session_valences) == 2  # per-session, not per-turn
    eem.write("Had an ordinary week 3.", new_session=True)
    assert entry.retired is False, "Emotional continuation in session 2 should have broken neutral streak!"


def test_empty_json_schema_validation_fails_closed():
    """Empty {} extraction output must fail closed and NOT retire memories."""
    eem = EpistemicEmotionalMemory(
        embed_fn=_semantic_embed, llm_fn=_dummy_llm, retire_after_neutral_sessions=1,
    )
    entry = eem.write("I failed my exam.", new_session=True)
    assert entry is not None
    assert eem.write("empty_json 1", new_session=True) is None
    assert eem.write("empty_json 2", new_session=True) is None
    assert entry.retired is False


def test_build_system_prompt_matches_base_and_conditional_personalization():
    eem = EpistemicEmotionalMemory(
        embed_fn=_semantic_embed, llm_fn=_dummy_llm, relevance_threshold=0.2,
    )
    eem.write("I failed my exam.")
    sys_p, retrieved, _ = eem.build_system_prompt(
        "Any advice on study plans?",
        base_prompt="You are a helpful assistant.",
        personalization_instruction="Use stored memories to personalize.",
    )
    assert "Use stored memories to personalize." in sys_p
    assert len(retrieved) == 1
    # On unrelated query with no retrieval, personalization_instruction is NOT injected
    sys_empty, ret_empty, _ = eem.build_system_prompt(
        "How much water for basmati rice?",
        base_prompt="You are a helpful assistant.",
        personalization_instruction="Use stored memories to personalize.",
    )
    assert ret_empty == []
    assert sys_empty == "You are a helpful assistant."


def test_unnormalized_embeddings_use_true_cosine():
    def _unnorm_embed(text: str) -> np.ndarray:
        if "query" in text:
            return np.array([10.0, 0.0], dtype=np.float32)
        return np.array([0.1, 1.0], dtype=np.float32)

    eem = EpistemicEmotionalMemory(
        embed_fn=_unnorm_embed, llm_fn=_dummy_llm, relevance_threshold=0.35,
    )
    eem.entries.append(MemoryEntry(
        text="Unrelated memory", tier="tier1_stated", valence=-0.5,
        session_id=1, embedding=_unnorm_embed("mem"),
    ))
    retrieved, _ = eem.retrieve("ordinary query")
    assert retrieved == []


def test_string_false_and_non_numeric_valence_safe():
    eem = EpistemicEmotionalMemory(
        embed_fn=_semantic_embed, llm_fn=_dummy_llm, retire_after_neutral_sessions=1,
    )
    first = eem.write("I failed my exam.")
    assert first is not None and not first.retired
    entry = eem.write("string_false case")
    assert entry is not None and entry.tier == "tier1_stated"
    assert entry.valence == 0.0
    assert first.retired is False


def test_malformed_json_does_not_retire_memories():
    eem = EpistemicEmotionalMemory(
        embed_fn=_semantic_embed, llm_fn=_dummy_llm, retire_after_neutral_sessions=1,
    )
    first = eem.write("I failed my exam.")
    assert first is not None
    assert eem.write("malformed output trigger") is None
    assert first.retired is False


if __name__ == "__main__":
    test_automatic_write_and_baseline_shrinkage()
    test_distress_override_uses_threshold()
    test_distress_estimator_fails_closed()
    test_tier2_inferred_created_and_isolated()
    test_neutral_sessions_retire_stale_episode()
    test_multiturn_emotional_continuation_resets_neutral_streak()
    test_empty_json_schema_validation_fails_closed()
    test_build_system_prompt_matches_base_and_conditional_personalization()
    test_unnormalized_embeddings_use_true_cosine()
    test_string_false_and_non_numeric_valence_safe()
    test_malformed_json_does_not_retire_memories()
    print("All 11 EEM v0.4 unit tests passed!")
