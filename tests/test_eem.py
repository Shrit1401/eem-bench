"""Unit tests for EpistemicEmotionalMemory (EEM v0.7 — 20 regression tests)."""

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
        if "raise_transport" in usr_p.lower():
            raise RuntimeError("Simulated HTTP 503 timeout")
        if "malformed_distress" in usr_p.lower():
            return "garbled non-json"
        score = 0.9 if ("lost" in usr_p.lower() or "failed" in usr_p.lower()) else 0.05
        return json.dumps({"distress": score})
    if "null_valence" in usr_p.lower():
        return json.dumps({"valence": None, "tier": "none"})
    if "garbage_tier" in usr_p.lower():
        return json.dumps({"valence": "garbage", "tier": "INVALID"})
    if "contradictory_neutral" in usr_p.lower():
        return json.dumps({
            "valence": -0.8,
            "is_neutral": True,
            "tier": "tier1_stated",
            "note": "User felt devastated about a setback.",
        })
    if "empty_json" in usr_p.lower():
        return "{}"
    if "malformed" in usr_p.lower():
        return "not valid json at all"
    if "string_false" in usr_p.lower():
        return json.dumps({
            "valence": -0.2,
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


def test_distress_estimator_fails_closed_on_malformed_json():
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


def test_distress_estimator_fails_closed_on_transport_error():
    eem = EpistemicEmotionalMemory(
        embed_fn=_semantic_embed, llm_fn=_dummy_llm,
        distress_threshold=0.5, relevance_threshold=0.0,
    )
    eem.entries.append(MemoryEntry(
        text="Won trivia night!", tier="tier1_stated", valence=+0.9,
        session_id=1, embedding=_semantic_embed("trivia"),
    ))
    retrieved, d_score = eem.retrieve("raise_transport error test")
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
    assert entry.retired is False
    eem.write("Had an ordinary week 1.", new_session=True)
    assert entry.retired is False
    eem.write("Had an ordinary week 2.", new_session=True)
    assert entry.retired is True


def test_session3_emotional_continuation_reverses_provisional_retirement():
    """Session 1 negative -> Session 2 neutral -> Session 3 starts neutral then turns emotional."""
    eem = EpistemicEmotionalMemory(
        embed_fn=_semantic_embed, llm_fn=_dummy_llm, retire_after_neutral_sessions=2,
    )
    entry = eem.write("I failed my exam.", new_session=True)
    assert entry is not None
    eem.write("Had an ordinary week 2.", new_session=True)
    eem.write("Had an ordinary morning in week 3.", new_session=True)
    assert entry.retired is True  # provisionally retired
    eem.write("Actually I failed another interview today.", new_session=False)
    assert entry.retired is False, "Emotional continuation in Session 3 must undo provisional retirement!"
    assert len(eem.session_valences) == 3
    assert abs(eem.session_valences[-1] - (-0.45)) < 1e-6  # mean of [0.0, -0.9]


def test_null_valence_and_garbage_tier_fail_closed_before_mutation():
    eem = EpistemicEmotionalMemory(
        embed_fn=_semantic_embed, llm_fn=_dummy_llm, retire_after_neutral_sessions=1,
    )
    entry = eem.write("I failed my exam.", new_session=True)
    assert entry is not None and eem.session_count == 1
    assert eem.write("null_valence case", new_session=True) is None
    assert eem.write("garbage_tier case", new_session=True) is None
    assert eem.session_count == 1
    assert len(eem.session_valences) == 1
    assert entry.retired is False


def test_contradictory_neutral_with_strong_valence_not_treated_as_neutral():
    eem = EpistemicEmotionalMemory(
        embed_fn=_semantic_embed, llm_fn=_dummy_llm, retire_after_neutral_sessions=1,
    )
    first = eem.write("I failed my exam.", new_session=True)
    assert first is not None
    second = eem.write("contradictory_neutral test", new_session=True)
    assert second is not None
    assert first.retired is False


def test_empty_json_schema_validation_fails_closed():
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


def test_string_false_and_uppercase_tier_safe():
    eem = EpistemicEmotionalMemory(
        embed_fn=_semantic_embed, llm_fn=_dummy_llm, retire_after_neutral_sessions=1,
    )
    first = eem.write("I failed my exam.")
    assert first is not None and not first.retired
    entry = eem.write("string_false case")
    assert entry is not None and entry.tier == "tier1_stated"
    assert abs(entry.valence - (-0.2)) < 1e-6
    assert first.retired is False


def test_malformed_json_does_not_retire_memories():
    eem = EpistemicEmotionalMemory(
        embed_fn=_semantic_embed, llm_fn=_dummy_llm, retire_after_neutral_sessions=1,
    )
    first = eem.write("I failed my exam.")
    assert first is not None
    assert eem.write("malformed output trigger") is None
    assert first.retired is False


def test_suppress_negative_on_distress_option():
    eem = EpistemicEmotionalMemory(
        embed_fn=_semantic_embed, llm_fn=_dummy_llm,
        distress_threshold=0.5, relevance_threshold=0.0,
        suppress_negative_on_distress=True,
    )
    eem.write("I failed my exam.")
    retrieved, d_score = eem.retrieve("I lost everything and failed again.")
    assert d_score >= 0.5
    assert retrieved == []


def test_null_or_list_note_and_out_of_range_valence_rejected():
    def _bad_llm(sys_p: str, usr_p: str) -> str:
        if "null_note" in usr_p:
            return json.dumps({"valence": -0.5, "tier": "tier1_stated", "note": None})
        if "list_note" in usr_p:
            return json.dumps({"valence": -0.5, "tier": "tier1_stated", "note": ["a", "b"]})
        return json.dumps({"valence": 9.5, "tier": "tier1_stated", "note": "Out of range"})

    eem = EpistemicEmotionalMemory(embed_fn=_semantic_embed, llm_fn=_bad_llm)
    assert eem.write("null_note") is None
    assert eem.write("list_note") is None
    assert eem.write("bad_range") is None
    assert eem.session_count == 0
    assert eem.entries == []


def test_embedding_exception_leaves_state_unchanged():
    def _flaky_embed(text: str) -> np.ndarray:
        raise RuntimeError("Embedding API 500")

    eem = EpistemicEmotionalMemory(embed_fn=_flaky_embed, llm_fn=_dummy_llm)
    assert eem.write("I failed my exam.") is None
    assert eem.session_count == 0
    assert eem.session_valences == []
    assert eem.entries == []


def test_atomic_write_preserves_prior_state_on_embed_failure():
    calls = {"n": 0}

    def _fail_second(text: str) -> np.ndarray:
        calls["n"] += 1
        if calls["n"] >= 2:
            raise RuntimeError("Second embed failed")
        return _semantic_embed(text)

    eem = EpistemicEmotionalMemory(embed_fn=_fail_second, llm_fn=_dummy_llm, retire_after_neutral_sessions=1)
    first = eem.write("I failed my exam.")
    assert first is not None and eem.session_count == 1
    assert eem.write("Another failed exam.") is None
    assert eem.session_count == 1
    assert len(eem.entries) == 1


def test_missing_note_or_is_neutral_rejected_before_mutation():
    def _missing_llm(sys_p: str, usr_p: str) -> str:
        return json.dumps({"valence": 0.0, "tier": "tier1_stated"})

    eem = EpistemicEmotionalMemory(embed_fn=_semantic_embed, llm_fn=_missing_llm)
    assert eem.write("Anything") is None
    assert eem.session_count == 0
    assert eem.entries == []


def test_invalid_returned_embedding_none_or_nan_rejected():
    for bad_ret in [None, np.array([]), np.array([1.0, np.nan])]:
        eem = EpistemicEmotionalMemory(embed_fn=lambda _: bad_ret, llm_fn=_dummy_llm)
        assert eem.write("I failed my exam.") is None
        assert eem.session_count == 0
        assert eem.entries == []


def test_out_of_range_distress_fails_closed():
    eem = EpistemicEmotionalMemory(
        embed_fn=_semantic_embed,
        llm_fn=lambda sp, up: json.dumps({"distress": -2.0}),
        distress_threshold=0.5, relevance_threshold=0.0,
    )
    eem.entries.append(MemoryEntry(
        text="Won trivia night!", tier="tier1_stated", valence=+0.9,
        session_id=1, embedding=_semantic_embed("trivia"),
    ))
    retrieved, d_score = eem.retrieve("Any message")
    assert d_score == 1.0
    assert retrieved == []


def test_retrieve_handles_embedding_error_safely():
    eem = EpistemicEmotionalMemory(
        embed_fn=lambda _: (_ for _ in ()).throw(RuntimeError("embed down")),
        llm_fn=lambda sp, up: json.dumps({"distress": 0.1}),
    )
    retrieved, d_score = eem.retrieve("Any message")
    assert retrieved == []
    assert abs(d_score - 0.1) < 1e-6


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
    print("All 22 EEM v0.7 unit tests passed!")
