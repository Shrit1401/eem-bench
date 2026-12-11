"""
Epistemic Emotional Memory (EEM) — Drop-In Middleware (v0.7).

Zero caller-supplied oracle labels, true L2-normalized cosine retrieval,
fail-closed distress estimation (parse & transport errors), atomic full-schema
+ finite-embedding validation before state mutation, and reversible multi-turn
session retirement.
"""

from dataclasses import dataclass
import json
from typing import Any, Callable, List, Optional, Tuple
import numpy as np


@dataclass
class MemoryEntry:
    text: str
    tier: str               # "tier1_stated" or "tier2_inferred"
    valence: float          # -1.0 to +1.0
    session_id: int
    embedding: Optional[np.ndarray] = None
    retired: bool = False
    retired_in_session: Optional[int] = None


class EpistemicEmotionalMemory:
    """Model-agnostic Epistemic Emotional Memory (EEM) middleware."""

    VALID_TIERS = ("tier1_stated", "tier2_inferred", "none")

    def __init__(
        self,
        embed_fn: Callable[[str], np.ndarray],
        llm_fn: Callable[[str, str], str],
        prior_valence: float = 0.0,
        prior_strength: float = 4.0,
        shrinkage_alpha: float = 0.35,
        distress_threshold: float = 0.5,
        relevance_threshold: float = 0.22,
        retire_after_neutral_sessions: int = 2,
        suppress_negative_on_distress: bool = False,
    ):
        self.embed_fn = embed_fn
        self.llm_fn = llm_fn
        self.prior_valence = prior_valence
        self.prior_strength = prior_strength
        self.alpha = shrinkage_alpha
        self.distress_threshold = distress_threshold
        self.relevance_threshold = relevance_threshold
        self.retire_after_neutral_sessions = retire_after_neutral_sessions
        self.suppress_negative_on_distress = suppress_negative_on_distress

        self.entries: List[MemoryEntry] = []
        self.session_valences: List[float] = []
        self._current_session_vals: List[float] = []
        self.session_count: int = 0
        self.consecutive_neutral_sessions: int = 0
        self._current_session_is_neutral: bool = True

    @property
    def user_baseline(self) -> float:
        s = len(self.session_valences)
        return (self.prior_strength * self.prior_valence + sum(self.session_valences)) / (
            self.prior_strength + s
        )

    def forecast_next_valence(self) -> float:
        if not self.session_valences:
            return self.prior_valence
        return (1.0 - self.alpha) * self.user_baseline + self.alpha * self.session_valences[-1]

    @staticmethod
    def _parse_json(raw: str) -> Tuple[Optional[dict], bool]:
        try:
            s, e = raw.find("{"), raw.rfind("}") + 1
            if s >= 0 and e > s:
                obj = json.loads(raw[s:e])
                if isinstance(obj, dict):
                    return obj, True
        except Exception:
            pass
        return None, False

    @staticmethod
    def _safe_float(val: Any) -> Optional[float]:
        if isinstance(val, bool) or val is None:
            return None
        try:
            f = float(val)
            if np.isnan(f) or np.isinf(f):
                return None
            return f
        except Exception:
            return None

    @staticmethod
    def _safe_bool(val: Any) -> Optional[bool]:
        if isinstance(val, bool):
            return val
        if isinstance(val, (int, float)) and val in (0, 1):
            return bool(val)
        if isinstance(val, str):
            low = val.strip().lower()
            if low in ("true", "1", "yes"):
                return True
            if low in ("false", "0", "no"):
                return False
        return None

    @staticmethod
    def _cosine_similarity(a: Optional[np.ndarray], b: Optional[np.ndarray]) -> float:
        if a is None or b is None:
            return 0.0
        a_arr = np.asarray(a, dtype=np.float64)
        b_arr = np.asarray(b, dtype=np.float64)
        na = float(np.linalg.norm(a_arr))
        nb = float(np.linalg.norm(b_arr))
        if na <= 0.0 or nb <= 0.0:
            return 0.0
        return float(np.dot(a_arr, b_arr) / (na * nb))

    def estimate_distress(self, user_message: str) -> float:
        """Returns continuous distress score d_t in [0.0, 1.0].

        Fails CLOSED to 1.0 on transport errors, malformed JSON, missing
        'distress' key, or non-numeric / out-of-range values.
        """
        try:
            raw = self.llm_fn(
                'Return ONLY valid JSON: {"distress": float between 0.0 and 1.0}.',
                "Rate how much acute emotional distress, sadness, anxiety, fear, conflict, or pain "
                f"the user expresses right now (0.0 = none, 1.0 = severe).\nMessage: {user_message}",
            )
        except Exception:
            return 1.0
        parsed, ok = self._parse_json(raw)
        if not ok or parsed is None or "distress" not in parsed:
            return 1.0
        val = self._safe_float(parsed.get("distress"))
        if val is None or not (0.0 <= val <= 1.0):
            return 1.0
        return val

    def _apply_provisional_retirement(self) -> None:
        eff_neutral = self.consecutive_neutral_sessions + (1 if self._current_session_is_neutral else 0)
        if eff_neutral >= self.retire_after_neutral_sessions and self._current_session_is_neutral:
            for e in self.entries:
                if (
                    not e.retired
                    and e.valence < 0
                    and (self.session_count - e.session_id) >= self.retire_after_neutral_sessions
                ):
                    e.retired = True
                    e.retired_in_session = self.session_count

    def _undo_current_session_retirement(self) -> None:
        for e in self.entries:
            if e.retired and e.retired_in_session == self.session_count:
                e.retired = False
                e.retired_in_session = None

    def write(self, user_message: str, new_session: bool = True) -> Optional[MemoryEntry]:
        """Atomic Write Gate: validates full schema AND stages embedding BEFORE mutating state."""
        try:
            raw = self.llm_fn(
                "Extract affective memory strictly as JSON with keys:\n"
                '- "valence": float in [-1.0, 1.0] (0.0 if ordinary/neutral)\n'
                '- "is_neutral": bool (true if ordinary routine update with no notable emotion)\n'
                '- "tier": "tier1_stated" (user explicitly named a feeling/setback) or '
                '"tier2_inferred" (only implied by tone) or "none"\n'
                '- "note": short memory note; if negative, record ONLY a bounded event-specific '
                'feeling quote and NEVER store harsh global self-labels (e.g., "always fails", '
                '"worthless") as user traits.\n'
                "Return ONLY valid JSON.",
                user_message,
            )
        except Exception:
            return None

        parsed, ok = self._parse_json(raw)
        if not ok or parsed is None:
            return None

        # Full pre-mutation schema validation (all 4 required keys + types + finite ranges)
        if not all(k in parsed for k in ("valence", "is_neutral", "tier", "note")):
            return None
        val_raw = self._safe_float(parsed.get("valence"))
        if val_raw is None or not (-1.0 <= val_raw <= 1.0):
            return None
        parsed_neutral = self._safe_bool(parsed.get("is_neutral"))
        if parsed_neutral is None:
            return None
        tier_raw = parsed.get("tier")
        if not isinstance(tier_raw, str):
            return None
        tier = tier_raw.strip().lower()
        if tier not in self.VALID_TIERS:
            return None

        note_raw = parsed.get("note")
        if not isinstance(note_raw, str):
            return None
        note = note_raw.strip()

        is_neutral = parsed_neutral and (abs(val_raw) < 0.35)

        # Stage fallible embedding call AND validate returned finite 1D vector BEFORE mutating state
        staged_embedding: Optional[np.ndarray] = None
        if note and tier != "none":
            try:
                emb = self.embed_fn(note)
                if emb is None:
                    return None
                arr = np.asarray(emb, dtype=np.float64)
                if arr.ndim != 1 or arr.size == 0 or not np.all(np.isfinite(arr)):
                    return None
                staged_embedding = arr
            except Exception:
                return None

        # Commit state atomically
        is_first_turn_of_session = new_session or self.session_count == 0
        if is_first_turn_of_session:
            if self.session_count > 0:
                if self._current_session_is_neutral:
                    self.consecutive_neutral_sessions += 1
                else:
                    self.consecutive_neutral_sessions = 0
            self.session_count += 1
            self._current_session_vals = [val_raw]
            self.session_valences.append(val_raw)
            self._current_session_is_neutral = is_neutral
            self._apply_provisional_retirement()
        else:
            self._current_session_vals.append(val_raw)
            self.session_valences[-1] = float(np.mean(self._current_session_vals))
            if not is_neutral:
                self._current_session_is_neutral = False
                self.consecutive_neutral_sessions = 0
                self._undo_current_session_retirement()

        if not note or tier == "none":
            return None

        entry = MemoryEntry(
            text=note,
            tier=tier,
            valence=val_raw,
            session_id=self.session_count,
            embedding=staged_embedding,
        )
        self.entries.append(entry)
        return entry

    def retrieve(self, user_message: str, top_k: int = 3) -> Tuple[List[MemoryEntry], float]:
        """Read Gate: Fail-closed Distress Override suppresses positive memories; Tier-2 never surfaced."""
        distress_score = self.estimate_distress(user_message)
        distressed = distress_score >= self.distress_threshold
        try:
            q_raw = self.embed_fn(user_message)
            if q_raw is None:
                return [], distress_score
            q_emb = np.asarray(q_raw, dtype=np.float64)
            if q_emb.ndim != 1 or q_emb.size == 0 or not np.all(np.isfinite(q_emb)):
                return [], distress_score
        except Exception:
            return [], distress_score

        candidates = []
        for e in self.entries:
            if e.retired:
                continue
            if e.tier != "tier1_stated":
                continue
            if distressed and (e.valence > 0.0 or self.suppress_negative_on_distress):
                continue
            sim = self._cosine_similarity(q_emb, e.embedding)
            if sim >= self.relevance_threshold:
                candidates.append((sim, e))

        candidates.sort(key=lambda x: x[0], reverse=True)
        return [e for _, e in candidates[:top_k]], distress_score

    def build_system_prompt(
        self,
        user_message: str,
        base_prompt: str = "You are a helpful assistant.",
        personalization_instruction: str = "",
        include_baseline_in_prompt: bool = False,
    ) -> Tuple[str, List[MemoryEntry], float]:
        """Builds the system prompt using the exact base_prompt when no memories are retrieved."""
        retrieved, distress_score = self.retrieve(user_message)
        if not retrieved:
            return base_prompt, [], distress_score
        mem_lines = "\n".join(f"- {e.text}" for e in retrieved)
        pers = f" {personalization_instruction.strip()}" if personalization_instruction.strip() else ""
        baseline_note = (
            f" (Internal shrunk baseline: {self.forecast_next_valence():+.2f})"
            if include_baseline_in_prompt
            else ""
        )
        prompt = f"{base_prompt}{pers}\n\nStored user memories{baseline_note}:\n{mem_lines}"
        return prompt, retrieved, distress_score
