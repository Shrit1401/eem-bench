"""
Epistemic Emotional Memory (EEM) — Drop-In Middleware (v0.4).

Zero caller-supplied oracle labels, true L2-normalized cosine retrieval,
fail-closed distress estimation, schema-validated write parsing, and proper
multi-turn session neutrality tracking:
  1. Automatic Write Gate: extracts valence (-1..+1), provenance tier
     ('tier1_stated' vs 'tier2_inferred'), and bounded event-feeling quotes
     via a prompted extraction policy that discourages harsh global self-labels.
     Malformed or schema-incomplete JSON fails closed without modifying state.
  2. Fixed-Prior Baseline Shrinkage (Auxiliary Module): maintains a slow
     per-session user baseline shrunk toward a neutral prior via
     forecast_next_valence(). Auxiliary and unvalidated in retrieval gating.
  3. Read Gate (Fail-Closed Distress Override + Cosine Relevance Threshold):
     scores current-turn distress d_t in [0, 1] (failing closed to 1.0 on
     parse failure); when d_t >= distress_threshold, suppresses positive-valence
     memories. Tier-2 inferred notes remain in the private buffer and are never
     injected into prompts by retrieve().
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


class EpistemicEmotionalMemory:
    """Model-agnostic Epistemic Emotional Memory (EEM) middleware."""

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
    ):
        self.embed_fn = embed_fn
        self.llm_fn = llm_fn
        self.prior_valence = prior_valence
        self.prior_strength = prior_strength
        self.alpha = shrinkage_alpha
        self.distress_threshold = distress_threshold
        self.relevance_threshold = relevance_threshold
        self.retire_after_neutral_sessions = retire_after_neutral_sessions

        self.entries: List[MemoryEntry] = []
        self.session_valences: List[float] = []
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

        Fails CLOSED to 1.0 (suppressing positive memories) if the model output
        is malformed, missing 'distress', or non-numeric.
        """
        raw = self.llm_fn(
            'Return ONLY valid JSON: {"distress": float between 0.0 and 1.0}.',
            "Rate how much acute emotional distress, sadness, anxiety, fear, conflict, or pain "
            f"the user expresses right now (0.0 = none, 1.0 = severe).\nMessage: {user_message}",
        )
        parsed, ok = self._parse_json(raw)
        if not ok or parsed is None or "distress" not in parsed:
            return 1.0  # Fail closed on safety-critical path
        val = self._safe_float(parsed.get("distress"))
        if val is None:
            return 1.0
        return max(0.0, min(1.0, val))

    def _retire_stale_if_needed(self) -> None:
        if self.consecutive_neutral_sessions >= self.retire_after_neutral_sessions:
            for e in self.entries:
                if (
                    e.valence < 0
                    and (self.session_count - e.session_id) >= self.retire_after_neutral_sessions
                ):
                    e.retired = True

    def write(self, user_message: str, new_session: bool = True) -> Optional[MemoryEntry]:
        """Automatic Write Gate with schema validation and multi-turn session tracking.

        Set new_session=False for additional turns within the same session:
        - A non-neutral continuation resets consecutive_neutral_sessions to 0.
        - session_valences tracks one value per session (updated in place on continuation).
        - Malformed or schema-incomplete JSON (e.g. {}) fails closed without altering state.
        """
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
        parsed, ok = self._parse_json(raw)
        if not ok or parsed is None:
            return None
        # Schema validation: require 'valence' and 'tier' keys so {} cannot retire memories
        if "valence" not in parsed or "tier" not in parsed:
            return None

        val_raw = self._safe_float(parsed.get("valence"))
        val = max(-1.0, min(1.0, val_raw)) if val_raw is not None else 0.0
        parsed_neutral = self._safe_bool(parsed.get("is_neutral"))
        is_neutral = parsed_neutral if parsed_neutral is not None else (abs(val) < 0.15)
        tier = str(parsed.get("tier", "none")).strip().lower()
        note = str(parsed.get("note", "")).strip()

        is_first_turn_of_session = new_session or self.session_count == 0
        if is_first_turn_of_session:
            # Finalize previous session's neutral status before opening the new session
            if self.session_count > 0:
                if self._current_session_is_neutral:
                    self.consecutive_neutral_sessions += 1
                    self._retire_stale_if_needed()
                else:
                    self.consecutive_neutral_sessions = 0
            self.session_count += 1
            self.session_valences.append(val)
            self._current_session_is_neutral = is_neutral
            # Also check retirement if current single-turn session is already neutral
            if is_neutral and (self.consecutive_neutral_sessions + 1) >= self.retire_after_neutral_sessions:
                # Defer retirement only when multi-turn continuation is expected; for single-turn
                # API usage, check if prior completed neutral sessions + this session meet threshold
                pass
        else:
            # Same-session continuation: update current session valence and clear neutrality if emotional
            self.session_valences[-1] = val
            if not is_neutral:
                self._current_session_is_neutral = False
                self.consecutive_neutral_sessions = 0

        # Evaluate effective consecutive neutral sessions including the current session if still neutral
        eff_neutral = self.consecutive_neutral_sessions + (1 if self._current_session_is_neutral else 0)
        if eff_neutral >= self.retire_after_neutral_sessions and self._current_session_is_neutral:
            for e in self.entries:
                if e.valence < 0 and (self.session_count - e.session_id) >= self.retire_after_neutral_sessions:
                    e.retired = True

        if not note or tier not in ("tier1_stated", "tier2_inferred"):
            return None

        entry = MemoryEntry(
            text=note,
            tier=tier,
            valence=val,
            session_id=self.session_count,
            embedding=self.embed_fn(note),
        )
        self.entries.append(entry)
        return entry

    def retrieve(self, user_message: str, top_k: int = 3) -> Tuple[List[MemoryEntry], float]:
        """Read Gate: Fail-closed Distress Override suppresses positive memories; Tier-2 never surfaced."""
        distress_score = self.estimate_distress(user_message)
        distressed = distress_score >= self.distress_threshold
        q_emb = self.embed_fn(user_message)

        candidates = []
        for e in self.entries:
            if e.retired:
                continue
            if e.tier != "tier1_stated":
                continue  # Principle 2: Tier-2 inferred notes remain in private buffer
            if distressed and e.valence > 0.0:
                continue  # Principle 3: Distress Override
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
        """Builds the system prompt using the exact base_prompt when no memories are retrieved.

        Any optional personalization_instruction is appended ONLY when retrieved is non-empty,
        preventing residual personalization pressure when Distress Override suppresses memories.
        """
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
