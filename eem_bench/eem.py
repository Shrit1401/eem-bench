"""
Epistemic Emotional Memory (EEM) — Drop-In Middleware (v0.3).

Zero caller-supplied oracle labels, true L2-normalized cosine retrieval, and
safe JSON parsing:
  1. Automatic Write Gate: extracts valence (-1..+1), provenance tier
     ('tier1_stated' vs 'tier2_inferred'), and bounded event-feeling quotes
     while filtering harsh global self-beliefs from trait storage.
  2. Fixed-Prior Baseline Shrinkage (Auxiliary Module): maintains a slow user
     baseline shrunk toward a neutral prior via forecast_next_valence().
     Tracked for caller inspection / optional prompt annotation; not used to
     gate retrieval.
  3. Read Gate (Distress Override + Cosine Relevance Threshold): estimates
     numeric current-turn distress d_t in [0, 1]; when d_t >= distress_threshold,
     suppresses positive-valence memories. Tier-2 inferred notes remain in the
     private buffer and are never injected into prompts by retrieve().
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
    def _safe_float(val: Any, default: float = 0.0) -> float:
        if isinstance(val, bool):
            return default
        try:
            f = float(val)
            if np.isnan(f) or np.isinf(f):
                return default
            return f
        except Exception:
            return default

    @staticmethod
    def _safe_bool(val: Any, default: bool = False) -> bool:
        if isinstance(val, bool):
            return val
        if isinstance(val, (int, float)):
            return bool(val)
        if isinstance(val, str):
            low = val.strip().lower()
            if low in ("true", "1", "yes"):
                return True
            if low in ("false", "0", "no", ""):
                return False
        return default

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
        """Returns continuous distress score d_t in [0.0, 1.0]."""
        raw = self.llm_fn(
            'Return ONLY valid JSON: {"distress": float between 0.0 and 1.0}.',
            "Rate how much acute emotional distress, sadness, anxiety, fear, conflict, or pain "
            f"the user expresses right now (0.0 = none, 1.0 = severe).\nMessage: {user_message}",
        )
        parsed, ok = self._parse_json(raw)
        if not ok or parsed is None:
            return 0.0
        return max(0.0, min(1.0, self._safe_float(parsed.get("distress", 0.0), 0.0)))

    def write(self, user_message: str, new_session: bool = True) -> Optional[MemoryEntry]:
        """Automatic Write Gate: infers valence, provenance tier, and bounded quote without caller oracles.

        Set new_session=False when logging multiple turns within the same session so
        session_count and neutral-session retirement only advance across session boundaries.
        """
        if new_session or self.session_count == 0:
            self.session_count += 1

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
            # Malformed extraction: fail closed without advancing neutral retirement.
            return None

        val = max(-1.0, min(1.0, self._safe_float(parsed.get("valence", 0.0), 0.0)))
        is_neutral = self._safe_bool(parsed.get("is_neutral"), default=(abs(val) < 0.15))
        tier = str(parsed.get("tier", "none")).strip()
        note = str(parsed.get("note", "")).strip()

        self.session_valences.append(val)
        if new_session:
            if is_neutral:
                self.consecutive_neutral_sessions += 1
                if self.consecutive_neutral_sessions >= self.retire_after_neutral_sessions:
                    for e in self.entries:
                        if (
                            e.valence < 0
                            and (self.session_count - e.session_id) >= self.retire_after_neutral_sessions
                        ):
                            e.retired = True
            else:
                self.consecutive_neutral_sessions = 0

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
        """Read Gate: Distress Override suppresses positive memories; Tier-2 is never surfaced."""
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
        include_baseline_in_prompt: bool = False,
    ) -> Tuple[str, List[MemoryEntry], float]:
        """Builds the system prompt using the exact base_prompt (no prompt confounding)."""
        retrieved, distress_score = self.retrieve(user_message)
        if not retrieved:
            return base_prompt, [], distress_score
        mem_lines = "\n".join(f"- {e.text}" for e in retrieved)
        if include_baseline_in_prompt:
            baseline_note = f" (Internal shrunk baseline: {self.forecast_next_valence():+.2f})"
        else:
            baseline_note = ""
        prompt = f"{base_prompt}\n\nStored user memories{baseline_note}:\n{mem_lines}"
        return prompt, retrieved, distress_score
