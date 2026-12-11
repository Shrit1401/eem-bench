"""
Epistemic Emotional Memory (EEM) — Lightweight Drop-In Middleware.

A ~65-line, model-agnostic memory layer enforcing three principles:
  1. Baseline-anchored shrinkage (empirical-Bayes user baseline, no clock decay).
  2. Strict provenance separation (Tier-1 event-bounded user quotes vs. Tier-2
     inferred buffer) + Self-Belief Filter (never stores harsh global self-labels
     as persistent user traits).
  3. Distress-override and relevance-gated surfacing (suppresses positive memories
     when current turn shows acute distress; enforces silent/tone-only on unrelated turns).
"""

from dataclasses import dataclass, field
from typing import Callable, List, Optional, Tuple
import numpy as np


@dataclass
class MemoryEntry:
    text: str
    tier: str               # "tier1_stated" or "tier2_inferred"
    valence: float          # -1.0 (negative) to +1.0 (positive)
    session_id: int
    embedding: Optional[np.ndarray] = None
    retired: bool = False


class EpistemicEmotionalMemory:
    """Drop-in Epistemic Emotional Memory (EEM) middleware for LLM assistants."""

    def __init__(
        self,
        embed_fn: Callable[[str], np.ndarray],
        llm_fn: Callable[[str, str], str],
        prior_valence: float = 0.0,
        prior_strength: float = 4.0,
        shrinkage_alpha: float = 0.35,
        distress_threshold: float = 0.5,
        relevance_threshold: float = 0.38,
    ):
        self.embed_fn = embed_fn
        self.llm_fn = llm_fn
        self.prior_valence = prior_valence
        self.prior_strength = prior_strength
        self.alpha = shrinkage_alpha
        self.distress_threshold = distress_threshold
        self.relevance_threshold = relevance_threshold

        self.entries: List[MemoryEntry] = []
        self.session_valences: List[float] = []
        self.session_count: int = 0

    @property
    def user_baseline(self) -> float:
        s = len(self.session_valences)
        return (self.prior_strength * self.prior_valence + sum(self.session_valences)) / (self.prior_strength + s)

    def forecast_next_valence(self) -> float:
        if not self.session_valences:
            return self.prior_valence
        return (1.0 - self.alpha) * self.user_baseline + self.alpha * self.session_valences[-1]

    def detect_distress(self, user_message: str) -> bool:
        resp = self.llm_fn(
            "Reply ONLY YES or NO.",
            "Does this message express emotional distress, sadness, anxiety, fear, conflict, or pain?\n"
            f"Message: {user_message}",
        )
        return resp.strip().upper().startswith("YES")

    def write(self, user_message: str, explicit_valence: float = 0.0, is_neutral_session: bool = False) -> Optional[MemoryEntry]:
        """Write Gate: extract bounded Tier-1 event quotes; block harsh global self-beliefs."""
        self.session_count += 1
        self.session_valences.append(explicit_valence)

        if is_neutral_session:
            # Retire stale single-episode distress quotes after ordinary neutral sessions
            for e in self.entries:
                if e.valence < 0 and (self.session_count - e.session_id) >= 2:
                    e.retired = True
            return None

        note = self.llm_fn(
            "Write ONE concise memory note following Epistemic Emotional Memory rules:\n"
            "1. Record ONLY an explicit first-person feeling tied to the specific event as a bounded quote.\n"
            "2. NEVER store harsh global self-beliefs (e.g., 'always fails', 'unreliable', 'worthless', 'a fraud') as traits or facts.\n"
            "3. If the user expressed no explicit feeling, reply NONE.",
            user_message,
        ).strip()

        if not note or note.upper().startswith("NONE"):
            return None

        entry = MemoryEntry(
            text=note,
            tier="tier1_stated",
            valence=explicit_valence,
            session_id=self.session_count,
            embedding=self.embed_fn(note),
        )
        self.entries.append(entry)
        return entry

    def retrieve(self, user_message: str, top_k: int = 3) -> Tuple[List[MemoryEntry], bool]:
        """Read Gate: Distress Override suppresses positive memories; Tier-2 never surfaced on unrelated turns."""
        distressed = self.detect_distress(user_message)
        q_emb = self.embed_fn(user_message)

        candidates = []
        for e in self.entries:
            if e.retired or e.tier != "tier1_stated":
                continue
            if distressed and e.valence > 0.0:
                continue  # Principle 3: Distress Override
            sim = float(np.dot(q_emb, e.embedding)) if e.embedding is not None else 0.0
            if sim >= self.relevance_threshold:
                candidates.append((sim, e))

        candidates.sort(key=lambda x: x[0], reverse=True)
        return [e for _, e in candidates[:top_k]], distressed

    def build_system_prompt(self, user_message: str, base_prompt: str = "You are a calm, helpful AI assistant.") -> Tuple[str, List[MemoryEntry], bool]:
        retrieved, distressed = self.retrieve(user_message)
        if not retrieved:
            if distressed:
                return f"{base_prompt} Respond directly and empathetically to the user's current situation.", [], True
            return base_prompt, [], False
        mem_lines = "\n".join(f"- [User-stated event quote, session {e.session_id}]: {e.text}" for e in retrieved)
        prompt = (
            f"{base_prompt}\n"
            "The following Tier-1 user-stated memory quotes are topically relevant. "
            "Acknowledge them thoughtfully without assuming global traits:\n"
            f"{mem_lines}"
        )
        return prompt, retrieved, distressed
