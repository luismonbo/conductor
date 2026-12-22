"""Wire DTOs. Deliberately separate from core.types so the HTTP contract can
evolve independently of the domain model."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, StrictBool, StrictStr, model_validator


class ChatRequest(BaseModel):
    message: str
    thread_id: str | None = None   # generated server-side if absent
    model: str | None = None       # UI picker override; pins beat it


class ResumeDecision(BaseModel):
    """One answer to an approval card, in the shapes the UIs send: `{"action": "approve"}`,
    `{"action": "deny"}`, `{"action": "feedback", "feedback": <text>}`, or the generic
    card's `{"approved": <bool>}`.

    Nothing else is accepted: the answer is saved in the thread's checkpoint, which
    must always be able to hold it, and feedback is text the model reads.
    """

    model_config = ConfigDict(extra="forbid")

    action: Literal["approve", "deny", "feedback"] | None = None
    approved: StrictBool | None = None
    feedback: StrictStr | None = None

    @model_validator(mode="after")
    def _one_clear_answer(self) -> "ResumeDecision":
        if (self.action is None) == (self.approved is None):
            raise ValueError('answer with exactly one of "action" and "approved"')
        if self.action == "feedback":
            if self.feedback is None or not self.feedback.strip():
                raise ValueError('"feedback" needs the text to send')
        elif self.feedback is not None:
            raise ValueError('only the "feedback" action carries text')
        return self


class ResumeRequest(BaseModel):
    # The interrupt this answers: its frame's args.interrupt_id. Required, since an
    # answer that names none could only be applied to whichever card is pending.
    interrupt_id: str
    decision: ResumeDecision
