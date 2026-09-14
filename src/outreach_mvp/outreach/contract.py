from typing import Annotated, Literal
from pydantic import Field, StringConstraints, AwareDatetime, field_validator
from outreach_mvp.campaigns.contract import StrictModel, NonEmptyStr

Subject = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=200, pattern=r"^[^\r\n]+$")]
Body = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=8000)]


class Message(StrictModel):
    subject: Subject
    body: Body


class OutreachDraft(StrictModel):
    id: NonEmptyStr
    campaign_id: NonEmptyStr
    prospect_id: NonEmptyStr
    recipient: NonEmptyStr
    contact_evidence_id: NonEmptyStr
    opportunity_id: NonEmptyStr
    pain: NonEmptyStr
    service: NonEmptyStr
    offer: NonEmptyStr
    evidence_ids: list[NonEmptyStr] = Field(min_length=1)
    supporting_quote: NonEmptyStr
    message: Message
    followups: list[Message] = Field(min_length=2, max_length=2)
    state: Literal["pending_review", "approved", "rejected", "scheduled", "sent", "replied", "failed"] = "pending_review"
    revision: int = Field(default=1, ge=1)
    human_edited: bool = False
    created_at: AwareDatetime
    reviewed_at: AwareDatetime | None = None


class ReviewDecision(StrictModel):
    action: Literal["approve", "reject", "edit"]
    expected_revision: int = Field(ge=1)
    message: Message | None = None
    followups: list[Message] | None = Field(default=None, min_length=2, max_length=2)


class SendRequest(StrictModel):
    authorize_send: Literal[True]
    expected_revision: int = Field(ge=1)
    part: int = Field(default=0, ge=0, le=2)
