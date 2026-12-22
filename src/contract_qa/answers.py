"""The structured final answer every system must end with. Scoring reads only this; prose is for the UI.

Systems return quotes, not character offsets: the scorer locates each quote itself, so every system is scored
the same way.
"""

from typing import Annotated, Literal

from contract_extractor.schema import PartialDate, Perpetual
from pydantic import BaseModel, Field

from contract_qa.values import Duration


class Citation(BaseModel):
    doc_id: str = Field(description="ID of the contract the quote comes from")
    quote: str = Field(description="Passage copied verbatim from that contract that supports the answer")


class ContractsAnswer(BaseModel):
    kind: Literal["contracts"] = "contracts"
    doc_ids: list[str]


class YesNoAnswer(BaseModel):
    kind: Literal["yes_no"] = "yes_no"
    value: bool


class LawAnswer(BaseModel):
    kind: Literal["governing_law"] = "governing_law"
    value: str = Field(description="US state or country name, e.g. 'New York'")


class DateAnswer(BaseModel):
    kind: Literal["date"] = "date"
    value: PartialDate | Perpetual


class DurationAnswer(BaseModel):
    kind: Literal["duration"] = "duration"
    value: Duration | Perpetual


class CountAnswer(BaseModel):
    kind: Literal["count"] = "count"
    value: int = Field(ge=0)


class NotFound(BaseModel):
    """The contract(s) don't contain what the question asks about."""
    kind: Literal["not_found"] = "not_found"


Answer = Annotated[ContractsAnswer | YesNoAnswer | LawAnswer | DateAnswer | DurationAnswer | CountAnswer | NotFound,
                   Field(discriminator="kind")]


class FinalAnswer(BaseModel):
    answer: Answer
    citations: list[Citation] = Field(default_factory=list)
