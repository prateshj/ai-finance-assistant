from typing import Any, Literal
from pydantic import BaseModel, Field


AgentName = Literal[
    "finance_qa",
    "portfolio",
    "market",
    "goal",
    "news"
]


class EvidenceItem(BaseModel):
    evidence_id: str
    tool: str
    data: Any


class AgentResult(BaseModel):
    agent_name: AgentName
    response: str

    evidence: list[EvidenceItem] = Field(
        default_factory=list
    )

    status: Literal[
        "success",
        "partial",
        "failed"
    ]

    warnings: list[str] = Field(
        default_factory=list
    )

    errors: list[str] = Field(
        default_factory=list
    )