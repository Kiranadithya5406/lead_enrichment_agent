"""Pydantic schemas: what the LLM must return, and what we write to disk."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator


class TeamMember(BaseModel):
    name: str = Field(description="Full name exactly as written on the page.")
    title: str | None = Field(default=None, description="Role/title, e.g. 'Co-founder & CEO'.")
    linkedin_url: str | None = Field(
        default=None,
        description="LinkedIn profile URL ONLY if it appears in the provided content; otherwise null.",
    )


class CompanyIntel(BaseModel):
    """Structured intelligence extracted for one company (the LLM output schema)."""

    company_overview: str = Field(
        description="Concise summary of what the company does, in exactly 2 sentences."
    )
    target_audience: str = Field(
        description="Who the product is built for (ICP), e.g. 'Developers building backend applications'."
    )
    contact_emails: list[str] = Field(
        default_factory=list,
        description="Public emails found verbatim in the content (contact@, sales@, support@...). Never guess.",
    )
    team: list[TeamMember] = Field(
        default_factory=list,
        description="Founders / executives / team members found in the content. Empty if none are named.",
    )
    confidence_score: float = Field(
        ge=0.0,
        le=1.0,
        description="0.0-1.0 estimate of data quality and completeness (see rubric in the prompt).",
    )

    @field_validator("contact_emails")
    @classmethod
    def _lower_dedupe(cls, v: list[str]) -> list[str]:
        return list(dict.fromkeys(e.strip().lower() for e in v if e and "@" in e))


class Usage(BaseModel):
    llm_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0

    def add(self, other: "Usage") -> None:
        self.llm_calls += other.llm_calls
        self.input_tokens += other.input_tokens
        self.output_tokens += other.output_tokens
        self.cost_usd = round(self.cost_usd + other.cost_usd, 6)


class PageInfo(BaseModel):
    url: str
    http_status: int | None = None
    chars_sent_to_llm: int = 0
    error: str | None = None


class DomainResult(BaseModel):
    domain: str
    status: Literal["ok", "partial", "failed"]
    data: CompanyIntel | None = None
    pages: list[PageInfo] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
    usage: Usage = Field(default_factory=Usage)
    elapsed_seconds: float = 0.0
