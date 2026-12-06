"""Strict Pydantic schemas for structured Gemini JSON outputs in Phase 3.

Note: Length/cardinality bounds are enforced via Python @field_validator rather than
JSON Schema minLength/maxLength/maxItems constraints so Gemini's structured-output
grammar stays compact and never hits 'too many states for serving' limits.
"""

from __future__ import annotations

from pydantic import BaseModel, Field, field_validator


class RiskFactorItem(BaseModel):
    """Single grounded risk or contextual indicator cited in an explanation."""

    description: str
    evidence_ids: list[str]
    signal_type: str
    cited_numeric_values: list[float] = Field(default_factory=list)

    @field_validator("description")
    @classmethod
    def _validate_description(cls, v: str) -> str:
        s = v.strip()
        if not (5 <= len(s) <= 450):
            raise ValueError("description length must be between 5 and 450 characters.")
        return s

    @field_validator("evidence_ids")
    @classmethod
    def _validate_evidence_ids(cls, v: list[str]) -> list[str]:
        if not v or len(v) > 20:
            raise ValueError("evidence_ids must contain 1 to 20 items.")
        return v

    @field_validator("signal_type")
    @classmethod
    def _validate_signal_type(cls, v: str) -> str:
        s = v.strip()
        if not (2 <= len(s) <= 80):
            raise ValueError("signal_type length must be between 2 and 80 characters.")
        return s


class RiskExplanationOutput(BaseModel):
    """Structured explanation for a single Phase 2 Evidence Packet."""

    review_id: str
    summary: str
    risk_factors: list[RiskFactorItem] = Field(default_factory=list)
    limitations: list[str]

    @field_validator("review_id")
    @classmethod
    def _validate_review_id(cls, v: str) -> str:
        s = v.strip()
        if not s:
            raise ValueError("review_id must be non-empty.")
        return s

    @field_validator("summary")
    @classmethod
    def _validate_summary(cls, v: str) -> str:
        s = v.strip()
        if not (10 <= len(s) <= 900):
            raise ValueError("summary length must be between 10 and 900 characters.")
        return s

    @field_validator("limitations")
    @classmethod
    def _validate_limitations(cls, v: list[str]) -> list[str]:
        if not v:
            raise ValueError("limitations must contain at least 1 item.")
        return v[:10]


class ProductClaimItem(BaseModel):
    """Grounded strength, weakness, or contradiction claim citing review IDs."""

    statement: str
    evidence_ids: list[str]

    @field_validator("statement")
    @classmethod
    def _validate_statement(cls, v: str) -> str:
        s = v.strip()
        if not (5 <= len(s) <= 450):
            raise ValueError("statement length must be between 5 and 450 characters.")
        return s

    @field_validator("evidence_ids")
    @classmethod
    def _validate_evidence_ids(cls, v: list[str]) -> list[str]:
        if not v or len(v) > 30:
            raise ValueError("evidence_ids must contain 1 to 30 items.")
        return v


class ProductAspectItem(BaseModel):
    """Aspect-level synthesis across reviews with supporting citations."""

    aspect: str
    summary: str
    evidence_ids: list[str]

    @field_validator("aspect")
    @classmethod
    def _validate_aspect(cls, v: str) -> str:
        s = v.strip()
        if not (2 <= len(s) <= 80):
            raise ValueError("aspect length must be between 2 and 80 characters.")
        return s

    @field_validator("summary")
    @classmethod
    def _validate_summary(cls, v: str) -> str:
        s = v.strip()
        if not (5 <= len(s) <= 450):
            raise ValueError("summary length must be between 5 and 450 characters.")
        return s

    @field_validator("evidence_ids")
    @classmethod
    def _validate_evidence_ids(cls, v: list[str]) -> list[str]:
        if not v or len(v) > 30:
            raise ValueError("evidence_ids must contain 1 to 30 items.")
        return v


class ProductSummaryOutput(BaseModel):
    """Structured product-level summary grounded in Phase 2 evidence."""

    overall_summary: str
    strengths: list[ProductClaimItem] = Field(default_factory=list)
    weaknesses: list[ProductClaimItem] = Field(default_factory=list)
    common_aspects: list[ProductAspectItem] = Field(default_factory=list)
    contradictory_feedback: list[ProductClaimItem] = Field(default_factory=list)
    limitations: list[str]

    @field_validator("overall_summary")
    @classmethod
    def _validate_overall_summary(cls, v: str) -> str:
        s = v.strip()
        if not (10 <= len(s) <= 1200):
            raise ValueError("overall_summary length must be between 10 and 1200 characters.")
        return s

    @field_validator("limitations")
    @classmethod
    def _validate_limitations(cls, v: list[str]) -> list[str]:
        if not v:
            raise ValueError("limitations must contain at least 1 item.")
        return v[:10]


class ComparativeSummaryOutput(BaseModel):
    """Structured comparison between all reviews and experimentally filtered reviews."""

    summary_a_all_reviews: ProductSummaryOutput
    summary_b_filtered_reviews: ProductSummaryOutput
    key_differences: list[str]
    excluded_review_ids: list[str] = Field(default_factory=list)
    exclusion_rule_description: str
    limitations: list[str]

    @field_validator("key_differences")
    @classmethod
    def _validate_key_differences(cls, v: list[str]) -> list[str]:
        if not v:
            raise ValueError("key_differences must contain at least 1 item.")
        return v[:10]

    @field_validator("exclusion_rule_description")
    @classmethod
    def _validate_rule_desc(cls, v: str) -> str:
        s = v.strip()
        if len(s) < 5:
            raise ValueError("exclusion_rule_description must be at least 5 characters.")
        return s

    @field_validator("limitations")
    @classmethod
    def _validate_limitations(cls, v: list[str]) -> list[str]:
        if not v:
            raise ValueError("limitations must contain at least 1 item.")
        return v[:10]
