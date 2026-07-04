"""
Data Models for Customer Support System
Defines Pydantic models for tickets, responses, and agent outputs.
"""

from pydantic import BaseModel, Field
from typing import Optional, List, Literal
from datetime import datetime
from enum import Enum


# ============================================================================
# Enums for Classification
# ============================================================================

class IssueCategory(str, Enum):
    """Supported issue categories."""
    BILLING = "billing"
    LOGIN = "login"
    PERFORMANCE = "performance"
    TECHNICAL = "technical"
    ACCOUNT = "account"
    FEATURE_REQUEST = "feature_request"
    GENERAL = "general"


class Severity(str, Enum):
    """Issue severity levels."""
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class Urgency(str, Enum):
    """Issue urgency levels."""
    LOW = "low"
    NORMAL = "normal"
    HIGH = "high"
    IMMEDIATE = "immediate"


class ResolutionDecision(str, Enum):
    """Resolution decision types."""
    AUTO_RESOLVE = "auto_resolve"
    ESCALATE = "escalate"


# ============================================================================
# Input Models
# ============================================================================

class TicketInput(BaseModel):
    """Input model for customer support ticket."""
    
    ticket_text: str = Field(
        ...,
        description="The customer's support request text",
        min_length=10
    )
    priority: Optional[str] = Field(
        default=None,
        description="Optional priority level"
    )
    category: Optional[str] = Field(
        default=None,
        description="Optional category hint"
    )
    customer_id: Optional[str] = Field(
        default=None,
        description="Optional customer identifier"
    )
    
    class Config:
        json_schema_extra = {
            "example": {
                "ticket_text": "I cannot log into my account. I've tried resetting my password twice but still getting 'invalid credentials' error.",
                "priority": "high",
                "customer_id": "CUST-12345"
            }
        }


# ============================================================================
# Agent Output Models
# ============================================================================

class ClassificationResult(BaseModel):
    """Output from Issue Classification Agent."""
    
    category: IssueCategory = Field(..., description="Classified issue category")
    severity: Severity = Field(..., description="Assessed severity level")
    urgency: Urgency = Field(..., description="Assessed urgency level")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Classification confidence")
    key_issues: List[str] = Field(default_factory=list, description="Key issues identified")
    summary: str = Field(..., description="Brief summary of the issue")


class KnowledgeItem(BaseModel):
    """Single knowledge base item."""
    
    content: str = Field(..., description="The knowledge content")
    source: str = Field(..., description="Source of the knowledge")
    relevance_score: float = Field(..., ge=0.0, le=1.0, description="Relevance score")


class RetrievalResult(BaseModel):
    """Output from Knowledge Retrieval Agent."""
    
    relevant_items: List[KnowledgeItem] = Field(
        default_factory=list,
        description="Retrieved relevant knowledge items"
    )
    search_query: str = Field(..., description="The search query used")
    total_found: int = Field(..., ge=0, description="Total items found")


class DraftedResponse(BaseModel):
    """Output from Resolution Drafting Agent."""
    
    response_text: str = Field(..., description="The drafted customer response")
    steps: List[str] = Field(default_factory=list, description="Resolution steps")
    tone: str = Field(default="professional", description="Response tone used")
    estimated_resolution_time: Optional[str] = Field(
        default=None,
        description="Estimated time to resolve"
    )


class QualityAssessment(BaseModel):
    """Output from Quality & Escalation Agent."""
    
    decision: ResolutionDecision = Field(..., description="Auto-resolve or escalate")
    quality_score: float = Field(..., ge=0.0, le=1.0, description="Response quality score")
    completeness_score: float = Field(..., ge=0.0, le=1.0, description="Response completeness")
    escalation_reason: Optional[str] = Field(
        default=None,
        description="Reason for escalation if applicable"
    )
    improvements_suggested: List[str] = Field(
        default_factory=list,
        description="Suggested improvements"
    )
    human_review_notes: Optional[str] = Field(
        default=None,
        description="Notes for human reviewer if escalated"
    )


# ============================================================================
# Final Response Model
# ============================================================================

class TicketResolution(BaseModel):
    """Complete ticket resolution output."""
    
    ticket_id: str = Field(..., description="Generated ticket identifier")
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    
    # Classification
    classification: ClassificationResult = Field(..., description="Issue classification")
    
    # Retrieved Knowledge
    knowledge_used: RetrievalResult = Field(..., description="Knowledge retrieval results")
    
    # Drafted Response
    drafted_response: DraftedResponse = Field(..., description="Generated response")
    
    # Quality Assessment
    quality_assessment: QualityAssessment = Field(..., description="Quality evaluation")
    
    # Final Decision
    final_response: str = Field(..., description="Final response to customer")
    resolution_status: ResolutionDecision = Field(..., description="Auto-resolve or escalate")
    
    # Processing Metadata
    processing_time_ms: Optional[float] = Field(
        default=None,
        description="Total processing time in milliseconds"
    )
    
    class Config:
        json_schema_extra = {
            "example": {
                "ticket_id": "TKT-2024-001234",
                "resolution_status": "auto_resolve",
                "final_response": "Thank you for contacting support..."
            }
        }


class ErrorResponse(BaseModel):
    """Error response model."""
    
    error: str = Field(..., description="Error type")
    message: str = Field(..., description="Error message")
    details: Optional[dict] = Field(default=None, description="Additional details")
