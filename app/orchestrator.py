"""
Agent Orchestration Pipeline
Coordinates the sequential execution of all agents.
"""

import time
import uuid
from typing import Dict, Any
from datetime import datetime

from app.agents.classification_agent import IssueClassificationAgent
from app.agents.retrieval_agent import KnowledgeRetrievalAgent
from app.agents.drafting_agent import ResolutionDraftingAgent
from app.agents.quality_agent import QualityEscalationAgent
from app.services.llm_service import get_llm
from app.models.schemas import (
    TicketInput, 
    TicketResolution, 
    ClassificationResult,
    RetrievalResult,
    KnowledgeItem,
    DraftedResponse,
    QualityAssessment
)


class AgentOrchestrator:
    """
    Orchestrates the sequential execution of customer support agents.
    
    Pipeline:
    1. Issue Classification Agent
    2. Knowledge Retrieval Agent
    3. Resolution Drafting Agent
    4. Quality & Escalation Agent
    """
    
    def __init__(self):
        self.llm = get_llm()
        
        # Initialize all agents
        self.classification_agent = IssueClassificationAgent(self.llm)
        self.retrieval_agent = KnowledgeRetrievalAgent(self.llm)
        self.drafting_agent = ResolutionDraftingAgent(self.llm)
        self.quality_agent = QualityEscalationAgent(self.llm)
    
    def _generate_ticket_id(self) -> str:
        """Generate a unique ticket ID."""
        timestamp = datetime.utcnow().strftime("%Y%m%d")
        unique_id = uuid.uuid4().hex[:8].upper()
        return f"TKT-{timestamp}-{unique_id}"
    
    async def process_ticket(self, ticket: TicketInput) -> TicketResolution:
        """
        Process a customer support ticket through the entire agent pipeline.
        
        Args:
            ticket: The customer support ticket input
            
        Returns:
            Complete ticket resolution with all agent outputs
        """
        start_time = time.time()
        ticket_id = self._generate_ticket_id()
        
        # Prepare initial context
        context = {
            "ticket_text": ticket.ticket_text,
            "priority": ticket.priority,
            "category": ticket.category,
            "customer_id": ticket.customer_id
        }
        
        # =====================================================================
        # Step 1: Issue Classification
        # =====================================================================
        classification_result = await self.classification_agent.execute(context)
        
        # =====================================================================
        # Step 2: Knowledge Retrieval
        # =====================================================================
        retrieval_context = {
            **context,
            "classification": classification_result
        }
        retrieval_result = await self.retrieval_agent.execute(retrieval_context)
        
        # =====================================================================
        # Step 3: Resolution Drafting
        # =====================================================================
        drafting_context = {
            **context,
            "classification": classification_result,
            "knowledge": retrieval_result
        }
        drafted_response = await self.drafting_agent.execute(drafting_context)
        
        # =====================================================================
        # Step 4: Quality Assessment & Escalation Decision
        # =====================================================================
        quality_context = {
            **context,
            "classification": classification_result,
            "knowledge": retrieval_result,
            "drafted_response": drafted_response
        }
        quality_assessment = await self.quality_agent.execute(quality_context)
        
        # =====================================================================
        # Compile Final Response
        # =====================================================================
        processing_time = (time.time() - start_time) * 1000  # Convert to ms
        
        # Build structured response
        resolution = TicketResolution(
            ticket_id=ticket_id,
            timestamp=datetime.utcnow(),
            
            classification=ClassificationResult(**classification_result),
            
            knowledge_used=RetrievalResult(
                relevant_items=[
                    KnowledgeItem(**item) 
                    for item in retrieval_result.get("relevant_items", [])
                ],
                search_query=retrieval_result.get("search_query", ""),
                total_found=retrieval_result.get("total_found", 0)
            ),
            
            drafted_response=DraftedResponse(**drafted_response),
            
            quality_assessment=QualityAssessment(**quality_assessment),
            
            final_response=drafted_response.get("response_text", ""),
            resolution_status=quality_assessment.get("decision", "escalate"),
            
            processing_time_ms=processing_time
        )
        
        return resolution


# Global orchestrator instance
_orchestrator = None


def get_orchestrator() -> AgentOrchestrator:
    """Get or create the agent orchestrator singleton."""
    global _orchestrator
    if _orchestrator is None:
        _orchestrator = AgentOrchestrator()
    return _orchestrator
