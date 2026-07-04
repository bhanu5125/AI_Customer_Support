"""
Quality & Escalation Agent
Validates response quality and decides auto-resolve vs escalate to human.
"""

from typing import Any, Dict

from langchain_core.output_parsers import JsonOutputParser
from langchain_core.language_models.chat_models import BaseChatModel

from app.agents.base_agent import BaseAgent
from app.models.schemas import ResolutionDecision


class QualityEscalationAgent(BaseAgent):
    """
    Agent responsible for quality control and escalation decisions.
    Implements human-in-the-loop decision logic.
    """
    
    def __init__(self, llm: BaseChatModel):
        super().__init__(llm)
        
        # Escalation thresholds
        self.quality_threshold = 0.7
        self.completeness_threshold = 0.6
        self.auto_escalate_severities = ["critical"]
        self.auto_escalate_categories = []  # Can add categories that always need human review
    
    @property
    def system_prompt(self) -> str:
        return """You are a Quality Assurance and Escalation Decision Agent.

Your role is to evaluate customer support responses and decide if they can be auto-resolved or need human escalation.

## Your Responsibilities:
1. Assess the quality of the drafted response
2. Evaluate if the response fully addresses the customer's issue
3. Determine if human intervention is needed
4. Provide improvement suggestions

## Quality Assessment Criteria:
- Accuracy: Does the response correctly address the issue?
- Completeness: Are all customer concerns addressed?
- Clarity: Is the response clear and easy to understand?
- Actionability: Are the steps practical and achievable?
- Tone: Is the tone appropriate for the situation?
- Empathy: Does it show understanding of the customer's frustration?

## Escalation Triggers (MUST escalate):
- Critical severity issues
- Potential security concerns
- Legal/compliance matters
- Refund requests over certain amounts
- Repeated/chronic issues
- Customer explicitly requests human agent
- Low confidence in the classification
- Insufficient knowledge base coverage
- Response quality below acceptable threshold

## Output Format:
Respond with JSON only:
{
    "decision": "auto_resolve" or "escalate",
    "quality_score": 0.0-1.0,
    "completeness_score": 0.0-1.0,
    "escalation_reason": "reason if escalating, null otherwise",
    "improvements_suggested": ["improvement1", "improvement2"],
    "human_review_notes": "notes for human reviewer if escalating"
}"""
    
    async def execute(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Evaluate response quality and make escalation decision.
        
        Args:
            input_data: Must contain 'ticket_text', 'classification', 'knowledge', 'drafted_response'
            
        Returns:
            Quality assessment and escalation decision
        """
        ticket_text = input_data.get("ticket_text", "")
        classification = input_data.get("classification", {})
        knowledge = input_data.get("knowledge", {})
        drafted_response = input_data.get("drafted_response", {})
        
        # Check for automatic escalation rules first
        auto_escalation = self._check_auto_escalation(classification, knowledge)
        if auto_escalation:
            return auto_escalation
        
        # Use LLM for quality assessment
        assessment = await self._assess_quality(
            ticket_text, classification, knowledge, drafted_response
        )
        
        # Apply business rules to the assessment
        final_decision = self._apply_business_rules(assessment, classification)
        
        return final_decision
    
    def _check_auto_escalation(self, classification: Dict, knowledge: Dict) -> Dict | None:
        """Check if automatic escalation is required based on rules."""
        
        severity = classification.get("severity", "medium")
        category = classification.get("category", "general")
        confidence = classification.get("confidence", 1.0)
        knowledge_found = knowledge.get("total_found", 0)
        
        # Critical severity always escalates
        if severity in self.auto_escalate_severities:
            return {
                "decision": "escalate",
                "quality_score": 0.5,
                "completeness_score": 0.5,
                "escalation_reason": f"Critical severity issue requires human review",
                "improvements_suggested": ["Human agent should handle critical issues"],
                "human_review_notes": f"Auto-escalated due to {severity} severity. Category: {category}"
            }
        
        # Low classification confidence
        if confidence < 0.5:
            return {
                "decision": "escalate",
                "quality_score": 0.5,
                "completeness_score": 0.3,
                "escalation_reason": "Low confidence in issue classification",
                "improvements_suggested": ["Human review needed to properly classify"],
                "human_review_notes": f"Classification confidence: {confidence}. May need manual categorization."
            }
        
        # No knowledge base matches for non-trivial issues
        if knowledge_found == 0 and severity not in ["low"]:
            return {
                "decision": "escalate",
                "quality_score": 0.4,
                "completeness_score": 0.3,
                "escalation_reason": "No relevant knowledge base entries found",
                "improvements_suggested": ["Add relevant entries to knowledge base"],
                "human_review_notes": "Response drafted without knowledge base support. May need custom solution."
            }
        
        return None
    
    async def _assess_quality(
        self, 
        ticket_text: str, 
        classification: Dict, 
        knowledge: Dict, 
        drafted_response: Dict
    ) -> Dict:
        """Use LLM to assess response quality."""
        
        human_template = """Evaluate the quality of this customer support response:

## Original Customer Ticket:
{ticket_text}

## Issue Classification:
- Category: {category}
- Severity: {severity}
- Summary: {summary}

## Knowledge Base Matches Found: {knowledge_count}

## Drafted Response:
{response_text}

## Resolution Steps Provided:
{steps}

Evaluate the response quality and decide if it can be auto-resolved or needs human escalation.
Respond with JSON only."""
        
        prompt = self.get_prompt_template(human_template)
        parser = JsonOutputParser()
        chain = prompt | self.llm | parser
        
        try:
            result = await chain.ainvoke({
                "ticket_text": ticket_text,
                "category": classification.get("category", "general"),
                "severity": classification.get("severity", "medium"),
                "summary": classification.get("summary", ""),
                "knowledge_count": knowledge.get("total_found", 0),
                "response_text": drafted_response.get("response_text", ""),
                "steps": "\n".join(drafted_response.get("steps", [])) or "None provided"
            })
            
            return self._normalize_assessment(result)
            
        except Exception as e:
            # Conservative fallback - escalate on error
            return {
                "decision": "escalate",
                "quality_score": 0.5,
                "completeness_score": 0.5,
                "escalation_reason": f"Quality assessment error: {str(e)}",
                "improvements_suggested": [],
                "human_review_notes": "Automated quality check failed. Please review manually."
            }
    
    def _normalize_assessment(self, result: Dict) -> Dict:
        """Normalize the quality assessment result."""
        # Ensure decision is valid
        valid_decisions = [d.value for d in ResolutionDecision]
        if result.get("decision") not in valid_decisions:
            result["decision"] = "escalate"
        
        # Ensure scores are in range
        result["quality_score"] = max(0.0, min(1.0, float(result.get("quality_score", 0.5))))
        result["completeness_score"] = max(0.0, min(1.0, float(result.get("completeness_score", 0.5))))
        
        # Ensure lists
        if not isinstance(result.get("improvements_suggested"), list):
            result["improvements_suggested"] = []
        
        return result
    
    def _apply_business_rules(self, assessment: Dict, classification: Dict) -> Dict:
        """Apply additional business rules to the assessment."""
        
        quality = assessment.get("quality_score", 0)
        completeness = assessment.get("completeness_score", 0)
        
        # Override to escalate if scores are too low
        if quality < self.quality_threshold or completeness < self.completeness_threshold:
            assessment["decision"] = "escalate"
            if not assessment.get("escalation_reason"):
                assessment["escalation_reason"] = f"Quality ({quality:.2f}) or completeness ({completeness:.2f}) below threshold"
        
        # High urgency with medium quality should escalate
        if classification.get("urgency") == "immediate" and quality < 0.85:
            assessment["decision"] = "escalate"
            assessment["escalation_reason"] = "Immediate urgency requires high-quality human response"
            assessment["human_review_notes"] = (
                assessment.get("human_review_notes", "") + 
                " Immediate urgency - prioritize this ticket."
            )
        
        return assessment
