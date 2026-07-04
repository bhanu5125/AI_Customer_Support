"""
Issue Classification Agent
Identifies issue type, assesses severity and urgency.
"""

import json
from typing import Any, Dict

from langchain_core.output_parsers import JsonOutputParser
from langchain_core.language_models.chat_models import BaseChatModel

from app.agents.base_agent import BaseAgent
from app.models.schemas import ClassificationResult, IssueCategory, Severity, Urgency


class IssueClassificationAgent(BaseAgent):
    """
    Agent responsible for classifying customer support issues.
    Analyzes ticket text to determine category, severity, and urgency.
    """
    
    def __init__(self, llm: BaseChatModel):
        super().__init__(llm)
        self.parser = JsonOutputParser(pydantic_object=ClassificationResult)
    
    @property
    def system_prompt(self) -> str:
        return """You are an expert Customer Support Issue Classification Agent.

Your role is to analyze customer support tickets and classify them accurately.

## Your Responsibilities:
1. Identify the primary issue category
2. Assess the severity level
3. Determine the urgency
4. Extract key issues mentioned
5. Provide a brief summary

## Categories:
- billing: Payment issues, charges, refunds, invoices
- login: Authentication, password, access issues
- performance: Slow loading, crashes, errors
- technical: Bugs, feature malfunctions, integrations
- account: Profile updates, settings, subscriptions
- feature_request: New feature suggestions
- general: Other inquiries

## Severity Levels:
- low: Minor inconvenience, workaround available
- medium: Noticeable impact, affects functionality
- high: Significant impact, core functionality affected
- critical: Complete service failure, data loss risk

## Urgency Levels:
- low: Can wait, not time-sensitive
- normal: Standard response time acceptable
- high: Needs attention soon
- immediate: Requires immediate attention

## Output Format:
Respond ONLY with valid JSON matching this structure:
{
    "category": "category_name",
    "severity": "severity_level",
    "urgency": "urgency_level",
    "confidence": 0.0-1.0,
    "key_issues": ["issue1", "issue2"],
    "summary": "Brief summary of the issue"
}

Be precise and consistent in your classifications."""
    
    async def execute(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Classify the customer support ticket.
        
        Args:
            input_data: Must contain 'ticket_text', optionally 'priority' and 'category'
            
        Returns:
            Classification result as dictionary
        """
        ticket_text = input_data.get("ticket_text", "")
        priority_hint = input_data.get("priority", "")
        category_hint = input_data.get("category", "")
        
        human_template = """Analyze and classify the following customer support ticket:

## Ticket Content:
{ticket_text}

{priority_context}
{category_context}

Classify this ticket and respond with JSON only."""
        
        priority_context = f"## Priority Hint from Customer: {priority_hint}" if priority_hint else ""
        category_context = f"## Category Hint: {category_hint}" if category_hint else ""
        
        prompt = self.get_prompt_template(human_template)
        chain = prompt | self.llm | self.parser
        
        try:
            result = await chain.ainvoke({
                "ticket_text": ticket_text,
                "priority_context": priority_context,
                "category_context": category_context
            })
            
            # Validate and normalize the result
            result = self._normalize_result(result)
            return result
            
        except Exception as e:
            # Return default classification on error
            return {
                "category": "general",
                "severity": "medium",
                "urgency": "normal",
                "confidence": 0.5,
                "key_issues": ["Unable to fully classify"],
                "summary": f"Classification error: {str(e)}"
            }
    
    def _normalize_result(self, result: Dict) -> Dict:
        """Normalize and validate classification result."""
        # Ensure category is valid
        valid_categories = [c.value for c in IssueCategory]
        if result.get("category") not in valid_categories:
            result["category"] = "general"
        
        # Ensure severity is valid
        valid_severities = [s.value for s in Severity]
        if result.get("severity") not in valid_severities:
            result["severity"] = "medium"
        
        # Ensure urgency is valid
        valid_urgencies = [u.value for u in Urgency]
        if result.get("urgency") not in valid_urgencies:
            result["urgency"] = "normal"
        
        # Ensure confidence is in range
        confidence = result.get("confidence", 0.5)
        result["confidence"] = max(0.0, min(1.0, float(confidence)))
        
        # Ensure key_issues is a list
        if not isinstance(result.get("key_issues"), list):
            result["key_issues"] = []
        
        return result
