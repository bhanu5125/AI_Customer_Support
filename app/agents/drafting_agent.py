"""
Resolution Drafting Agent
Generates clear, polite, step-by-step customer responses.
"""

from typing import Any, Dict, List

from langchain_core.output_parsers import JsonOutputParser
from langchain_core.language_models.chat_models import BaseChatModel

from app.agents.base_agent import BaseAgent


class ResolutionDraftingAgent(BaseAgent):
    """
    Agent responsible for drafting customer support responses.
    Creates clear, professional, and actionable responses.
    """
    
    def __init__(self, llm: BaseChatModel):
        super().__init__(llm)
    
    @property
    def system_prompt(self) -> str:
        return """You are an Expert Customer Support Response Drafting Agent.

Your role is to craft professional, empathetic, and helpful customer support responses.

## Your Responsibilities:
1. Draft a complete, polite response to the customer
2. Provide clear, numbered resolution steps when applicable
3. Use an appropriate tone based on the issue severity
4. Include relevant information from the knowledge base
5. Offer next steps or escalation path if needed

## Response Guidelines:
- Start with acknowledgment and empathy
- Be concise but thorough
- Use simple, clear language (avoid jargon)
- Provide actionable steps
- End with an offer for further assistance
- Match the formality to the issue severity

## Tone Guidelines:
- Critical issues: Urgent, reassuring, prioritized
- High severity: Professional, focused, solution-oriented
- Medium severity: Friendly, helpful, thorough
- Low severity: Casual but professional, informative

## Output Format:
Respond with JSON only:
{
    "response_text": "Full drafted response to the customer",
    "steps": ["Step 1", "Step 2", "Step 3"],
    "tone": "professional|empathetic|urgent|friendly",
    "estimated_resolution_time": "estimated time or null"
}"""
    
    async def execute(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Draft a customer support response.
        
        Args:
            input_data: Must contain 'ticket_text', 'classification', and 'knowledge'
            
        Returns:
            Drafted response as dictionary
        """
        ticket_text = input_data.get("ticket_text", "")
        classification = input_data.get("classification", {})
        knowledge = input_data.get("knowledge", {})
        customer_id = input_data.get("customer_id", "")
        
        # Format knowledge items for context
        knowledge_context = self._format_knowledge(knowledge.get("relevant_items", []))
        
        human_template = """Draft a customer support response for the following ticket:

## Customer Ticket:
{ticket_text}

## Issue Classification:
- Category: {category}
- Severity: {severity}
- Urgency: {urgency}
- Summary: {summary}

## Relevant Knowledge Base Information:
{knowledge_context}

## Customer ID: {customer_id}

Draft a complete, professional response. Respond with JSON only."""
        
        prompt = self.get_prompt_template(human_template)
        parser = JsonOutputParser()
        chain = prompt | self.llm | parser
        
        try:
            result = await chain.ainvoke({
                "ticket_text": ticket_text,
                "category": classification.get("category", "general"),
                "severity": classification.get("severity", "medium"),
                "urgency": classification.get("urgency", "normal"),
                "summary": classification.get("summary", "Customer inquiry"),
                "knowledge_context": knowledge_context or "No specific knowledge base matches found.",
                "customer_id": customer_id or "Not provided"
            })
            
            return self._normalize_result(result)
            
        except Exception as e:
            return {
                "response_text": self._generate_fallback_response(ticket_text, classification),
                "steps": [],
                "tone": "professional",
                "estimated_resolution_time": None
            }
    
    def _format_knowledge(self, knowledge_items: List[Dict]) -> str:
        """Format knowledge items for the prompt."""
        if not knowledge_items:
            return ""
        
        formatted = []
        for i, item in enumerate(knowledge_items[:3], 1):
            formatted.append(f"{i}. {item.get('content', '')}\n   Source: {item.get('source', 'Knowledge Base')}")
        
        return "\n\n".join(formatted)
    
    def _normalize_result(self, result: Dict) -> Dict:
        """Normalize the drafted response."""
        # Ensure required fields exist
        if "response_text" not in result:
            result["response_text"] = ""
        
        if not isinstance(result.get("steps"), list):
            result["steps"] = []
        
        valid_tones = ["professional", "empathetic", "urgent", "friendly"]
        if result.get("tone") not in valid_tones:
            result["tone"] = "professional"
        
        return result
    
    def _generate_fallback_response(self, ticket_text: str, classification: Dict) -> str:
        """Generate a fallback response if LLM fails."""
        category = classification.get("category", "inquiry")
        
        return f"""Thank you for contacting our support team.

We have received your {category} request and our team is reviewing it. We understand this matter is important to you and we're committed to providing a resolution as quickly as possible.

A support specialist will follow up with you shortly with more specific guidance.

If you have any additional information to share, please don't hesitate to reply to this message.

Best regards,
Customer Support Team"""
