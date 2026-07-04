"""
Knowledge Retrieval Agent
Searches knowledge base and returns relevant resolutions.
"""

from typing import Any, Dict, List

from langchain_core.output_parsers import JsonOutputParser
from langchain_core.language_models.chat_models import BaseChatModel

from app.agents.base_agent import BaseAgent
from app.services.knowledge_base import get_knowledge_base_service


class KnowledgeRetrievalAgent(BaseAgent):
    """
    Agent responsible for retrieving relevant knowledge from the knowledge base.
    Uses semantic search to find past solutions and FAQs.
    """
    
    def __init__(self, llm: BaseChatModel):
        super().__init__(llm)
        self.kb_service = get_knowledge_base_service()
    
    @property
    def system_prompt(self) -> str:
        return """You are a Knowledge Retrieval Specialist Agent.

Your role is to formulate optimal search queries to find relevant solutions in the knowledge base.

## Your Responsibilities:
1. Analyze the ticket and classification to understand the core issue
2. Generate effective search queries
3. Identify key terms and concepts to search for

## Guidelines:
- Focus on the technical aspects of the issue
- Include relevant product/feature names
- Consider common variations of the problem description
- Think about what solutions would be indexed in a knowledge base

## Output Format:
Respond with a JSON object containing:
{
    "search_query": "optimized search query",
    "alternative_queries": ["query2", "query3"],
    "key_terms": ["term1", "term2"]
}"""
    
    async def execute(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Retrieve relevant knowledge for the ticket.
        
        Args:
            input_data: Must contain 'ticket_text' and 'classification'
            
        Returns:
            Retrieval result with relevant items
        """
        ticket_text = input_data.get("ticket_text", "")
        classification = input_data.get("classification", {})
        
        # Generate optimized search query using LLM
        search_params = await self._generate_search_query(ticket_text, classification)
        
        # Perform searches
        all_results = []
        seen_contents = set()
        
        # Primary search
        primary_results = self.kb_service.search(
            query=search_params.get("search_query", ticket_text),
            k=3,
            category_filter=classification.get("category")
        )
        
        for item in primary_results:
            if item["content"] not in seen_contents:
                all_results.append(item)
                seen_contents.add(item["content"])
        
        # Alternative queries search
        for alt_query in search_params.get("alternative_queries", [])[:2]:
            alt_results = self.kb_service.search(query=alt_query, k=2)
            for item in alt_results:
                if item["content"] not in seen_contents:
                    all_results.append(item)
                    seen_contents.add(item["content"])
        
        # Sort by relevance and limit results
        all_results.sort(key=lambda x: x.get("relevance_score", 0), reverse=True)
        top_results = all_results[:5]
        
        return {
            "relevant_items": [
                {
                    "content": item["content"],
                    "source": item["source"],
                    "relevance_score": item.get("relevance_score", 0.5)
                }
                for item in top_results
            ],
            "search_query": search_params.get("search_query", ticket_text),
            "total_found": len(all_results)
        }
    
    async def _generate_search_query(self, ticket_text: str, classification: Dict) -> Dict:
        """Generate optimized search queries using LLM."""
        
        human_template = """Based on the following customer ticket and classification, generate optimal search queries.

## Ticket:
{ticket_text}

## Classification:
Category: {category}
Summary: {summary}
Key Issues: {key_issues}

Generate search queries to find relevant solutions. Respond with JSON only."""
        
        prompt = self.get_prompt_template(human_template)
        parser = JsonOutputParser()
        chain = prompt | self.llm | parser
        
        try:
            result = await chain.ainvoke({
                "ticket_text": ticket_text,
                "category": classification.get("category", "general"),
                "summary": classification.get("summary", ""),
                "key_issues": ", ".join(classification.get("key_issues", []))
            })
            return result
        except Exception:
            # Fallback to basic query
            return {
                "search_query": ticket_text[:200],
                "alternative_queries": [],
                "key_terms": []
            }
