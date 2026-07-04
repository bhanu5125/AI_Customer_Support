"""
Base Agent Class
Provides common functionality for all agents in the system.
"""

from abc import ABC, abstractmethod
from typing import Any, Dict
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.prompts import ChatPromptTemplate


class BaseAgent(ABC):
    """
    Abstract base class for all agents.
    Defines the interface that all agents must implement.
    """
    
    def __init__(self, llm: BaseChatModel):
        self.llm = llm
        self.name = self.__class__.__name__
    
    @property
    @abstractmethod
    def system_prompt(self) -> str:
        """Return the system prompt for this agent."""
        pass
    
    @abstractmethod
    async def execute(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Execute the agent's task.
        
        Args:
            input_data: Input data for the agent
            
        Returns:
            Agent's output as a dictionary
        """
        pass
    
    def get_prompt_template(self, human_template: str) -> ChatPromptTemplate:
        """Create a chat prompt template with system and human messages."""
        return ChatPromptTemplate.from_messages([
            ("system", self.system_prompt),
            ("human", human_template)
        ])
    
    def __repr__(self):
        return f"<{self.name}>"
