"""
LLM Service
Provides unified interface for OpenAI and Gemini LLM providers.
"""

from langchain_openai import ChatOpenAI
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.language_models.chat_models import BaseChatModel
from app.config import get_settings


def get_llm() -> BaseChatModel:
    """
    Get the configured LLM instance based on environment settings.
    Uses low temperature for deterministic, consistent responses.
    """
    settings = get_settings()
    
    if settings.llm_provider == "openai":
        if not settings.openai_api_key:
            raise ValueError("OPENAI_API_KEY is required when using OpenAI provider")
        
        return ChatOpenAI(
            model=settings.openai_model,
            temperature=settings.llm_temperature,
            api_key=settings.openai_api_key,
        )
    
    elif settings.llm_provider == "gemini":
        if not settings.google_api_key:
            raise ValueError("GOOGLE_API_KEY is required when using Gemini provider")
        
        return ChatGoogleGenerativeAI(
            model=settings.gemini_model,
            temperature=settings.llm_temperature,
            google_api_key=settings.google_api_key,
        )
    
    else:
        raise ValueError(f"Unsupported LLM provider: {settings.llm_provider}")


def get_embedding_model():
    """Get the embedding model for vector operations."""
    settings = get_settings()
    
    if settings.llm_provider == "openai":
        from langchain_openai import OpenAIEmbeddings
        return OpenAIEmbeddings(api_key=settings.openai_api_key)
    
    elif settings.llm_provider == "gemini":
        from langchain_google_genai import GoogleGenerativeAIEmbeddings
        return GoogleGenerativeAIEmbeddings(
            model="models/embedding-001",
            google_api_key=settings.google_api_key
        )
    
    else:
        raise ValueError(f"Unsupported LLM provider: {settings.llm_provider}")
