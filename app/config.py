"""
Application Configuration
Loads environment variables and provides centralized configuration management.
"""

from pydantic_settings import BaseSettings
from functools import lru_cache
from typing import Literal


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""
    
    # LLM Provider Selection
    llm_provider: Literal["openai", "gemini"] = "openai"
    
    # OpenAI Configuration
    openai_api_key: str = ""
    openai_model: str = "gpt-4-turbo-preview"
    
    # Google Gemini Configuration
    google_api_key: str = ""
    gemini_model: str = "gemini-pro"
    
    # LLM Settings
    llm_temperature: float = 0.1  # Low temperature for deterministic responses
    
    # Vector Database Configuration
    vector_db_path: str = "./data/vector_store"
    knowledge_base_path: str = "./data/knowledge_base"
    
    # Application Settings
    debug: bool = False
    log_level: str = "INFO"
    
    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


@lru_cache()
def get_settings() -> Settings:
    """Get cached settings instance."""
    return Settings()
