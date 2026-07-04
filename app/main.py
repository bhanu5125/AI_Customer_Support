"""
FastAPI Application
Main entry point for the AI Customer Support Resolution System.
"""

import logging
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException, status
from fastapi.responses import JSONResponse

from app.config import get_settings
from app.models.schemas import TicketInput, TicketResolution, ErrorResponse
from app.orchestrator import get_orchestrator
from app.services.knowledge_base import get_knowledge_base_service

# Configure logging
settings = get_settings()
logging.basicConfig(
    level=getattr(logging, settings.log_level),
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan handler for startup and shutdown."""
    # Startup
    logger.info("Starting AI Customer Support Resolution System...")
    
    # Initialize knowledge base
    kb_service = get_knowledge_base_service()
    if kb_service.load_vector_store():
        logger.info("Knowledge base loaded successfully")
    else:
        logger.warning("No existing knowledge base found. Please ingest knowledge base data.")
    
    yield
    
    # Shutdown
    logger.info("Shutting down AI Customer Support Resolution System...")


# Create FastAPI application
app = FastAPI(
    title="AI Customer Support Resolution System",
    description="""
    An AI-first, agent-based customer support ticket resolution system.
    
    ## Features
    - **Issue Classification**: Automatically categorizes and assesses ticket severity
    - **Knowledge Retrieval**: Searches past solutions and FAQs
    - **Response Drafting**: Generates professional, step-by-step responses
    - **Quality Control**: Validates responses and decides on escalation
    
    ## Architecture
    Uses a sequential agent pipeline with LangChain for orchestration and
    FAISS for vector-based knowledge retrieval.
    """,
    version="1.0.0",
    lifespan=lifespan
)


# ===========================================================================
# API Endpoints
# ===========================================================================

@app.get("/", tags=["Health"])
async def root():
    """Root endpoint - API health check."""
    return {
        "service": "AI Customer Support Resolution System",
        "status": "healthy",
        "version": "1.0.0"
    }


@app.get("/health", tags=["Health"])
async def health_check():
    """Detailed health check endpoint."""
    settings = get_settings()
    return {
        "status": "healthy",
        "llm_provider": settings.llm_provider,
        "debug_mode": settings.debug
    }


@app.post(
    "/resolve-ticket",
    response_model=TicketResolution,
    responses={
        200: {"description": "Ticket successfully processed"},
        400: {"model": ErrorResponse, "description": "Invalid input"},
        500: {"model": ErrorResponse, "description": "Internal server error"}
    },
    tags=["Ticket Resolution"],
    summary="Resolve a customer support ticket",
    description="""
    Processes a customer support ticket through the AI agent pipeline:
    
    1. **Classification Agent**: Identifies issue type, severity, and urgency
    2. **Retrieval Agent**: Searches knowledge base for relevant solutions
    3. **Drafting Agent**: Generates a professional response
    4. **Quality Agent**: Validates and decides on auto-resolve vs escalation
    
    Returns a complete resolution with all agent outputs and the final decision.
    """
)
async def resolve_ticket(ticket: TicketInput) -> TicketResolution:
    """
    Process and resolve a customer support ticket.
    
    Args:
        ticket: Customer support ticket input
        
    Returns:
        Complete ticket resolution with agent outputs
    """
    try:
        logger.info(f"Processing ticket: {ticket.ticket_text[:100]}...")
        
        orchestrator = get_orchestrator()
        resolution = await orchestrator.process_ticket(ticket)
        
        logger.info(
            f"Ticket {resolution.ticket_id} processed - "
            f"Status: {resolution.resolution_status}, "
            f"Time: {resolution.processing_time_ms:.2f}ms"
        )
        
        return resolution
        
    except ValueError as e:
        logger.error(f"Validation error: {e}")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"error": "validation_error", "message": str(e)}
        )
    except Exception as e:
        logger.error(f"Error processing ticket: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={"error": "processing_error", "message": "Failed to process ticket"}
        )


@app.post(
    "/ingest-knowledge",
    tags=["Knowledge Base"],
    summary="Ingest knowledge base data",
    description="Load and index knowledge base items for retrieval."
)
async def ingest_knowledge(knowledge_items: list[dict]):
    """
    Ingest knowledge base items into the vector store.
    
    Args:
        knowledge_items: List of knowledge items with 'content', 'source', 'category'
        
    Returns:
        Ingestion status
    """
    try:
        kb_service = get_knowledge_base_service()
        count = kb_service.ingest_knowledge_base(knowledge_items)
        
        logger.info(f"Ingested {count} knowledge base documents")
        
        return {
            "status": "success",
            "documents_indexed": count
        }
        
    except Exception as e:
        logger.error(f"Error ingesting knowledge base: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={"error": "ingestion_error", "message": str(e)}
        )


@app.get(
    "/search-knowledge",
    tags=["Knowledge Base"],
    summary="Search the knowledge base",
    description="Search for relevant knowledge base entries."
)
async def search_knowledge(query: str, limit: int = 5):
    """
    Search the knowledge base.
    
    Args:
        query: Search query
        limit: Maximum number of results
        
    Returns:
        Search results
    """
    try:
        kb_service = get_knowledge_base_service()
        results = kb_service.search(query, k=limit)
        
        return {
            "query": query,
            "results": results,
            "count": len(results)
        }
        
    except Exception as e:
        logger.error(f"Error searching knowledge base: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={"error": "search_error", "message": str(e)}
        )


# ===========================================================================
# Error Handlers
# ===========================================================================

@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    """Global exception handler for unhandled errors."""
    logger.error(f"Unhandled exception: {exc}", exc_info=True)
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={
            "error": "internal_error",
            "message": "An unexpected error occurred"
        }
    )
