"""
Knowledge Base Ingestion Script
Run this script to ingest the sample knowledge base into the vector store.
"""

import json
import os
import sys

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.services.knowledge_base import get_knowledge_base_service
from app.config import get_settings


def ingest_sample_knowledge():
    """Ingest the sample knowledge base."""
    settings = get_settings()
    
    # Path to sample knowledge
    knowledge_file = os.path.join(
        os.path.dirname(__file__),
        "..", "data", "knowledge_base", "sample_knowledge.json"
    )
    
    if not os.path.exists(knowledge_file):
        print(f"Error: Knowledge file not found at {knowledge_file}")
        return False
    
    print(f"Loading knowledge from: {knowledge_file}")
    
    with open(knowledge_file, 'r', encoding='utf-8') as f:
        knowledge_items = json.load(f)
    
    print(f"Found {len(knowledge_items)} knowledge items")
    
    # Ingest into vector store
    kb_service = get_knowledge_base_service()
    doc_count = kb_service.ingest_knowledge_base(knowledge_items)
    
    print(f"Successfully indexed {doc_count} documents")
    print(f"Vector store saved to: {settings.vector_db_path}")
    
    return True


def test_search():
    """Test the knowledge base search functionality."""
    kb_service = get_knowledge_base_service()
    
    test_queries = [
        "password reset not working",
        "charged twice for subscription",
        "application slow performance"
    ]
    
    print("\n" + "="*60)
    print("Testing Knowledge Base Search")
    print("="*60)
    
    for query in test_queries:
        print(f"\nQuery: '{query}'")
        results = kb_service.search(query, k=3)
        
        if results:
            for i, result in enumerate(results, 1):
                print(f"  {i}. [{result['category']}] {result['source']}")
                print(f"     Score: {result['relevance_score']:.3f}")
                print(f"     Content: {result['content'][:100]}...")
        else:
            print("  No results found")


if __name__ == "__main__":
    print("="*60)
    print("AI Customer Support - Knowledge Base Ingestion")
    print("="*60)
    
    success = ingest_sample_knowledge()
    
    if success:
        test_search()
        print("\n✅ Knowledge base ready!")
    else:
        print("\n❌ Ingestion failed")
        sys.exit(1)
