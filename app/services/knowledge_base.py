"""
Knowledge Base Service
Handles knowledge base ingestion, vector indexing, and retrieval using FAISS.
"""

import os
import json
from typing import List, Optional
from pathlib import Path

from langchain_community.vectorstores import FAISS
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

from app.config import get_settings
from app.services.llm_service import get_embedding_model


class KnowledgeBaseService:
    """
    Service for managing the knowledge base.
    Supports ingestion from JSON files and FAISS-based similarity search.
    """

    COLLECTION_INDEX = "customer_support_kb"

    def __init__(self):
        self.settings = get_settings()
        self.vector_store: Optional[FAISS] = None
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=50,
            separators=["\n\n", "\n", ". ", " ", ""]
        )

    def _ensure_directories(self):
        """Ensure necessary directories exist."""
        Path(self.settings.vector_db_path).mkdir(parents=True, exist_ok=True)
        Path(self.settings.knowledge_base_path).mkdir(parents=True, exist_ok=True)

    def _index_path(self) -> str:
        """Path to the persisted FAISS index directory."""
        return os.path.join(self.settings.vector_db_path, self.COLLECTION_INDEX)

    def ingest_knowledge_base(self, knowledge_items: List[dict]) -> int:
        """
        Ingest knowledge items into the FAISS vector store.

        Args:
            knowledge_items: List of dicts with 'content', 'source', 'category' keys

        Returns:
            Number of documents indexed
        """
        self._ensure_directories()

        documents = []
        for item in knowledge_items:
            doc = Document(
                page_content=item.get("content", ""),
                metadata={
                    "source": item.get("source", "unknown"),
                    "category": item.get("category", "general"),
                    "title": item.get("title", ""),
                    "type": item.get("type", "faq")
                }
            )
            documents.append(doc)

        # Split documents into chunks
        split_docs = self.text_splitter.split_documents(documents)

        embedding_model = get_embedding_model()

        # Create a new index or merge into the existing one
        if self.vector_store is None and os.path.exists(
            os.path.join(self._index_path(), "index.faiss")
        ):
            self.load_vector_store()

        if self.vector_store is None:
            self.vector_store = FAISS.from_documents(
                documents=split_docs,
                embedding=embedding_model
            )
        else:
            self.vector_store.add_documents(split_docs)

        # Persist the FAISS index to disk
        self.vector_store.save_local(self._index_path())

        return len(split_docs)

    def load_from_json_file(self, file_path: str) -> int:
        """
        Load knowledge base from a JSON file.

        Args:
            file_path: Path to JSON file containing knowledge items

        Returns:
            Number of documents indexed
        """
        with open(file_path, 'r', encoding='utf-8') as f:
            knowledge_items = json.load(f)

        return self.ingest_knowledge_base(knowledge_items)

    def load_vector_store(self) -> bool:
        """
        Load an existing FAISS index from disk.

        Returns:
            True if loaded successfully, False otherwise
        """
        try:
            if os.path.exists(os.path.join(self._index_path(), "index.faiss")):
                embedding_model = get_embedding_model()
                self.vector_store = FAISS.load_local(
                    self._index_path(),
                    embeddings=embedding_model,
                    # Index is generated locally by this app, so it is trusted.
                    allow_dangerous_deserialization=True
                )
                return True
        except Exception as e:
            print(f"Error loading vector store: {e}")
        return False

    def search(self, query: str, k: int = 5, category_filter: Optional[str] = None) -> List[dict]:
        """
        Search the knowledge base for relevant documents.

        Args:
            query: Search query
            k: Number of results to return
            category_filter: Optional category to filter by

        Returns:
            List of relevant documents with scores
        """
        if not self.vector_store:
            if not self.load_vector_store():
                return []

        # Build metadata filter if a category is specified
        filter_dict = {"category": category_filter} if category_filter else None

        # Perform similarity search with normalized relevance scores
        results = self.vector_store.similarity_search_with_relevance_scores(
            query=query,
            k=k,
            filter=filter_dict
        )

        return [
            {
                "content": doc.page_content,
                "source": doc.metadata.get("source", "unknown"),
                "category": doc.metadata.get("category", "general"),
                "title": doc.metadata.get("title", ""),
                # Clamp to [0, 1] to satisfy downstream schema constraints
                "relevance_score": max(0.0, min(1.0, float(score)))
            }
            for doc, score in results
        ]

    def get_retriever(self, k: int = 5):
        """Get a LangChain retriever for the knowledge base."""
        if not self.vector_store:
            self.load_vector_store()

        if self.vector_store:
            return self.vector_store.as_retriever(search_kwargs={"k": k})
        return None


# Global instance
_kb_service: Optional[KnowledgeBaseService] = None


def get_knowledge_base_service() -> KnowledgeBaseService:
    """Get or create the knowledge base service singleton."""
    global _kb_service
    if _kb_service is None:
        _kb_service = KnowledgeBaseService()
    return _kb_service
