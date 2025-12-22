"""
Embeddings and Vector Store Module with Fallback Support

Features:
- Uses langchain-chroma (new package)
- Fallback embedding: Gemini  -> Local (sentence-transformers)
- Persistent index storage (manual_index/)
- Only builds index once, loads from disk if exists
- Graceful error handling per document
- Database-only fallback mode
"""

import sys
import os
import hashlib
import json
import logging
from pathlib import Path
from typing import List, Optional, Tuple
from datetime import datetime

sys.path.insert(0, str(Path(__file__).parent.parent))

from langchain_core.documents import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter
from core.config import settings

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Global instances
_embeddings = None
_vectorstore = None
_embedding_type = None  # Track which embedding is being used


class EmbeddingError(Exception):
    """Base exception for embedding errors"""
    pass


class QuotaExceededError(EmbeddingError):
    """Raised when API quota is exceeded"""
    pass


class NetworkError(EmbeddingError):
    """Raised for network-related errors"""
    pass


class IndexError(EmbeddingError):
    """Raised for index file errors"""
    pass


def get_manual_file_hash() -> str:
    """Get hash of manual file to detect changes"""
    manual_path = settings.manual_path
    if not manual_path.exists():
        return ""
    
    with open(manual_path, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()


def get_index_metadata_path() -> Path:
    """Get path to index metadata file"""
    return settings.chroma_persist_dir / "index_metadata.json"


def save_index_metadata(file_hash: str, embedding_type: str, doc_count: int):
    """Save metadata about the index"""
    metadata = {
        "file_hash": file_hash,
        "embedding_type": embedding_type,
        "doc_count": doc_count,
        "created_at": datetime.now().isoformat(),
        "manual_path": str(settings.manual_path),
    }
    
    metadata_path = get_index_metadata_path()
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2)
    
    logger.info(f"Index metadata saved: {metadata}")


def load_index_metadata() -> Optional[dict]:
    """Load index metadata if exists"""
    metadata_path = get_index_metadata_path()
    if not metadata_path.exists():
        return None
    
    try:
        with open(metadata_path, "r") as f:
            return json.load(f)
    except Exception as e:
        logger.warning(f"Failed to load index metadata: {e}")
        return None


def should_rebuild_index() -> Tuple[bool, str]:
    """
    Check if index needs to be rebuilt.
    Returns (should_rebuild, reason)
    """
    metadata = load_index_metadata()
    
    if metadata is None:
        return True, "No existing index found"
    
    # Check if manual file has changed
    current_hash = get_manual_file_hash()
    if current_hash != metadata.get("file_hash", ""):
        return True, "Manual file has changed"
    
    # Check if index directory exists
    index_dir = settings.chroma_persist_dir
    if not index_dir.exists():
        return True, "Index directory missing"
    
    # Check if chroma.sqlite3 exists (the main index file)
    chroma_db = index_dir / "chroma.sqlite3"
    if not chroma_db.exists():
        return True, "Chroma database file missing"
    
    return False, f"Using existing index (created: {metadata.get('created_at', 'unknown')})"


def get_gemini_embeddings():
    """Get Gemini embeddings (Priority 1)"""
    try:
        from langchain_google_genai import GoogleGenerativeAIEmbeddings
        
        embeddings = GoogleGenerativeAIEmbeddings(
            model=settings.embedding_model,
            google_api_key=settings.gemini_api_key,
        )
        
        # Test with a simple embedding
        test_result = embeddings.embed_query("test")
        if test_result:
            logger.info("Gemini embeddings initialized successfully")
            return embeddings, "gemini"
            
    except Exception as e:
        error_str = str(e)
        if "429" in error_str or "quota" in error_str.lower():
            logger.warning(f"Gemini quota exceeded: {e}")
            raise QuotaExceededError(f"Gemini quota exceeded: {e}")
        elif "network" in error_str.lower() or "connection" in error_str.lower():
            logger.warning(f"Gemini network error: {e}")
            raise NetworkError(f"Gemini network error: {e}")
        else:
            logger.warning(f"Gemini embeddings failed: {e}")
            raise EmbeddingError(f"Gemini embeddings failed: {e}")
    
    return None, None


def get_openai_embeddings():
    """Get OpenAI embeddings (Fallback 1)"""
    openai_key = os.getenv("OPENAI_API_KEY", "")
    if not openai_key:
        logger.info("OpenAI API key not configured, skipping")
        return None, None
    
    try:
        from langchain_openai import OpenAIEmbeddings
        
        embeddings = OpenAIEmbeddings(
            model="text-embedding-3-small",
            openai_api_key=openai_key,
        )
        
        # Test with a simple embedding
        test_result = embeddings.embed_query("test")
        if test_result:
            logger.info("OpenAI embeddings initialized successfully")
            return embeddings, "openai"
            
    except Exception as e:
        logger.warning(f"OpenAI embeddings failed: {e}")
    
    return None, None


def get_local_embeddings():
    """Get local sentence-transformers embeddings (Fallback 2)"""
    try:
        # Try new package first (langchain-huggingface)
        try:
            from langchain_huggingface import HuggingFaceEmbeddings
        except ImportError:
            from langchain_community.embeddings import HuggingFaceEmbeddings
        
        embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )
        
        # Test with a simple embedding
        test_result = embeddings.embed_query("test")
        if test_result:
            logger.info("Local HuggingFace embeddings initialized successfully")
            return embeddings, "local"
            
    except Exception as e:
        logger.warning(f"Local embeddings failed: {e}")
    
    return None, None


def get_embeddings_with_fallback():
    """
    Get embeddings with fallback chain:
    Gemini -> OpenAI -> Local (sentence-transformers)
    """
    global _embeddings, _embedding_type
    
    if _embeddings is not None:
        return _embeddings, _embedding_type
    
    errors = []
    
    # Try Gemini first
    try:
        embeddings, emb_type = get_gemini_embeddings()
        if embeddings:
            _embeddings = embeddings
            _embedding_type = emb_type
            return embeddings, emb_type
    except QuotaExceededError as e:
        errors.append(f"Gemini: {e}")
        logger.warning("Gemini quota exceeded, trying fallback...")
    except Exception as e:
        errors.append(f"Gemini: {e}")
    
    # Try OpenAI
    try:
        embeddings, emb_type = get_openai_embeddings()
        if embeddings:
            _embeddings = embeddings
            _embedding_type = emb_type
            return embeddings, emb_type
    except Exception as e:
        errors.append(f"OpenAI: {e}")
    
    # Try Local
    try:
        embeddings, emb_type = get_local_embeddings()
        if embeddings:
            _embeddings = embeddings
            _embedding_type = emb_type
            return embeddings, emb_type
    except Exception as e:
        errors.append(f"Local: {e}")
    
    # All failed
    error_msg = "All embedding providers failed:\n" + "\n".join(errors)
    logger.error(error_msg)
    return None, None


def get_embeddings():
    """Get embeddings instance (for backward compatibility)"""
    embeddings, _ = get_embeddings_with_fallback()
    return embeddings


def load_and_chunk_manual() -> List[Document]:
    """Load and chunk the manual document"""
    manual_path = settings.manual_path
    
    if not manual_path.exists():
        logger.warning(f"Manual file not found at {manual_path}")
        return []
    
    try:
        with open(manual_path, "r", encoding="utf-8") as f:
            content = f.read()
    except Exception as e:
        logger.error(f"Failed to read manual file: {e}")
        return []
    
    # Split by sections first
    sections = content.split("=" * 80)
    documents = []
    current_section = "General"
    
    for section in sections:
        section = section.strip()
        if not section:
            continue
        
        # Detect section header
        lines = section.split("\n")
        for line in lines[:3]:
            line = line.strip()
            if line and line[0].isdigit() and "." in line:
                current_section = line
                break
        
        # Create text splitter for this section
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
            separators=["\n\n", "\n", ". ", " "],
        )
        
        try:
            chunks = text_splitter.split_text(section)
            
            for chunk in chunks:
                doc = Document(
                    page_content=chunk,
                    metadata={
                        "source": "manual",
                        "section": current_section,
                        "type": "guide",
                    }
                )
                documents.append(doc)
        except Exception as e:
            logger.warning(f"Failed to chunk section '{current_section}': {e}")
            continue
    
    logger.info(f"Loaded {len(documents)} chunks from manual")
    return documents


def build_vectorstore_safe(documents: List[Document], embeddings, persist_dir: str) -> Optional["Chroma"]:
    """
    Build vectorstore with safe per-document error handling.
    If one document fails, skip it and continue.
    """
    try:
        from langchain_chroma import Chroma
    except ImportError:
        logger.error("langchain-chroma not installed. Run: pip install langchain-chroma")
        return None
    
    if not documents:
        logger.warning("No documents to index")
        return None
    
    if embeddings is None:
        logger.error("No embeddings available")
        return None
    
    # Process documents in batches with error handling
    successful_docs = []
    failed_docs = []
    
    batch_size = 10
    for i in range(0, len(documents), batch_size):
        batch = documents[i:i + batch_size]
        
        try:
            # Test embedding for this batch
            test_texts = [doc.page_content[:100] for doc in batch]
            embeddings.embed_documents(test_texts)
            successful_docs.extend(batch)
            
        except Exception as e:
            error_str = str(e)
            
            if "429" in error_str or "quota" in error_str.lower():
                logger.error(f"Quota exceeded during batch {i//batch_size + 1}. Stopping.")
                # Save what we have so far
                break
            else:
                logger.warning(f"Batch {i//batch_size + 1} failed: {e}. Trying individual docs...")
                
                # Try each document individually
                for doc in batch:
                    try:
                        embeddings.embed_documents([doc.page_content[:100]])
                        successful_docs.append(doc)
                    except Exception as doc_e:
                        failed_docs.append({
                            "section": doc.metadata.get("section", "unknown"),
                            "error": str(doc_e)[:100]
                        })
                        logger.warning(f"Skipped document from section '{doc.metadata.get('section')}': {doc_e}")
    
    if failed_docs:
        logger.warning(f"Failed to embed {len(failed_docs)} documents")
    
    if not successful_docs:
        logger.error("No documents were successfully processed")
        return None
    
    logger.info(f"Building vectorstore with {len(successful_docs)} documents...")
    
    try:
        vectorstore = Chroma.from_documents(
            documents=successful_docs,
            embedding=embeddings,
            collection_name="siwur_manual",
            persist_directory=persist_dir,
        )
        
        logger.info(f"Vectorstore built successfully with {len(successful_docs)} documents")
        return vectorstore
        
    except Exception as e:
        logger.error(f"Failed to build vectorstore: {e}")
        return None


def get_vectorstore(force_rebuild: bool = False) -> Optional["Chroma"]:
    """
    Get or create vectorstore with intelligent caching.
    - Only builds index once
    - Loads from disk if exists
    - Returns None if all embedding providers fail
    """
    global _vectorstore
    
    try:
        from langchain_chroma import Chroma
    except ImportError:
        logger.error("langchain-chroma not installed. Run: pip install langchain-chroma")
        return None
    
    persist_dir = str(settings.chroma_persist_dir)
    
    # Return cached instance if available
    if _vectorstore is not None and not force_rebuild:
        return _vectorstore
    
    # Check if we should rebuild
    should_rebuild, reason = should_rebuild_index()
    
    if not should_rebuild and not force_rebuild:
        logger.info(f"Loading existing vectorstore: {reason}")
        
        try:
            embeddings, emb_type = get_embeddings_with_fallback()
            if embeddings is None:
                logger.warning("No embeddings available, vectorstore will be unavailable")
                return None
            
            _vectorstore = Chroma(
                collection_name="siwur_manual",
                embedding_function=embeddings,
                persist_directory=persist_dir,
            )
            
            doc_count = _vectorstore._collection.count()
            logger.info(f"Vectorstore loaded with {doc_count} documents (embedding: {emb_type})")
            return _vectorstore
            
        except Exception as e:
            logger.error(f"Failed to load existing vectorstore: {e}")
            logger.info("Will attempt to rebuild...")
    
    # Need to build/rebuild
    logger.info(f"Building vectorstore: {reason}")
    
    # Get embeddings
    embeddings, emb_type = get_embeddings_with_fallback()
    if embeddings is None:
        logger.error("No embeddings available. Running in database-only mode.")
        return None
    
    # Load and chunk manual
    documents = load_and_chunk_manual()
    if not documents:
        logger.warning("No documents to index")
        return None
    
    # Build vectorstore safely
    _vectorstore = build_vectorstore_safe(documents, embeddings, persist_dir)
    
    if _vectorstore is not None:
        # Save metadata
        file_hash = get_manual_file_hash()
        doc_count = _vectorstore._collection.count()
        save_index_metadata(file_hash, emb_type, doc_count)
    
    return _vectorstore


def search_manual(query: str, k: int = 4) -> List[Document]:
    """
    Search manual with similarity search.
    Returns empty list if vectorstore unavailable.
    """
    vectorstore = get_vectorstore()
    
    if vectorstore is None:
        logger.warning("Vectorstore not available. Using fallback keyword search.")
        return fallback_keyword_search(query, k)
    
    try:
        results = vectorstore.similarity_search(query, k=k)
        return results
        
    except Exception as e:
        error_str = str(e)
        
        if "429" in error_str or "quota" in error_str.lower():
            logger.error(f"Quota exceeded during search: {e}")
        elif "network" in error_str.lower() or "connection" in error_str.lower():
            logger.error(f"Network error during search: {e}")
        else:
            logger.error(f"Search error: {e}")
        
        logger.info("Falling back to keyword search")
        return fallback_keyword_search(query, k)


def fallback_keyword_search(query: str, k: int = 4) -> List[Document]:
    """
    Fallback keyword-based search when vectorstore is unavailable.
    Simple but effective for basic queries.
    """
    manual_path = settings.manual_path
    
    if not manual_path.exists():
        return []
    
    try:
        with open(manual_path, "r", encoding="utf-8") as f:
            content = f.read()
    except Exception as e:
        logger.error(f"Failed to read manual for fallback search: {e}")
        return []
    
    # Split into sections
    sections = content.split("=" * 80)
    query_words = set(query.lower().split())
    
    # Remove common words
    stopwords = {"yang", "dan", "di", "ke", "dari", "untuk", "dengan", "adalah", 
                 "ini", "itu", "ada", "tidak", "apa", "bagaimana", "berapa", "siapa"}
    query_words -= stopwords
    
    # Score sections by keyword match
    scored_sections = []
    for section in sections:
        section = section.strip()
        if not section:
            continue
        
        section_lower = section.lower()
        score = sum(1 for word in query_words if word in section_lower)
        
        if score > 0:
            # Extract section title
            lines = section.split("\n")
            title = "General"
            for line in lines[:3]:
                line = line.strip()
                if line and (line[0].isdigit() or line.isupper()):
                    title = line[:50]
                    break
            
            scored_sections.append((score, section[:1000], title))
    
    # Sort by score and return top k
    scored_sections.sort(reverse=True, key=lambda x: x[0])
    
    results = []
    for score, content, title in scored_sections[:k]:
        doc = Document(
            page_content=content,
            metadata={
                "source": "manual_keyword_search",
                "section": title,
                "score": score,
            }
        )
        results.append(doc)
    
    if results:
        logger.info(f"Fallback keyword search returned {len(results)} results")
    
    return results


def add_documents_to_vectorstore(documents: List[Document]):
    """Add new documents to vectorstore"""
    vectorstore = get_vectorstore()
    
    if vectorstore is None:
        logger.error("Cannot add documents: vectorstore not available")
        return
    
    try:
        vectorstore.add_documents(documents)
        logger.info(f"Added {len(documents)} documents to vectorstore")
    except Exception as e:
        logger.error(f"Failed to add documents: {e}")


def get_vectorstore_status() -> dict:
    """Get status information about the vectorstore"""
    metadata = load_index_metadata()
    
    status = {
        "available": False,
        "embedding_type": None,
        "document_count": 0,
        "created_at": None,
        "manual_hash": get_manual_file_hash(),
        "index_path": str(settings.chroma_persist_dir),
    }
    
    if metadata:
        status.update({
            "created_at": metadata.get("created_at"),
            "embedding_type": metadata.get("embedding_type"),
            "document_count": metadata.get("doc_count", 0),
            "indexed_hash": metadata.get("file_hash"),
        })
    
    # Check if vectorstore is actually available
    try:
        vs = get_vectorstore()
        if vs:
            status["available"] = True
            status["document_count"] = vs._collection.count()
    except Exception as e:
        status["error"] = str(e)
    
    return status
