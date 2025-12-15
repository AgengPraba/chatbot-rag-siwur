import sys
from pathlib import Path

# Add current directory to path for imports
sys.path.insert(0, str(Path(__file__).parent))

from fastapi import FastAPI, HTTPException, Depends
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Optional, List, Dict, Any
import uvicorn
from datetime import datetime

from core.config import settings
from core.adaptive_rag import get_adaptive_rag, AdaptiveRAG
from core.embeddings import get_vectorstore, get_vectorstore_status
from skills import AnalyticsSkill
import logging

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="SIWUR AI Chatbot API",
    description="RAG-based chatbot for SIWUR (Sistem Informasi Wirausaha)",
    version="1.0.0",
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Request/Response models
class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=1000, description="User question")
    toko_id: Optional[int] = Field(None, description="Store ID for context")
    tenant_id: Optional[str] = Field(None, description="Store ID as string (alias for toko_id)")
    user_id: Optional[int] = Field(None, description="User ID (optional)")
    conversation_id: Optional[str] = Field(None, description="Conversation ID for history")
    
    def get_toko_id(self) -> int:
        """Get toko_id from either toko_id or tenant_id field"""
        if self.toko_id is not None:
            return self.toko_id
        if self.tenant_id is not None:
            return int(self.tenant_id)
        return 1  # Default toko_id

class ChatResponse(BaseModel):
    success: bool
    answer: str
    datasource: str
    documents_count: int
    processing_time_ms: int
    routing_reason: Optional[str] = None

class HealthResponse(BaseModel):
    status: str
    timestamp: str
    version: str

class MBARequest(BaseModel):
    toko_id: int = Field(..., description="Store ID")
    days: int = Field(90, description="Days to analyze")

class MBAResponse(BaseModel):
    success: bool
    data: Dict[str, Any]

# Dependency
def get_rag() -> AdaptiveRAG:
    return get_adaptive_rag()

# Routes
@app.get("/", response_model=HealthResponse)
async def root():
    """Health check endpoint"""
    return HealthResponse(
        status="healthy",
        timestamp=datetime.now().isoformat(),
        version="1.0.0"
    )

@app.get("/health", response_model=HealthResponse)
async def health():
    """Health check endpoint"""
    return HealthResponse(
        status="healthy",
        timestamp=datetime.now().isoformat(),
        version="1.0.0"
    )

@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest, rag: AdaptiveRAG = Depends(get_rag)):
    """Main chat endpoint"""
    start_time = datetime.now()
    
    try:
        # Get toko_id from request (supports both toko_id and tenant_id)
        toko_id = request.get_toko_id()
        
        # Run RAG pipeline
        result = rag.run(
            question=request.question,
            toko_id=toko_id
        )
        
        processing_time = int((datetime.now() - start_time).total_seconds() * 1000)
        
        return ChatResponse(
            success=True,
            answer=result["answer"],
            datasource=result["datasource"],
            documents_count=result["documents_count"],
            processing_time_ms=processing_time,
            routing_reason=result.get("routing_reason"),
        )
        
    except Exception as e:
        processing_time = int((datetime.now() - start_time).total_seconds() * 1000)
        raise HTTPException(
            status_code=500,
            detail={
                "success": False,
                "error": str(e),
                "processing_time_ms": processing_time,
            }
        )

@app.post("/mba", response_model=MBAResponse)
async def market_basket_analysis(request: MBARequest):
    """Run Market Basket Analysis"""
    try:
        analytics = AnalyticsSkill()
        result = analytics.run_full_mba(request.toko_id)
        
        return MBAResponse(
            success="error" not in result,
            data=result
        )
        
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail={"error": str(e)}
        )

@app.post("/rebuild-index")
async def rebuild_index():
    """Rebuild vector store index (force rebuild)"""
    try:
        logger.info("Force rebuilding vectorstore index...")
        vectorstore = get_vectorstore(force_rebuild=True)
        
        if vectorstore is None:
            return {
                "success": False,
                "message": "Failed to rebuild index. Check logs for details.",
                "fallback_mode": "database-only"
            }
        
        count = vectorstore._collection.count()
        
        return {
            "success": True,
            "message": f"Index rebuilt with {count} documents"
        }
        
    except Exception as e:
        logger.error(f"Rebuild index error: {e}")
        raise HTTPException(
            status_code=500,
            detail={"error": str(e)}
        )

@app.get("/stats")
async def get_stats():
    """Get detailed system statistics"""
    try:
        # Get vectorstore status
        vs_status = get_vectorstore_status()
        
        return {
            "vectorstore": vs_status,
            "model": settings.gemini_model,
            "embedding_model": settings.embedding_model,
            "database": {
                "host": settings.db_host,
                "name": settings.db_name,
            },
            "settings": {
                "chunk_size": settings.chunk_size,
                "retrieval_k": settings.retrieval_k,
            }
        }
        
    except Exception as e:
        logger.error(f"Stats error: {e}")
        return {
            "error": str(e)
        }

@app.get("/index-status")
async def get_index_status():
    """Get detailed vectorstore index status"""
    try:
        status = get_vectorstore_status()
        return status
    except Exception as e:
        return {"error": str(e)}

from contextlib import asynccontextmanager

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifespan event handler (replaces deprecated on_event)"""
    # Startup
    logger.info("=" * 50)
    logger.info("SIWUR AI Chatbot Starting...")
    logger.info("=" * 50)
    
    # Check index status (don't rebuild, just check)
    status = get_vectorstore_status()
    if status.get("available"):
        logger.info(f"Vectorstore available: {status.get('document_count')} documents")
        logger.info(f"Embedding type: {status.get('embedding_type')}")
    else:
        logger.info("Vectorstore not built yet. Will build on first request or use fallback.")
    
    logger.info(f"API docs: http://127.0.0.1:8001/docs")
    logger.info("=" * 50)
    
    yield  # Server is running
    
    # Shutdown
    logger.info("SIWUR AI Chatbot shutting down...")

# Update app with lifespan
app.router.lifespan_context = lifespan

if __name__ == "__main__":
    uvicorn.run(
        "app:app",
        host="127.0.0.1",
        port=8001,
        reload=True,
    )
