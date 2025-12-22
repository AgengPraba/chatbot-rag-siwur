#!/usr/bin/env python3
"""
ChromaDB HTTP Server untuk Chroma UI
=====================================
Menjalankan ChromaDB sebagai HTTP server agar bisa diakses oleh Chroma UI.

Cara menjalankan:
    cd ai_service
    source ../venv/bin/activate
    python chroma_server.py

Kemudian buka :
http://localhost:60080/api/v1/collections/siwur_manual/get?include=documents,metadatas,embeddings

"""

import sys
from pathlib import Path
from typing import Optional, List, Dict, Any

# Add parent to path for imports
sys.path.insert(0, str(Path(__file__).parent))

import chromadb
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import uvicorn

# Konfigurasi
PERSIST_DIR = str(Path(__file__).parent / "manual_index")
HOST = "0.0.0.0"
PORT = 60080

# Initialize ChromaDB client
client = chromadb.PersistentClient(path=PERSIST_DIR)

# FastAPI app
app = FastAPI(title="ChromaDB Server - SIWUR", version="1.0.0")

# Enable CORS for Chroma UI
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Pydantic Models
class Collection(BaseModel):
    name: str
    id: str
    metadata: Optional[Dict] = None

class QueryRequest(BaseModel):
    query_embeddings: Optional[List[List[float]]] = None
    query_texts: Optional[List[str]] = None
    n_results: int = 10
    where: Optional[Dict] = None
    include: List[str] = ["documents", "metadatas", "distances"]

class AddRequest(BaseModel):
    ids: List[str]
    embeddings: Optional[List[List[float]]] = None
    documents: Optional[List[str]] = None
    metadatas: Optional[List[Dict]] = None

# API Endpoints
@app.get("/api/v1/heartbeat")
async def heartbeat():
    return {"nanosecond heartbeat": client.heartbeat()}

@app.get("/api/v1/version")
async def version():
    return chromadb.__version__

@app.get("/api/v1/collections")
async def list_collections():
    collections = client.list_collections()
    return [{"name": c.name, "id": str(c.id), "metadata": c.metadata} for c in collections]

@app.get("/api/v1/collections/{collection_name}")
async def get_collection(collection_name: str):
    try:
        collection = client.get_collection(collection_name)
        return {
            "name": collection.name,
            "id": str(collection.id),
            "metadata": collection.metadata,
            "count": collection.count()
        }
    except Exception as e:
        raise HTTPException(status_code=404, detail=str(e))

@app.get("/api/v1/collections/{collection_name}/count")
async def collection_count(collection_name: str):
    try:
        collection = client.get_collection(collection_name)
        return collection.count()
    except Exception as e:
        raise HTTPException(status_code=404, detail=str(e))

class GetRequest(BaseModel):
    ids: Optional[List[str]] = None
    where: Optional[Dict] = None
    limit: Optional[int] = 100
    offset: Optional[int] = 0
    include: Optional[List[str]] = ["documents", "metadatas"]

@app.get("/api/v1/collections/{collection_name}/get")
async def get_documents(
    collection_name: str,
    limit: int = 100,
    offset: int = 0,
    include: str = "documents,metadatas"  # Jangan include embeddings di default
):
    try:
        collection = client.get_collection(collection_name)
        include_list = [i.strip() for i in include.split(",") if i.strip() in ["documents", "metadatas", "embeddings"]]
        if not include_list:
            include_list = ["documents", "metadatas"]
        
        result = collection.get(
            limit=limit,
            offset=offset,
            include=include_list
        )
        
        # Konversi embeddings ke list jika ada
        if "embeddings" in result and result["embeddings"] is not None:
            embeddings = result["embeddings"]
            if hasattr(embeddings, '__len__') and len(embeddings) > 0:
                result["embeddings"] = [
                    emb.tolist() if hasattr(emb, 'tolist') else list(emb)
                    for emb in embeddings
                ]
        
        return result
    except Exception as e:
        raise HTTPException(status_code=404, detail=str(e))

@app.post("/api/v1/collections/{collection_name}/get")
async def get_documents_post(collection_name: str, request: GetRequest = None):
    try:
        collection = client.get_collection(collection_name)
        
        if request is None:
            request = GetRequest()
        
        valid_includes = ["documents", "metadatas", "embeddings"]
        include_list = [i for i in (request.include or ["documents", "metadatas"]) if i in valid_includes]
        if not include_list:
            include_list = ["documents", "metadatas"]
        
        result = collection.get(
            ids=request.ids,
            where=request.where,
            limit=request.limit or 100,
            offset=request.offset or 0,
            include=include_list
        )
        
        # Konversi embeddings ke list jika ada
        if "embeddings" in result and result["embeddings"] is not None:
            embeddings = result["embeddings"]
            if hasattr(embeddings, '__len__') and len(embeddings) > 0:
                result["embeddings"] = [
                    emb.tolist() if hasattr(emb, 'tolist') else list(emb)
                    for emb in embeddings
                ]
        
        return result
    except Exception as e:
        raise HTTPException(status_code=404, detail=str(e))


@app.post("/api/v1/collections/{collection_name}/query")
async def query_collection(collection_name: str, request: QueryRequest):
    try:
        collection = client.get_collection(collection_name)
        result = collection.query(
            query_texts=request.query_texts,
            n_results=request.n_results,
            where=request.where,
            include=request.include
        )
        
        # Konversi embeddings ke list jika ada
        if "embeddings" in result and result["embeddings"] is not None:
            embeddings = result["embeddings"]
            if hasattr(embeddings, '__len__') and len(embeddings) > 0:
                result["embeddings"] = [
                    [emb.tolist() if hasattr(emb, 'tolist') else list(emb) for emb in batch]
                    for batch in embeddings
                ]
        
        return result
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
    
@app.delete("/api/v1/collections/{collection_name}")
async def delete_collection(collection_name: str):
    try:
        client.delete_collection(collection_name)
        return {"status": "deleted"}
    except Exception as e:
        raise HTTPException(status_code=404, detail=str(e))

def print_banner():
    print("=" * 60)
    print("ChromaDB HTTP Server untuk SIWUR Chatbot")
    print("=" * 60)
    print(f"\nPersist Directory: {PERSIST_DIR}")
    print(f"Server URL: http://localhost:{PORT}")
    print("\n" + "-" * 60)
    print("CARA MENGGUNAKAN CHROMA UI:")
    print("-" * 60)
    print("1. Buka browser: https://chroma-ui.vercel.app/")
    print(f"2. Masukkan Host: http://localhost:{PORT}")
    print("3. Klik 'Connect'")
    print("4. Pilih collection 'siwur_manual' untuk melihat data")
    print("-" * 60)
    
    # Show collection info
    print("\n" + "-" * 60)
    print("COLLECTIONS TERSEDIA:")
    print("-" * 60)
    collections = client.list_collections()
    for c in collections:
        count = client.get_collection(c.name).count()
        print(f"  - {c.name}: {count} documents")
    print("-" * 60)
    
    print("\nTekan Ctrl+C untuk menghentikan server")
    print("=" * 60 + "\n")

def main():
    print_banner()
    uvicorn.run(app, host=HOST, port=PORT, log_level="info")

if __name__ == "__main__":
    main()
