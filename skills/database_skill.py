import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from typing import List, Dict, Any, Optional
from langchain_core.documents import Document
from skills.base import BaseSkill
from core.database import execute_query, QUERY_TEMPLATES, get_context_from_db
import re
import logging

logger = logging.getLogger(__name__)


class ProductSearcher:
    """Semantic search for products using embeddings"""
    
    def __init__(self):
        self._embeddings = None
        self._product_index = None
        self._products_data = None
    
    def _get_embeddings(self):
        """Get embeddings instance with fallback"""
        if self._embeddings is not None:
            return self._embeddings
        
        try:
            # Try HuggingFace local embeddings (fast and free)
            try:
                from langchain_huggingface import HuggingFaceEmbeddings
            except ImportError:
                from langchain_community.embeddings import HuggingFaceEmbeddings
            
            self._embeddings = HuggingFaceEmbeddings(
                model_name="sentence-transformers/all-MiniLM-L6-v2",
                model_kwargs={"device": "cpu"},
                encode_kwargs={"normalize_embeddings": True},
            )
            logger.info("Product embeddings initialized (HuggingFace)")
            return self._embeddings
        except Exception as e:
            logger.warning(f"Failed to initialize embeddings: {e}")
            return None
    
    def _load_products(self, toko_id: int) -> List[Dict]:
        """Load products from database"""
        query = """
            SELECT 
                b.id,
                b.kode_barang,
                b.nama_barang,
                jb.nama_jenis_barang as kategori,
                COALESCE(gs.jumlah, 0) as stok,
                s.nama_satuan as satuan,
                COALESCE(g.nama_gudang, 'Unknown') as gudang
            FROM barang b
            JOIN jenis_barang jb ON b.jenis_barang_id = jb.id
            JOIN satuan s ON b.satuan_terkecil_id = s.id
            LEFT JOIN gudang_stock gs ON b.id = gs.barang_id
            LEFT JOIN gudang g ON gs.gudang_id = g.id
            WHERE b.toko_id = :toko_id
            ORDER BY b.nama_barang
        """
        return execute_query(query, {"toko_id": toko_id})
    
    def _build_index(self, toko_id: int):
        """Build product embedding index"""
        embeddings = self._get_embeddings()
        if embeddings is None:
            return
        
        self._products_data = self._load_products(toko_id)
        if not self._products_data:
            return
        
        # Create searchable text for each product
        product_texts = []
        for p in self._products_data:
            # Combine name, code, and category for better matching
            text = f"{p['nama_barang']} {p['kode_barang']} {p['kategori']}"
            product_texts.append(text)
        
        # Generate embeddings
        try:
            self._product_index = embeddings.embed_documents(product_texts)
            logger.info(f"Product index built with {len(self._product_index)} products")
        except Exception as e:
            logger.error(f"Failed to build product index: {e}")
            self._product_index = None
    
    def search(self, query: str, toko_id: int, top_k: int = 5) -> List[Dict]:
        """
        Search for relevant products using semantic similarity
        
        Returns list of matching products with stock info
        """
        # Rebuild index if needed
        if self._product_index is None or self._products_data is None:
            self._build_index(toko_id)
        
        if self._product_index is None or self._products_data is None:
            logger.warning("Product index not available, using keyword fallback")
            return self._keyword_search(query, toko_id, top_k)
        
        embeddings = self._get_embeddings()
        if embeddings is None:
            return self._keyword_search(query, toko_id, top_k)
        
        try:
            # Embed the query
            query_embedding = embeddings.embed_query(query)
            
            # Calculate cosine similarity
            import numpy as np
            query_vec = np.array(query_embedding)
            
            similarities = []
            for i, prod_emb in enumerate(self._product_index):
                prod_vec = np.array(prod_emb)
                # Cosine similarity
                sim = np.dot(query_vec, prod_vec) / (np.linalg.norm(query_vec) * np.linalg.norm(prod_vec))
                similarities.append((i, sim))
            
            # Sort by similarity (descending)
            similarities.sort(key=lambda x: x[1], reverse=True)
            
            # Return top_k products
            results = []
            for idx, score in similarities[:top_k]:
                product = self._products_data[idx].copy()
                product['similarity_score'] = float(score)
                results.append(product)
            
            logger.info(f"Semantic search found {len(results)} products (top score: {results[0]['similarity_score']:.3f})")
            return results
            
        except Exception as e:
            logger.error(f"Semantic search failed: {e}")
            return self._keyword_search(query, toko_id, top_k)
    
    def _keyword_search(self, query: str, toko_id: int, top_k: int = 5) -> List[Dict]:
        """Fallback keyword-based search"""
        if self._products_data is None:
            self._products_data = self._load_products(toko_id)
        
        if not self._products_data:
            return []
        
        query_lower = query.lower()
        query_words = set(query_lower.split())
        
        # Remove common words
        stopwords = {"berapa", "stok", "stock", "apa", "bagaimana", "saat", "ini", 
                     "sekarang", "yang", "dan", "di", "ke", "dari"}
        query_words -= stopwords
        
        # Score products
        scored = []
        for product in self._products_data:
            name_lower = product['nama_barang'].lower()
            code_lower = product['kode_barang'].lower()
            category_lower = product['kategori'].lower()
            
            score = 0
            for word in query_words:
                if word in name_lower:
                    score += 3  # Name match is most important
                if word in code_lower:
                    score += 2
                if word in category_lower:
                    score += 1
            
            if score > 0:
                product_copy = product.copy()
                product_copy['similarity_score'] = score / 10.0  # Normalize
                scored.append(product_copy)
        
        # Sort by score
        scored.sort(key=lambda x: x['similarity_score'], reverse=True)
        return scored[:top_k]


# Global product searcher instance
_product_searcher = None

def get_product_searcher() -> ProductSearcher:
    global _product_searcher
    if _product_searcher is None:
        _product_searcher = ProductSearcher()
    return _product_searcher


class DatabaseSkill(BaseSkill):
    """Skill for retrieving context from database with semantic product search"""
    
    name = "database"
    description = "Retrieve real-time data from database (stock, transactions, customers, etc)"
    keywords = [
        "stok", "stock", "barang", "produk", "item", "harga",
        "supplier", "pemasok", "customer", "pelanggan",
        "penjualan", "jual", "pembelian", "beli",
        "transaksi", "gudang", "warehouse", "kategori",
        "toko", "berapa", "jumlah", "total", "daftar", "list",
        "siapa", "apa", "mana", "kapan"
    ]
    
    # Mapping keywords to query types
    QUERY_MAPPING = {
        "supplier": ["suppliers"],
        "pemasok": ["suppliers"],
        "customer": ["customers"],
        "pelanggan": ["customers"],
        "kategori": ["categories"],
        "jenis": ["categories"],
        "gudang": ["warehouses"],
        "warehouse": ["warehouses"],
        "penjualan": ["recent_sales", "sales_summary"],
        "jual": ["recent_sales", "sales_summary"],
        "laku": ["top_selling_products"],
        "terlaris": ["top_selling_products"],
        "pembelian": ["recent_purchases"],
        "beli": ["recent_purchases"],
        "profit": ["profit_summary"],
        "keuntungan": ["profit_summary"],
        "toko": ["toko_info"],
    }
    
    # Keywords that indicate specific product query (use semantic search)
    PRODUCT_SPECIFIC_KEYWORDS = [
        "indomie", "mie", "beras", "gula", "minyak", "rokok", "aqua", 
        "kopi", "teh", "sabun", "shampo", "deterjen", "tepung", "susu",
        "snack", "bumbu", "kecap", "sambal", "margarin"
    ]
    
    def __init__(self):
        super().__init__()
        self.product_searcher = get_product_searcher()
    
    def _is_specific_product_query(self, question: str) -> bool:
        """Check if question is asking about specific product(s)"""
        question_lower = question.lower()
        
        # Check for specific product keywords
        for keyword in self.PRODUCT_SPECIFIC_KEYWORDS:
            if keyword in question_lower:
                return True
        
        # Check for patterns like "stok [product name]"
        patterns = [
            r"stok\s+\w+",
            r"stock\s+\w+",
            r"berapa\s+stok\s+\w+",
            r"jumlah\s+\w+\s+(di|dalam)",
        ]
        for pattern in patterns:
            if re.search(pattern, question_lower):
                # Make sure it's not asking for ALL stock
                if "semua" not in question_lower and "seluruh" not in question_lower:
                    return True
        
        return False
    
    def _is_all_stock_query(self, question: str) -> bool:
        """Check if question is asking for all stock"""
        question_lower = question.lower()
        all_keywords = ["semua", "seluruh", "daftar", "list", "total item", "total barang"]
        return any(kw in question_lower for kw in all_keywords)
    
    def _is_low_stock_query(self, question: str) -> bool:
        """Check if question is asking about low stock"""
        question_lower = question.lower()
        low_stock_keywords = ["rendah", "menipis", "habis", "kurang", "di bawah", "dibawah", "<"]
        return any(kw in question_lower for kw in low_stock_keywords)
    
    def _detect_query_types(self, question: str) -> List[str]:
        """Detect which queries to run based on question"""
        question_lower = question.lower()
        query_types = set()
        
        for keyword, queries in self.QUERY_MAPPING.items():
            if keyword in question_lower:
                query_types.update(queries)
        
        return list(query_types) if query_types else []
    
    def _extract_search_term(self, question: str) -> Optional[str]:
        """Extract product name or search term from question"""
        patterns = [
            r"stok\s+(.+?)(?:\s+saat ini|\s+sekarang|$|\?)",
            r"stock\s+(.+?)(?:\s+saat ini|\s+sekarang|$|\?)",
            r"berapa\s+(?:stok\s+)?(.+?)(?:\s+yang|\s+ada|$|\?)",
            r"jumlah\s+(.+?)(?:\s+di|\s+dalam|$|\?)",
        ]
        
        question_lower = question.lower()
        for pattern in patterns:
            match = re.search(pattern, question_lower)
            if match:
                term = match.group(1).strip()
                # Clean up common words
                term = re.sub(r'\b(saat|ini|sekarang|yang|ada)\b', '', term).strip()
                if term:
                    return term
        
        return None
    
    def retrieve(self, question: str, toko_id: int, **kwargs) -> List[Document]:
        """Retrieve data from database based on question with smart product search"""
        documents = []
        
        # === SMART PRODUCT RETRIEVAL ===
        # Check if this is a specific product query
        if self._is_specific_product_query(question) and not self._is_all_stock_query(question):
            logger.info("Detected specific product query - using semantic search")
            
            # Use semantic search to find relevant products
            search_term = self._extract_search_term(question) or question
            matching_products = self.product_searcher.search(search_term, toko_id, top_k=5)
            
            if matching_products:
                # Dynamic threshold based on top score
                top_score = matching_products[0].get('similarity_score', 0)
                
                # If top score is high (>0.5), be more strict - keep only close matches
                if top_score > 0.5:
                    threshold = top_score * 0.75  # Keep only products within 75% of top score
                else:
                    threshold = 0.3
                
                relevant_products = [p for p in matching_products if p.get('similarity_score', 0) >= threshold]
                
                # Limit to top 3 for specific queries
                relevant_products = relevant_products[:3]
                
                if relevant_products:
                    doc = Document(
                        page_content=self._format_product_results(relevant_products),
                        metadata={
                            "source": "database",
                            "query_type": "semantic_product_search",
                            "toko_id": toko_id,
                            "row_count": len(relevant_products),
                            "search_term": search_term,
                        }
                    )
                    documents.append(doc)
                    logger.info(f"Semantic search returned {len(relevant_products)} relevant products")
                    
                    # Return early - semantic search is sufficient for specific product queries
                    return documents
        
        # === LOW STOCK QUERY ===
        elif self._is_low_stock_query(question):
            try:
                results = execute_query(QUERY_TEMPLATES["low_stock"], {"toko_id": toko_id})
                if results:
                    doc = Document(
                        page_content=self._format_results("low_stock", results),
                        metadata={
                            "source": "database",
                            "query_type": "low_stock",
                            "toko_id": toko_id,
                            "row_count": len(results),
                        }
                    )
                    documents.append(doc)
            except Exception as e:
                logger.error(f"Error executing low_stock query: {e}")
        
        # === ALL STOCK QUERY ===
        elif self._is_all_stock_query(question) or "stok" in question.lower():
            try:
                results = execute_query(QUERY_TEMPLATES["stock_info"], {"toko_id": toko_id})
                if results:
                    doc = Document(
                        page_content=self._format_results("stock_info", results),
                        metadata={
                            "source": "database",
                            "query_type": "stock_info",
                            "toko_id": toko_id,
                            "row_count": len(results),
                        }
                    )
                    documents.append(doc)
            except Exception as e:
                logger.error(f"Error executing stock_info query: {e}")
        
        # === OTHER QUERIES (supplier, customer, toko, etc) ===
        query_types = self._detect_query_types(question)
        for query_type in query_types:
            try:
                params = {"toko_id": toko_id}
                
                if query_type in ["item_pairs_frequency", "transaction_baskets"]:
                    params["days"] = 90
                
                results = execute_query(QUERY_TEMPLATES[query_type], params)
                
                if results:
                    doc = Document(
                        page_content=self._format_results(query_type, results),
                        metadata={
                            "source": "database",
                            "query_type": query_type,
                            "toko_id": toko_id,
                            "row_count": len(results),
                        }
                    )
                    documents.append(doc)
                    
            except Exception as e:
                logger.error(f"Error executing {query_type}: {e}")
                continue
        
        # Default: toko_info if nothing else
        if not documents:
            try:
                results = execute_query(QUERY_TEMPLATES["toko_info"], {"toko_id": toko_id})
                if results:
                    doc = Document(
                        page_content=self._format_results("toko_info", results),
                        metadata={
                            "source": "database",
                            "query_type": "toko_info",
                            "toko_id": toko_id,
                            "row_count": len(results),
                        }
                    )
                    documents.append(doc)
            except Exception as e:
                logger.error(f"Error executing toko_info: {e}")
        
        return documents
    
    def _format_product_results(self, products: List[Dict]) -> str:
        """Format semantic search product results"""
        lines = ["## Informasi Stok Produk\n"]
        
        for p in products:
            score = p.get('similarity_score', 0)
            lines.append(
                f"- **{p['nama_barang']}** (Kode: {p['kode_barang']}): "
                f"Stok {p['stok']} {p['satuan']} di {p['gudang']} "
                f"[Kategori: {p['kategori']}]"
            )
        
        return "\n".join(lines)
    
    def _format_results(self, query_type: str, results: List[Dict]) -> str:
        """Format query results into readable text"""
        if not results:
            return f"Tidak ada data {query_type} ditemukan."
        
        titles = {
            "stock_info": "Informasi Stok Barang",
            "low_stock": "Barang dengan Stok Rendah (<50)",
            "suppliers": "Daftar Supplier/Pemasok",
            "customers": "Daftar Customer/Pelanggan",
            "categories": "Kategori Barang",
            "warehouses": "Daftar Gudang",
            "recent_sales": "Transaksi Penjualan Terbaru",
            "recent_purchases": "Transaksi Pembelian Terbaru",
            "top_selling_products": "Produk Terlaris (30 hari terakhir)",
            "sales_summary": "Ringkasan Penjualan (30 hari terakhir)",
            "profit_summary": "Ringkasan Keuntungan (30 hari terakhir)",
            "search_product": "Hasil Pencarian Produk",
            "toko_info": "Informasi Toko",
        }
        
        title = titles.get(query_type, query_type.replace("_", " ").title())
        lines = [f"## {title}\n"]
        
        if query_type == "stock_info":
            for row in results:
                lines.append(
                    f"- **{row['nama_barang']}** (Kode: {row['kode_barang']}): "
                    f"Stok {row['stok']} {row['satuan']} di {row['gudang']} "
                    f"[Kategori: {row['kategori']}]"
                )
        
        elif query_type == "low_stock":
            for row in results:
                lines.append(
                    f"- **{row['nama_barang']}** (Kode: {row['kode_barang']}): "
                    f"Stok tersisa {row['stok']} {row['satuan']} ⚠️"
                )
        
        elif query_type in ["suppliers", "customers"]:
            key_name = "nama_supplier" if query_type == "suppliers" else "nama_customer"
            for row in results:
                name = row.get(key_name, "Unknown")
                alamat = row.get("alamat", "-")
                no_hp = row.get("no_hp", "-")
                lines.append(f"- **{name}**: Alamat: {alamat}, Telp: {no_hp}")
        
        elif query_type == "categories":
            for row in results:
                lines.append(f"- **{row['kategori']}**: {row['jumlah_produk']} produk")
        
        elif query_type == "warehouses":
            for row in results:
                lines.append(
                    f"- **{row['nama_gudang']}**: {row['jumlah_item']} jenis item, "
                    f"Total stok: {row['total_stok']}"
                )
        
        elif query_type == "recent_sales":
            for row in results:
                lines.append(
                    f"- {row['nomor_penjualan']} ({row['tanggal_penjualan']}): "
                    f"{row['nama_customer']} - Rp {row['total_harga']:,.0f} [{row['status']}]"
                )
        
        elif query_type == "top_selling_products":
            for i, row in enumerate(results, 1):
                lines.append(
                    f"{i}. **{row['nama_barang']}**: Terjual {row['total_terjual']} unit "
                    f"(Rp {row['total_nilai']:,.0f}) dari {row['jumlah_transaksi']} transaksi"
                )
        
        elif query_type == "sales_summary":
            row = results[0]
            lines.append(f"- Total Transaksi: {row['total_transaksi']}")
            lines.append(f"- Total Penjualan: Rp {row['total_penjualan']:,.0f}")
            lines.append(f"- Rata-rata per Transaksi: Rp {row['rata_rata_transaksi']:,.0f}")
        
        elif query_type == "profit_summary":
            row = results[0]
            lines.append(f"- Total Penjualan: Rp {row['total_penjualan']:,.0f}")
            lines.append(f"- Total Profit: Rp {row['total_profit']:,.0f}")
            margin = row['margin_persen'] or 0
            lines.append(f"- Margin Keuntungan: {margin:.1f}%")
        
        elif query_type == "toko_info":
            row = results[0]
            lines.append(f"- Nama Toko: **{row['nama_toko']}**")
            lines.append(f"- Alamat: {row.get('alamat_toko', '-')}")
        
        else:
            for row in results:
                items = ", ".join(f"{k}: {v}" for k, v in row.items())
                lines.append(f"- {items}")
        
        return "\n".join(lines)
    
    def format_context(self, documents: List[Document]) -> str:
        """Format documents into context string"""
        if not documents:
            return "Tidak ada data yang ditemukan dari database."
        
        context_parts = []
        for doc in documents:
            context_parts.append(doc.page_content)
        
        return "\n\n".join(context_parts)
