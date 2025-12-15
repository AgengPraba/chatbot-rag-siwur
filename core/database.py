import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from sqlalchemy import create_engine, text
from sqlalchemy.pool import QueuePool
from contextlib import contextmanager
from typing import List, Dict, Any, Optional
import pandas as pd
from core.config import settings

engine = None

def get_engine():
    global engine
    if engine is None:
        engine = create_engine(
            settings.database_url,
            poolclass=QueuePool,
            pool_size=5,
            max_overflow=10,
            pool_pre_ping=True,
        )
    return engine

@contextmanager
def get_db_connection():
    """Get database connection context manager"""
    eng = get_engine()
    conn = eng.connect()
    try:
        yield conn
    finally:
        conn.close()

def execute_query(query: str, params: Optional[Dict] = None) -> List[Dict[str, Any]]:
    """Execute query and return results as list of dicts"""
    with get_db_connection() as conn:
        result = conn.execute(text(query), params or {})
        columns = result.keys()
        rows = result.fetchall()
        return [dict(zip(columns, row)) for row in rows]

def execute_query_df(query: str, params: Optional[Dict] = None) -> pd.DataFrame:
    """Execute query and return results as DataFrame"""
    eng = get_engine()
    return pd.read_sql(text(query), eng, params=params)

# Query templates untuk berbagai kebutuhan RAG
QUERY_TEMPLATES = {
    "stock_info": """
        SELECT 
            b.kode_barang,
            b.nama_barang,
            jb.nama_jenis_barang as kategori,
            gs.jumlah as stok,
            s.nama_satuan as satuan,
            g.nama_gudang as gudang
        FROM gudang_stock gs
        JOIN barang b ON gs.barang_id = b.id
        JOIN satuan s ON b.satuan_terkecil_id = s.id
        JOIN jenis_barang jb ON b.jenis_barang_id = jb.id
        JOIN gudang g ON gs.gudang_id = g.id
        WHERE b.toko_id = :toko_id
        ORDER BY b.nama_barang
    """,
    
    "low_stock": """
        SELECT 
            b.kode_barang,
            b.nama_barang,
            gs.jumlah as stok,
            s.nama_satuan as satuan
        FROM gudang_stock gs
        JOIN barang b ON gs.barang_id = b.id
        JOIN satuan s ON b.satuan_terkecil_id = s.id
        WHERE b.toko_id = :toko_id AND gs.jumlah < 50
        ORDER BY gs.jumlah ASC
    """,
    
    "suppliers": """
        SELECT 
            nama_supplier,
            alamat,
            no_hp,
            email,
            keterangan
        FROM supplier
        WHERE toko_id = :toko_id
        ORDER BY nama_supplier
    """,
    
    "customers": """
        SELECT 
            nama_customer,
            alamat,
            no_hp,
            email,
            keterangan
        FROM customer
        WHERE toko_id = :toko_id
        ORDER BY nama_customer
    """,
    
    "categories": """
        SELECT 
            jb.nama_jenis_barang as kategori,
            COUNT(b.id) as jumlah_produk
        FROM jenis_barang jb
        LEFT JOIN barang b ON jb.id = b.jenis_barang_id
        WHERE jb.toko_id = :toko_id
        GROUP BY jb.id
        ORDER BY jb.nama_jenis_barang
    """,
    
    "warehouses": """
        SELECT 
            g.nama_gudang,
            g.keterangan,
            COUNT(gs.id) as jumlah_item,
            COALESCE(SUM(gs.jumlah), 0) as total_stok
        FROM gudang g
        LEFT JOIN gudang_stock gs ON g.id = gs.gudang_id
        WHERE g.toko_id = :toko_id
        GROUP BY g.id
        ORDER BY g.nama_gudang
    """,
    
    "recent_sales": """
        SELECT 
            p.nomor_penjualan,
            p.tanggal_penjualan,
            c.nama_customer,
            p.total_harga,
            p.status
        FROM penjualan p
        JOIN customer c ON p.customer_id = c.id
        WHERE p.toko_id = :toko_id
        ORDER BY p.tanggal_penjualan DESC
        LIMIT 20
    """,
    
    "recent_purchases": """
        SELECT 
            p.nomor_pembelian,
            p.tanggal_pembelian,
            s.nama_supplier,
            p.total_harga,
            p.status
        FROM pembelian p
        JOIN supplier s ON p.supplier_id = s.id
        WHERE p.toko_id = :toko_id
        ORDER BY p.tanggal_pembelian DESC
        LIMIT 20
    """,
    
    "top_selling_products": """
        SELECT 
            b.nama_barang,
            SUM(pd.jumlah) as total_terjual,
            SUM(pd.subtotal) as total_nilai,
            COUNT(DISTINCT pd.penjualan_id) as jumlah_transaksi
        FROM penjualan_detail pd
        JOIN penjualan p ON pd.penjualan_id = p.id
        JOIN barang b ON pd.barang_id = b.id
        WHERE p.toko_id = :toko_id
            AND p.tanggal_penjualan >= DATE_SUB(NOW(), INTERVAL 30 DAY)
        GROUP BY b.id
        ORDER BY total_terjual DESC
        LIMIT 10
    """,
    
    "sales_summary": """
        SELECT 
            COUNT(*) as total_transaksi,
            COALESCE(SUM(total_harga), 0) as total_penjualan,
            COALESCE(AVG(total_harga), 0) as rata_rata_transaksi
        FROM penjualan
        WHERE toko_id = :toko_id
            AND tanggal_penjualan >= DATE_SUB(NOW(), INTERVAL 30 DAY)
    """,
    
    "profit_summary": """
        SELECT 
            SUM(pd.subtotal) as total_penjualan,
            SUM(pd.profit) as total_profit,
            (SUM(pd.profit) / NULLIF(SUM(pd.subtotal), 0)) * 100 as margin_persen
        FROM penjualan_detail pd
        JOIN penjualan p ON pd.penjualan_id = p.id
        WHERE p.toko_id = :toko_id
            AND p.tanggal_penjualan >= DATE_SUB(NOW(), INTERVAL 30 DAY)
    """,
    
    "product_by_category": """
        SELECT 
            b.kode_barang,
            b.nama_barang,
            jb.nama_jenis_barang as kategori,
            s.nama_satuan as satuan,
            COALESCE(gs.jumlah, 0) as stok
        FROM barang b
        JOIN jenis_barang jb ON b.jenis_barang_id = jb.id
        JOIN satuan s ON b.satuan_terkecil_id = s.id
        LEFT JOIN gudang_stock gs ON b.id = gs.barang_id
        WHERE b.toko_id = :toko_id
            AND LOWER(jb.nama_jenis_barang) LIKE LOWER(:category)
        ORDER BY b.nama_barang
    """,
    
    "search_product": """
        SELECT 
            b.kode_barang,
            b.nama_barang,
            jb.nama_jenis_barang as kategori,
            s.nama_satuan as satuan,
            COALESCE(SUM(gs.jumlah), 0) as total_stok
        FROM barang b
        JOIN jenis_barang jb ON b.jenis_barang_id = jb.id
        JOIN satuan s ON b.satuan_terkecil_id = s.id
        LEFT JOIN gudang_stock gs ON b.id = gs.barang_id
        WHERE b.toko_id = :toko_id
            AND (LOWER(b.nama_barang) LIKE LOWER(:search) 
                 OR LOWER(b.kode_barang) LIKE LOWER(:search))
        GROUP BY b.id
        ORDER BY b.nama_barang
    """,
    
    "toko_info": """
        SELECT 
            nama_toko,
            alamat_toko
        FROM toko
        WHERE id = :toko_id
    """,
    
    "item_pairs_frequency": """
        SELECT 
            b1.nama_barang as item_a,
            b2.nama_barang as item_b,
            COUNT(*) as frequency
        FROM penjualan_detail pd1
        JOIN penjualan_detail pd2 ON pd1.penjualan_id = pd2.penjualan_id 
            AND pd1.barang_id < pd2.barang_id
        JOIN penjualan p ON pd1.penjualan_id = p.id
        JOIN barang b1 ON pd1.barang_id = b1.id
        JOIN barang b2 ON pd2.barang_id = b2.id
        WHERE p.toko_id = :toko_id
            AND p.tanggal_penjualan >= DATE_SUB(NOW(), INTERVAL :days DAY)
        GROUP BY pd1.barang_id, pd2.barang_id
        HAVING frequency >= 3
        ORDER BY frequency DESC
        LIMIT 20
    """,
    
    "transaction_baskets": """
        SELECT 
            p.id as transaction_id,
            b.nama_barang as item
        FROM penjualan p
        JOIN penjualan_detail pd ON p.id = pd.penjualan_id
        JOIN barang b ON pd.barang_id = b.id
        WHERE p.toko_id = :toko_id
            AND p.tanggal_penjualan >= DATE_SUB(NOW(), INTERVAL :days DAY)
    """,
}

def get_context_from_db(toko_id: int, query_type: str, **kwargs) -> str:
    """Get formatted context from database"""
    if query_type not in QUERY_TEMPLATES:
        return ""
    
    params = {"toko_id": toko_id, **kwargs}
    results = execute_query(QUERY_TEMPLATES[query_type], params)
    
    if not results:
        return f"Tidak ada data {query_type} ditemukan."
    
    # Format results
    context = f"Data {query_type.replace('_', ' ').title()}:\n"
    for row in results:
        context += "- " + ", ".join(f"{k}: {v}" for k, v in row.items()) + "\n"
    
    return context
