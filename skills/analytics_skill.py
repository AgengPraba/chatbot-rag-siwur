import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from typing import List, Dict, Any, Optional
from langchain_core.documents import Document
import pandas as pd
from skills.base import BaseSkill
from core.database import execute_query, execute_query_df, QUERY_TEMPLATES
from core.config import settings

class AnalyticsSkill(BaseSkill):
    """Skill for analytics including Market Basket Analysis"""
    
    name = "analytics"
    description = "Perform analytics including Market Basket Analysis for product associations"
    keywords = [
        "analisis", "analysis", "pola", "pattern", "trend",
        "bundling", "bundle", "paket", "bersamaan", "bersama",
        "cross-sell", "cross sell", "upsell", "rekomendasi",
        "frequent", "sering", "kombinasi", "asosiasi",
        "produk laris", "terlaris", "best seller",
        "performa", "performance", "statistik",
        "margin", "profit", "keuntungan tertinggi"
    ]
    
    def retrieve(self, question: str, toko_id: int, **kwargs) -> List[Document]:
        """Retrieve analytics context"""
        documents = []
        question_lower = question.lower()
        
        # Determine which analytics to run
        if any(kw in question_lower for kw in ["bundling", "bersamaan", "bersama", "kombinasi", "cross-sell", "paket"]):
            mba_doc = self._get_mba_context(toko_id)
            if mba_doc:
                documents.append(mba_doc)
        
        if any(kw in question_lower for kw in ["laris", "terlaris", "best seller", "paling laku"]):
            top_doc = self._get_top_products_context(toko_id)
            if top_doc:
                documents.append(top_doc)
        
        if any(kw in question_lower for kw in ["profit", "margin", "keuntungan"]):
            profit_doc = self._get_profit_analysis_context(toko_id)
            if profit_doc:
                documents.append(profit_doc)
        
        if any(kw in question_lower for kw in ["trend", "performa", "performance"]):
            trend_doc = self._get_trend_context(toko_id)
            if trend_doc:
                documents.append(trend_doc)
        
        # Default: include MBA if asking general analytics
        if not documents:
            mba_doc = self._get_mba_context(toko_id)
            if mba_doc:
                documents.append(mba_doc)
        
        # Add methodology explanation
        methodology_doc = self._get_methodology_context()
        documents.append(methodology_doc)
        
        return documents
    
    def _get_mba_context(self, toko_id: int) -> Optional[Document]:
        """Get Market Basket Analysis context"""
        try:
            # Get item pairs frequency
            results = execute_query(
                QUERY_TEMPLATES["item_pairs_frequency"],
                {"toko_id": toko_id, "days": settings.mba_days_lookback}
            )
            
            if not results:
                return None
            
            # Format MBA results
            content_lines = ["## Analisis Market Basket (Pola Pembelian Pelanggan)\n"]
            content_lines.append("### Produk yang Sering Dibeli Bersamaan\n")
            
            for i, row in enumerate(results[:10], 1):
                content_lines.append(
                    f"{i}. **{row['item_a']}** + **{row['item_b']}**: "
                    f"Dibeli bersamaan {row['frequency']} kali"
                )
            
            # Add recommendations
            content_lines.append("\n### Rekomendasi Bundling\n")
            for row in results[:5]:
                content_lines.append(
                    f"- Paket **{row['item_a']} + {row['item_b']}**: "
                    f"Kombinasi populer, cocok untuk bundling promo"
                )
            
            # Add cross-sell suggestions
            content_lines.append("\n### Peluang Cross-Selling\n")
            for row in results[:5]:
                content_lines.append(
                    f"- Saat pelanggan beli **{row['item_a']}**, "
                    f"tawarkan **{row['item_b']}**"
                )
            
            return Document(
                page_content="\n".join(content_lines),
                metadata={
                    "source": "analytics",
                    "type": "market_basket_analysis",
                    "toko_id": toko_id,
                }
            )
            
        except Exception as e:
            print(f"Error in MBA analysis: {e}")
            return None
    
    def _get_top_products_context(self, toko_id: int) -> Optional[Document]:
        """Get top selling products context"""
        try:
            results = execute_query(
                QUERY_TEMPLATES["top_selling_products"],
                {"toko_id": toko_id}
            )
            
            if not results:
                return None
            
            content_lines = ["Produk Terlaris (30 Hari Terakhir)\n"]
            
            for i, row in enumerate(results, 1):
                content_lines.append(
                    f"{i}. **{row['nama_barang']}**\n"
                    f"   - Terjual: {row['total_terjual']} unit\n"
                    f"   - Total Nilai: Rp {row['total_nilai']:,.0f}\n"
                    f"   - Jumlah Transaksi: {row['jumlah_transaksi']}"
                )
            
            return Document(
                page_content="\n".join(content_lines),
                metadata={
                    "source": "analytics",
                    "type": "top_products",
                    "toko_id": toko_id,
                }
            )
            
        except Exception as e:
            print(f"Error getting top products: {e}")
            return None
    
    def _get_profit_analysis_context(self, toko_id: int) -> Optional[Document]:
        """Get profit analysis context"""
        try:
            results = execute_query(
                QUERY_TEMPLATES["profit_summary"],
                {"toko_id": toko_id}
            )
            
            if not results:
                return None
            
            row = results[0]
            content_lines = ["## Analisis Keuntungan (30 Hari Terakhir)\n"]
            content_lines.append(f"- **Total Penjualan**: Rp {row['total_penjualan']:,.0f}")
            content_lines.append(f"- **Total Profit**: Rp {row['total_profit']:,.0f}")
            margin = row['margin_persen'] or 0
            content_lines.append(f"- **Margin Keuntungan**: {margin:.1f}%")
            
            # Add interpretation
            if margin > 20:
                content_lines.append("\n✅ Margin keuntungan baik (>20%)")
            elif margin > 10:
                content_lines.append("\n⚠️ Margin keuntungan cukup (10-20%)")
            else:
                content_lines.append("\n❌ Margin keuntungan rendah (<10%), perlu evaluasi harga")
            
            return Document(
                page_content="\n".join(content_lines),
                metadata={
                    "source": "analytics",
                    "type": "profit_analysis",
                    "toko_id": toko_id,
                }
            )
            
        except Exception as e:
            print(f"Error getting profit analysis: {e}")
            return None
    
    def _get_trend_context(self, toko_id: int) -> Optional[Document]:
        """Get sales trend context"""
        try:
            # Get sales summary
            results = execute_query(
                QUERY_TEMPLATES["sales_summary"],
                {"toko_id": toko_id}
            )
            
            if not results:
                return None
            
            row = results[0]
            content_lines = ["## Trend Penjualan (30 Hari Terakhir)\n"]
            content_lines.append(f"- **Total Transaksi**: {row['total_transaksi']}")
            content_lines.append(f"- **Total Penjualan**: Rp {row['total_penjualan']:,.0f}")
            content_lines.append(f"- **Rata-rata per Transaksi**: Rp {row['rata_rata_transaksi']:,.0f}")
            
            # Add daily average
            daily_avg = row['total_penjualan'] / 30 if row['total_penjualan'] else 0
            content_lines.append(f"- **Rata-rata Harian**: Rp {daily_avg:,.0f}")
            
            return Document(
                page_content="\n".join(content_lines),
                metadata={
                    "source": "analytics",
                    "type": "sales_trend",
                    "toko_id": toko_id,
                }
            )
            
        except Exception as e:
            print(f"Error getting trend: {e}")
            return None
    
    def _get_methodology_context(self) -> Document:
        """Get analytics methodology explanation"""
        content = """
## Metodologi Analisis

### Market Basket Analysis
Market Basket Analysis mengidentifikasi produk yang sering dibeli bersamaan menggunakan:
- **Frekuensi**: Berapa kali kombinasi produk muncul dalam transaksi
- **Support**: Persentase transaksi yang mengandung kombinasi tersebut
- **Confidence**: Probabilitas produk B dibeli jika produk A dibeli

### Interpretasi Hasil
- Kombinasi dengan frekuensi tinggi cocok untuk bundling
- Cross-selling: tawarkan produk B saat pelanggan membeli produk A
- Penempatan produk: letakkan produk yang sering dibeli bersamaan berdekatan

### Rekomendasi Strategis
1. **Bundling**: Buat paket promo dari produk yang sering dibeli bersamaan
2. **Cross-sell**: Tawarkan produk terkait saat checkout
3. **Layout toko**: Posisikan produk komplementer berdekatan
4. **Promosi**: Diskon untuk pembelian kombinasi produk
"""
        return Document(
            page_content=content,
            metadata={
                "source": "analytics",
                "type": "methodology",
            }
        )
    
    def format_context(self, documents: List[Document]) -> str:
        """Format analytics documents into context string"""
        if not documents:
            return "Tidak ada data analisis yang tersedia."
        
        context_parts = []
        for doc in documents:
            context_parts.append(doc.page_content)
        
        return "\n\n".join(context_parts)
    
    def run_full_mba(self, toko_id: int) -> Dict[str, Any]:
        """Run full Market Basket Analysis with mlxtend (if available)"""
        try:
            from mlxtend.frequent_patterns import apriori, association_rules
            from mlxtend.preprocessing import TransactionEncoder
            
            # Get transaction data
            df = execute_query_df(
                QUERY_TEMPLATES["transaction_baskets"],
                {"toko_id": toko_id, "days": settings.mba_days_lookback}
            )
            
            if df.empty:
                return {"error": "No transaction data available"}
            
            # Group items by transaction
            baskets = df.groupby('transaction_id')['item'].apply(list).tolist()
            
            if len(baskets) < 10:
                return {"error": "Not enough transactions for analysis"}
            
            # One-hot encode
            te = TransactionEncoder()
            te_array = te.fit_transform(baskets)
            basket_df = pd.DataFrame(te_array, columns=te.columns_)
            
            # Run Apriori
            frequent_itemsets = apriori(
                basket_df,
                min_support=settings.mba_min_support,
                use_colnames=True
            )
            
            if frequent_itemsets.empty:
                return {"error": "No frequent itemsets found"}
            
            # Generate rules
            rules = association_rules(
                frequent_itemsets,
                metric="confidence",
                min_threshold=settings.mba_min_confidence
            )
            
            rules = rules.sort_values(['lift', 'confidence'], ascending=[False, False])
            
            # Format results
            top_rules = []
            for _, rule in rules.head(10).iterrows():
                top_rules.append({
                    "antecedent": list(rule['antecedents']),
                    "consequent": list(rule['consequents']),
                    "support": round(rule['support'] * 100, 2),
                    "confidence": round(rule['confidence'] * 100, 2),
                    "lift": round(rule['lift'], 2),
                })
            
            return {
                "total_transactions": len(baskets),
                "total_items": len(te.columns_),
                "rules_found": len(rules),
                "top_rules": top_rules,
            }
            
        except ImportError:
            # Fallback to simple frequency analysis
            return self._simple_mba(toko_id)
        except Exception as e:
            return {"error": str(e)}
    
    def _simple_mba(self, toko_id: int) -> Dict[str, Any]:
        """Simple MBA without mlxtend"""
        results = execute_query(
            QUERY_TEMPLATES["item_pairs_frequency"],
            {"toko_id": toko_id, "days": settings.mba_days_lookback}
        )
        
        if not results:
            return {"error": "No data available"}
        
        return {
            "method": "simple_frequency",
            "top_pairs": [
                {
                    "items": [r["item_a"], r["item_b"]],
                    "frequency": r["frequency"]
                }
                for r in results[:10]
            ]
        }
