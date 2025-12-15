import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

# ============================================================
# OLD IMPLEMENTATION - Direct Gemini API (COMMENTED OUT)
# ============================================================
# import google.generativeai as genai
# genai.configure(api_key=settings.gemini_api_key)
# ============================================================

# NEW IMPLEMENTATION - OpenRouter API
import requests
import json
from typing import List, Dict, Any, Optional, Literal
from pydantic import BaseModel, Field
from langchain_core.documents import Document
from core.config import settings
from core.embeddings import search_manual
from skills import DatabaseSkill, ManualSkill, AnalyticsSkill

# Pydantic models for structured output
class RouteQuery(BaseModel):
    """Route query ke datasource yang tepat"""
    datasource: Literal["database", "manual", "analytics", "hybrid"] = Field(
        description="Pilih datasource: database untuk data real-time, manual untuk panduan, analytics untuk analisis, hybrid untuk kombinasi"
    )
    reasoning: str = Field(description="Alasan pemilihan datasource")

class GradeDocuments(BaseModel):
    """Skor biner untuk relevansi dokumen"""
    binary_score: Literal["yes", "no"] = Field(
        description="Dokumen relevan dengan pertanyaan: 'yes' atau 'no'"
    )

class GradeHallucinations(BaseModel):
    """Skor biner untuk hallucination"""
    binary_score: Literal["yes", "no"] = Field(
        description="Jawaban berdasarkan fakta: 'yes' atau 'no'"
    )

class GradeAnswer(BaseModel):
    """Skor biner untuk kualitas jawaban"""
    binary_score: Literal["yes", "no"] = Field(
        description="Jawaban menjawab pertanyaan: 'yes' atau 'no'"
    )

class GraphState(BaseModel):
    """State untuk adaptive RAG graph"""
    question: str
    generation: str = ""
    documents: List[Document] = []
    datasource: str = ""
    toko_id: int = 0
    retry_count: int = 0
    
    class Config:
        arbitrary_types_allowed = True

class AdaptiveRAG:
    """Adaptive RAG implementation with OpenRouter API (Gemini via OpenRouter)"""
    
    def __init__(self):
        # ============================================================
        # OLD: Direct Gemini API
        # self.model = genai.GenerativeModel(settings.gemini_model)
        # ============================================================
        
        # NEW: OpenRouter API Configuration
        self.api_key = settings.gemini_api_key  # OpenRouter API key
        self.api_url = settings.openrouter_base_url
        self.model_name = settings.openrouter_model
        self.headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": settings.openrouter_site_url,
            "X-Title": settings.openrouter_site_name,
        }
        
        self.database_skill = DatabaseSkill()
        self.manual_skill = ManualSkill()
        self.analytics_skill = AnalyticsSkill()
        self.max_retries = settings.max_retries
    
    def _call_openrouter(self, messages: List[Dict], temperature: float = 0, json_response: bool = False) -> str:
        """
        Call OpenRouter API with messages
        
        Args:
            messages: List of message dicts with 'role' and 'content'
            temperature: Temperature for generation (0-1)
            json_response: If True, request JSON response format
        
        Returns:
            Generated text response
        """
        payload = {
            "model": self.model_name,
            "messages": messages,
            "temperature": temperature,
        }
        
        # Add response format for JSON if needed
        if json_response:
            payload["response_format"] = {"type": "json_object"}
        
        try:
            response = requests.post(
                self.api_url,
                headers=self.headers,
                data=json.dumps(payload),
                timeout=60
            )
            response.raise_for_status()
            result = response.json()
            return result["choices"][0]["message"]["content"]
        except requests.exceptions.RequestException as e:
            print(f"OpenRouter API error: {e}")
            raise
    
    def route_question(self, question: str) -> RouteQuery:
        """Route pertanyaan ke datasource yang tepat"""
        prompt = f"""Anda adalah router yang menentukan datasource untuk menjawab pertanyaan tentang sistem SIWUR (Sistem Informasi Wirausaha).

Datasource yang tersedia:
1. **database** - Data real-time toko: stok barang, transaksi penjualan/pembelian, customer, supplier, harga, gudang
2. **manual** - Panduan penggunaan sistem: cara menggunakan fitur, alur kerja, izin akses, role pengguna
3. **analytics** - Analisis data: Market Basket Analysis, produk terlaris, trend penjualan, bundling, cross-sell
4. **hybrid** - Kombinasi database dan manual untuk pertanyaan kompleks

Contoh routing:
- "Berapa stok Indomie?" → database
- "Bagaimana cara membuat penjualan?" → manual
- "Produk apa yang sering dibeli bersamaan?" → analytics
- "Cara restock barang dan stok saat ini?" → hybrid

Pertanyaan: {question}

Berikan jawaban dalam format JSON dengan field:
- datasource: salah satu dari [database, manual, analytics, hybrid]
- reasoning: alasan singkat pemilihan datasource
"""
        try:
            # ============================================================
            # OLD: Direct Gemini API
            # response = self.model.generate_content(
            #     prompt,
            #     generation_config=genai.GenerationConfig(
            #         response_mime_type="application/json",
            #         temperature=0,
            #     )
            # )
            # result = json.loads(response.text)
            # ============================================================
            
            # NEW: OpenRouter API
            messages = [{"role": "user", "content": prompt}]
            response_text = self._call_openrouter(messages, temperature=0, json_response=True)
            result = json.loads(response_text)
            return RouteQuery(**result)
        except Exception as e:
            print(f"Routing error: {e}")
            # Default to hybrid if routing fails
            return RouteQuery(datasource="hybrid", reasoning="Default routing due to error")
    
    def retrieve(self, state: GraphState) -> List[Document]:
        """Retrieve documents based on datasource"""
        documents = []
        
        if state.datasource in ["database", "hybrid"]:
            db_docs = self.database_skill.retrieve(state.question, state.toko_id)
            documents.extend(db_docs)
        
        if state.datasource in ["manual", "hybrid"]:
            manual_docs = self.manual_skill.retrieve(state.question, state.toko_id)
            documents.extend(manual_docs)
        
        if state.datasource in ["analytics", "hybrid"]:
            analytics_docs = self.analytics_skill.retrieve(state.question, state.toko_id)
            documents.extend(analytics_docs)
        
        return documents
    
    def grade_documents(self, question: str, document: str) -> GradeDocuments:
        """Grade relevansi dokumen"""
        prompt = f"""Anda adalah grader yang menilai relevansi dokumen dengan pertanyaan.
Jika dokumen berisi informasi yang terkait dengan pertanyaan, nilai sebagai relevan.

Dokumen:
{document[:2000]}

Pertanyaan: {question}

Berikan jawaban dalam format JSON dengan field:
- binary_score: "yes" jika relevan, "no" jika tidak
"""
        try:
            # ============================================================
            # OLD: Direct Gemini API
            # response = self.model.generate_content(
            #     prompt,
            #     generation_config=genai.GenerationConfig(
            #         response_mime_type="application/json",
            #         temperature=0,
            #     )
            # )
            # result = json.loads(response.text)
            # ============================================================
            
            # NEW: OpenRouter API
            messages = [{"role": "user", "content": prompt}]
            response_text = self._call_openrouter(messages, temperature=0, json_response=True)
            result = json.loads(response_text)
            return GradeDocuments(**result)
        except:
            return GradeDocuments(binary_score="yes")  # Default to yes
    
    def check_hallucination(self, documents: str, generation: str) -> GradeHallucinations:
        """Check hallucination dalam jawaban"""
        prompt = f"""Anda adalah grader yang menilai apakah jawaban berdasarkan fakta yang diberikan.
Berikan skor 'yes' jika jawaban berdasarkan fakta, 'no' jika tidak.

Fakta/Konteks:
{documents[:3000]}

Jawaban yang dihasilkan:
{generation}

Berikan jawaban dalam format JSON dengan field:
- binary_score: "yes" jika berdasarkan fakta, "no" jika hallucination
"""
        try:
            # ============================================================
            # OLD: Direct Gemini API
            # response = self.model.generate_content(
            #     prompt,
            #     generation_config=genai.GenerationConfig(
            #         response_mime_type="application/json",
            #         temperature=0,
            #     )
            # )
            # result = json.loads(response.text)
            # ============================================================
            
            # NEW: OpenRouter API
            messages = [{"role": "user", "content": prompt}]
            response_text = self._call_openrouter(messages, temperature=0, json_response=True)
            result = json.loads(response_text)
            return GradeHallucinations(**result)
        except:
            return GradeHallucinations(binary_score="yes")
    
    def grade_answer(self, question: str, generation: str) -> GradeAnswer:
        """Grade kualitas jawaban"""
        prompt = f"""Anda adalah grader yang menilai apakah jawaban menjawab pertanyaan dengan baik.
Berikan skor 'yes' jika jawaban menjawab pertanyaan, 'no' jika tidak.

Pertanyaan: {question}

Jawaban:
{generation}

Berikan jawaban dalam format JSON dengan field:
- binary_score: "yes" jika menjawab pertanyaan, "no" jika tidak
"""
        try:
            # ============================================================
            # OLD: Direct Gemini API
            # response = self.model.generate_content(
            #     prompt,
            #     generation_config=genai.GenerationConfig(
            #         response_mime_type="application/json",
            #         temperature=0,
            #     )
            # )
            # result = json.loads(response.text)
            # ============================================================
            
            # NEW: OpenRouter API
            messages = [{"role": "user", "content": prompt}]
            response_text = self._call_openrouter(messages, temperature=0, json_response=True)
            result = json.loads(response_text)
            return GradeAnswer(**result)
        except:
            return GradeAnswer(binary_score="yes")
    
    def rewrite_question(self, question: str) -> str:
        """Rewrite pertanyaan untuk retrieval yang lebih baik"""
        prompt = f"""Anda adalah penulis ulang pertanyaan yang mengoptimalkan pertanyaan untuk pencarian.
Pahami maksud pertanyaan dan tulis ulang dengan kata kunci yang lebih spesifik.

Pertanyaan awal: {question}

Tulis pertanyaan yang diperbaiki (hanya pertanyaan, tanpa penjelasan):
"""
        try:
            # ============================================================
            # OLD: Direct Gemini API
            # response = self.model.generate_content(
            #     prompt,
            #     generation_config=genai.GenerationConfig(temperature=0.3)
            # )
            # return response.text.strip()
            # ============================================================
            
            # NEW: OpenRouter API
            messages = [{"role": "user", "content": prompt}]
            response_text = self._call_openrouter(messages, temperature=0.3)
            return response_text.strip()
        except:
            return question
    
    def generate_answer(self, question: str, context: str) -> str:
        """Generate jawaban dari konteks"""
        prompt = f"""Anda adalah asisten AI untuk sistem SIWUR (Sistem Informasi Wirausaha).
Jawab pertanyaan berdasarkan konteks yang diberikan dengan bahasa yang jelas dan informatif.

Panduan:
- Jawab dalam Bahasa Indonesia
- Gunakan data spesifik dari konteks jika tersedia
- Jika konteks tidak cukup, katakan dengan jujur
- Format jawaban agar mudah dibaca (gunakan bullet points jika perlu)
- Untuk data angka, tampilkan dengan format yang jelas

Konteks:
{context}

Pertanyaan: {question}

Jawaban:
"""
        try:
            # ============================================================
            # OLD: Direct Gemini API
            # response = self.model.generate_content(
            #     prompt,
            #     generation_config=genai.GenerationConfig(
            #         temperature=settings.temperature,
            #         max_output_tokens=1024,
            #     )
            # )
            # return response.text.strip()
            # ============================================================
            
            # NEW: OpenRouter API
            messages = [{"role": "user", "content": prompt}]
            response_text = self._call_openrouter(messages, temperature=settings.temperature)
            return response_text.strip()
        except Exception as e:
            return f"Maaf, terjadi kesalahan dalam menghasilkan jawaban: {str(e)}"
    
    def run(self, question: str, toko_id: int) -> Dict[str, Any]:
        """Run the complete adaptive RAG pipeline"""
        state = GraphState(question=question, toko_id=toko_id)
        
        # Step 1: Route question
        route = self.route_question(question)
        state.datasource = route.datasource
        
        # Step 2: Retrieve documents
        state.documents = self.retrieve(state)
        
        # Step 3: Grade documents and filter
        filtered_docs = []
        for doc in state.documents:
            grade = self.grade_documents(question, doc.page_content)
            if grade.binary_score == "yes":
                filtered_docs.append(doc)
        
        # Step 4: If no relevant docs, try rewriting
        if not filtered_docs and state.retry_count < self.max_retries:
            state.question = self.rewrite_question(question)
            state.retry_count += 1
            state.documents = self.retrieve(state)
            filtered_docs = state.documents  # Skip grading on retry
        
        state.documents = filtered_docs if filtered_docs else state.documents
        
        # Step 5: Format context
        context = self._format_context(state.documents)
        
        # Step 6: Generate answer
        state.generation = self.generate_answer(state.question, context)
        
        # Step 7: Check hallucination (optional - can be expensive)
        if state.retry_count < self.max_retries:
            hallucination = self.check_hallucination(context, state.generation)
            if hallucination.binary_score == "no":
                state.retry_count += 1
                state.generation = self.generate_answer(state.question, context)
        
        # Step 8: Grade answer (optional)
        answer_grade = self.grade_answer(question, state.generation)
        if answer_grade.binary_score == "no" and state.retry_count < self.max_retries:
            state.question = self.rewrite_question(question)
            state.retry_count += 1
            state.documents = self.retrieve(state)
            context = self._format_context(state.documents)
            state.generation = self.generate_answer(state.question, context)
        
        # Extract contexts for RAGAS evaluation
        contexts = [doc.page_content for doc in state.documents] if state.documents else []
        
        return {
            "question": question,
            "answer": state.generation,
            "contexts": contexts,  # Added for RAGAS evaluation
            "datasource": state.datasource,
            "documents_count": len(state.documents),
            "retry_count": state.retry_count,
            "routing_reason": route.reasoning,
        }
    
    def _format_context(self, documents: List[Document]) -> str:
        """Format documents into context string"""
        if not documents:
            return "Tidak ada konteks yang tersedia."
        
        context_parts = []
        for doc in documents:
            source = doc.metadata.get("source", "unknown")
            content = doc.page_content
            context_parts.append(f"[Sumber: {source}]\n{content}")
        
        return "\n\n---\n\n".join(context_parts)

# Singleton instance
_adaptive_rag = None

def get_adaptive_rag() -> AdaptiveRAG:
    global _adaptive_rag
    if _adaptive_rag is None:
        _adaptive_rag = AdaptiveRAG()
    return _adaptive_rag
