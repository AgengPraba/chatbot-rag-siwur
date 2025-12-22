import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from typing import List
from langchain_core.documents import Document
from skills.base import BaseSkill
from core.embeddings import search_manual, get_vectorstore

class ManualSkill(BaseSkill):
    """Skill for retrieving context from manual/documentation"""
    
    name = "manual"
    description = "Retrieve guides and documentation about how to use SIWUR system"
    keywords = [
        "bagaimana", "cara", "langkah", "tutorial", "panduan", "guide",
        "fitur", "fungsi", "akses", "izin", "permission", "role",
        "menu", "navigasi", "shortcut", "keyboard", "tombol",
        "apa itu", "pengertian", "definisi", "artinya",
        "bisa", "dapat", "boleh", "harus", "wajib",
        "admin", "kasir", "staff", "akuntan", "pengguna",
        "laporan", "report", "cetak", "print"
    ]
    
    def retrieve(self, question: str, toko_id: int, **kwargs) -> List[Document]:
        """Retrieve relevant manual sections"""
        k = kwargs.get("k", 4)
        
        try:
            documents = search_manual(question, k=k)
            return documents
        except Exception as e:
            print(f"Error searching manual: {e}")
            return []
    
    def format_context(self, documents: List[Document]) -> str:
        """Format manual documents into context string"""
        if not documents:
            return "Tidak ada panduan yang ditemukan."
        
        context_parts = ["## Panduan Sistem SIWUR\n"]
        
        for i, doc in enumerate(documents, 1):
            section = doc.metadata.get("section", "General")
            content = doc.page_content.strip()
            
            context_parts.append(f"### {section}\n{content}\n")
        
        return "\n".join(context_parts)
    
    def get_section_context(self, section_name: str) -> str:
        """Get context for a specific section"""
        vectorstore = get_vectorstore()
        
        # Search with section filter
        results = vectorstore.similarity_search(
            section_name,
            k=3,
            filter={"section": {"$contains": section_name}}
        )
        
        return self.format_context(results)
