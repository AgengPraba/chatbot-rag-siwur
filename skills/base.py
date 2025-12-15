from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional
from langchain_core.documents import Document

class BaseSkill(ABC):
    """Base class for all RAG skills"""
    
    name: str = "base"
    description: str = "Base skill"
    keywords: List[str] = []
    
    @abstractmethod
    def retrieve(self, question: str, toko_id: int, **kwargs) -> List[Document]:
        """Retrieve relevant documents for the question"""
        pass
    
    @abstractmethod
    def format_context(self, documents: List[Document]) -> str:
        """Format retrieved documents into context string"""
        pass
    
    def matches_question(self, question: str) -> bool:
        """Check if this skill matches the question"""
        question_lower = question.lower()
        return any(kw in question_lower for kw in self.keywords)
    
    def get_context(self, question: str, toko_id: int, **kwargs) -> str:
        """Get formatted context for the question"""
        documents = self.retrieve(question, toko_id, **kwargs)
        return self.format_context(documents)
