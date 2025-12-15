#!/usr/bin/env python3
"""Test script untuk debugging koneksi AI Service"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

def test_config():
    """Test konfigurasi"""
    print("=" * 50)
    print("1. Testing Configuration")
    print("=" * 50)
    
    from core.config import settings
    
    print(f"   GEMINI_API_KEY: {'SET' if settings.gemini_api_key else 'NOT SET'}")
    print(f"   GEMINI_MODEL: {settings.gemini_model}")
    print(f"   DB_HOST: {settings.db_host}")
    print(f"   DB_PORT: {settings.db_port}")
    print(f"   DB_NAME: {settings.db_name}")
    print(f"   DB_USER: {settings.db_user}")
    print(f"   DB_PASSWORD: {'SET' if settings.db_password else 'EMPTY'}")
    print(f"   DATABASE_URL: {settings.database_url}")
    print("   [OK] Config loaded successfully\n")

def test_database():
    """Test koneksi database"""
    print("=" * 50)
    print("2. Testing Database Connection")
    print("=" * 50)
    
    try:
        from core.database import execute_query
        
        # Test simple query
        result = execute_query("SELECT 1 as test")
        print(f"   Simple query: {result}")
        
        # Test toko table
        result = execute_query("SELECT id, nama_toko FROM toko LIMIT 3")
        print(f"   Toko data: {result}")
        
        # Test barang count
        result = execute_query("SELECT COUNT(*) as count FROM barang")
        print(f"   Total barang: {result}")
        
        print("   [OK] Database connection successful\n")
        return True
    except Exception as e:
        print(f"   [ERROR] Database connection failed: {e}\n")
        return False

def test_gemini():
    """Test koneksi Gemini API"""
    print("=" * 50)
    print("3. Testing Gemini API")
    print("=" * 50)
    
    try:
        import google.generativeai as genai
        from core.config import settings
        
        genai.configure(api_key=settings.gemini_api_key)
        model = genai.GenerativeModel(settings.gemini_model)
        
        response = model.generate_content("Say 'Hello SIWUR!' in one line")
        print(f"   Response: {response.text.strip()}")
        print("   [OK] Gemini API connection successful\n")
        return True
    except Exception as e:
        print(f"   [ERROR] Gemini API failed: {e}\n")
        return False

def test_vectorstore():
    """Test vectorstore"""
    print("=" * 50)
    print("4. Testing Vectorstore")
    print("=" * 50)
    
    try:
        from core.embeddings import get_vectorstore
        
        vs = get_vectorstore()
        count = vs._collection.count()
        print(f"   Documents in vectorstore: {count}")
        
        if count == 0:
            print("   [WARNING] Vectorstore is empty. Run rebuild-index to populate.")
        else:
            print("   [OK] Vectorstore loaded successfully\n")
        return True
    except Exception as e:
        print(f"   [ERROR] Vectorstore failed: {e}\n")
        return False

def test_rag_pipeline():
    """Test RAG pipeline"""
    print("=" * 50)
    print("5. Testing RAG Pipeline")
    print("=" * 50)
    
    try:
        from core.adaptive_rag import get_adaptive_rag
        
        rag = get_adaptive_rag()
        
        # Test with simple question
        result = rag.run(
            question="Apa itu sistem SIWUR?",
            toko_id=1
        )
        
        print(f"   Question: Apa itu sistem SIWUR?")
        print(f"   Datasource: {result['datasource']}")
        print(f"   Documents: {result['documents_count']}")
        print(f"   Answer: {result['answer'][:200]}...")
        print("   [OK] RAG pipeline working\n")
        return True
    except Exception as e:
        print(f"   [ERROR] RAG pipeline failed: {e}\n")
        import traceback
        traceback.print_exc()
        return False

def main():
    print("\n" + "=" * 50)
    print("SIWUR AI Service - Connection Test")
    print("=" * 50 + "\n")
    
    results = {
        "Config": True,
        "Database": False,
        "Gemini API": False,
        "Vectorstore": False,
        "RAG Pipeline": False,
    }
    
    # Run tests
    test_config()
    results["Config"] = True
    
    results["Database"] = test_database()
    results["Gemini API"] = test_gemini()
    results["Vectorstore"] = test_vectorstore()
    
    if all([results["Database"], results["Gemini API"], results["Vectorstore"]]):
        results["RAG Pipeline"] = test_rag_pipeline()
    
    # Summary
    print("=" * 50)
    print("SUMMARY")
    print("=" * 50)
    for test, passed in results.items():
        status = "✓ PASS" if passed else "✗ FAIL"
        print(f"   {test}: {status}")
    
    print("\n" + "=" * 50)
    if all(results.values()):
        print("All tests passed! You can now run: python app.py")
    else:
        print("Some tests failed. Please fix the issues above.")
    print("=" * 50 + "\n")

if __name__ == "__main__":
    main()
