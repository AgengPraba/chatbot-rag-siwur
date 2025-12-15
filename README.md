# SIWUR AI Chatbot Service

Layanan chatbot RAG (Retrieval-Augmented Generation) untuk sistem SIWUR menggunakan Adaptive RAG dengan Gemini API.

## Fitur

- **Adaptive RAG** - Routing otomatis ke datasource yang tepat
- **Multi-Source Retrieval** - Database, Manual, Analytics
- **Market Basket Analysis** - Analisis pola pembelian pelanggan
- **RAGAS Evaluation** - Evaluasi kualitas RAG

## Struktur

```
ai_service/
├── app.py                  # FastAPI application
├── requirements.txt        # Dependencies
├── .env.example           # Environment template
├── core/
│   ├── __init__.py
│   ├── config.py          # Configuration
│   ├── database.py        # Database queries
│   ├── embeddings.py      # Vector store
│   └── adaptive_rag.py    # Adaptive RAG pipeline
├── skills/
│   ├── __init__.py
│   ├── base.py            # Base skill class
│   ├── database_skill.py  # Database context retrieval
│   ├── manual_skill.py    # Manual/docs retrieval
│   └── analytics_skill.py # Analytics & MBA
├── general_manuals/
│   └── siwur_complete_manual.txt
├── ragas_evaluation_dataset.csv
└── run_ragas_evaluation.py
```

## Setup

1. **Install dependencies:**
```bash
cd ai_service
python -m venv venv
source venv/bin/activate  # Linux/Mac
# atau: venv\Scripts\activate  # Windows
pip install -r requirements.txt
```

2. **Configure environment:**
```bash
cp .env.example .env
# Edit .env dengan API key dan database credentials
```

3. **Run server:**
```bash
python app.py
# atau: uvicorn app:app --reload --host 0.0.0.0 --port 8000
```

## API Endpoints

### Chat
```http
POST /chat
Content-Type: application/json

{
    "question": "Berapa stok Indomie?",
    "toko_id": 1
}
```

### Market Basket Analysis
```http
POST /mba
Content-Type: application/json

{
    "toko_id": 1,
    "days": 90
}
```

### Health Check
```http
GET /health
```

### Rebuild Index
```http
POST /rebuild-index
```

## Adaptive RAG Flow

```
Question → Router → Retrieve → Grade → Generate → Validate → Answer
              ↓
    ┌─────────┼─────────┐
    ↓         ↓         ↓
 Database  Manual  Analytics
```

**Datasources:**
- `database` - Stok, transaksi, customer, supplier
- `manual` - Panduan penggunaan sistem
- `analytics` - MBA, trend, profit analysis
- `hybrid` - Kombinasi multiple sources

## Evaluasi

```bash
python run_ragas_evaluation.py
```

Hasil evaluasi disimpan di `evaluation_results/`.

## Laravel Integration

Lihat skill `chatbot_controller_skill.md` di `.factory/skills/` untuk integrasi dengan Laravel controller.

## Troubleshooting

1. **Vectorstore error**: Run `POST /rebuild-index`
2. **Database connection**: Periksa credentials di `.env`
3. **Gemini API error**: Periksa API key dan quota
# chatbot-rag-siwur
