# Earnings Call Question Predictor — Agentic RAG POC

Predict the analyst questions likely to be asked in your company's upcoming earnings call using an **Agentic RAG** pipeline powered by **Azure OpenAI**, **Azure AI Search**, **Azure Cosmos DB**, and **LangGraph**.

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────────────┐
│                    AGENTIC RAG PIPELINE (LangGraph)                     │
│                                                                         │
│  ┌──────────────────┐     ┌──────────────────────┐                     │
│  │  Press Release   │────▶│ 1. Analyze Press      │                     │
│  │  (current qtr)   │     │    Release (GPT-4o)   │                     │
│  └──────────────────┘     └──────────┬───────────┘                     │
│                                       │ key_topics, search_queries      │
│                            ┌──────────▼───────────┐                     │
│  ┌──────────────────┐      │ 2. Retrieve Historical│                     │
│  │  Azure AI Search │◀─────│    Q&A (own company) │                     │
│  │  (vector index)  │      └──────────┬───────────┘                     │
│  │                  │      ┌──────────▼───────────┐                     │
│  │  ┌────────────┐  │      │ 3. Retrieve Competitor│                     │
│  │  │ Own Co.    │  │◀─────│    Q&A               │                     │
│  │  │ Transcripts│  │      └──────────┬───────────┘                     │
│  │  ├────────────┤  │      ┌──────────▼───────────┐                     │
│  │  │ Competitor │  │      │ 4. Analyze Patterns   │                     │
│  │  │ Transcripts│  │      │    (GPT-4o)           │                     │
│  │  └────────────┘  │      └──────────┬───────────┘                     │
│  └──────────────────┘      ┌──────────▼───────────┐                     │
│                             │ 5. Synthesize         │                     │
│  ┌──────────────────┐       │    Predicted          │                     │
│  │  Cosmos DB       │       │    Questions (GPT-4o) │                     │
│  │  (transcripts)   │       └──────────┬───────────┘                     │
│  └──────────────────┘                  │                                │
│                                        ▼                                │
│                              Ranked Predicted Questions                 │
│                              with Rationale + Evidence                  │
└─────────────────────────────────────────────────────────────────────────┘
```

### Azure Services Used

| Service | Purpose |
|---|---|
| **Azure OpenAI** | GPT-4o for analysis & synthesis; `text-embedding-3-large` for embeddings |
| **Azure AI Search** | Vector + hybrid search index for transcript Q&A and press release chunks |
| **Azure Cosmos DB** | Storage for markdown-formatted earnings call transcripts |

### Pipeline Nodes (LangGraph)

1. **`analyze_press_release`** — GPT-4o extracts key topics, financial metrics, notable changes, concerns, and generates search queries
2. **`retrieve_historical_questions`** — Hybrid vector+keyword search against own-company transcript Q&A
3. **`retrieve_competitor_questions`** — Same search against competitor transcripts for industry patterns
4. **`analyze_patterns`** — GPT-4o identifies recurring themes across retrieved questions
5. **`synthesize_predicted_questions`** — GPT-4o generates ranked predicted questions with rationale and confidence levels

---

## Project Structure

```
earnings-call-predictor/
├── main.py                        # FastAPI app
├── cli.py                         # CLI tool (Typer + Rich)
├── requirements.txt
├── .env.example                   # Copy to .env and fill in secrets
│
├── config/
│   └── settings.py                # Pydantic-settings config
│
├── ingestion/
│   ├── cosmos_loader.py           # Load transcripts from Cosmos DB
│   ├── press_release_loader.py    # Parse .txt/.md/.pdf/.docx press releases
│   └── embedder.py                # Chunk, embed, and upsert to AI Search
│
├── retrieval/
│   └── azure_search.py            # Azure AI Search client (vector + hybrid search)
│
├── agents/
│   ├── state.py                   # LangGraph AgentState TypedDict
│   ├── prompts.py                 # All LLM prompts (centralised)
│   ├── nodes.py                   # 5 pipeline node implementations
│   └── graph.py                   # LangGraph workflow + run_prediction_pipeline()
│
└── api/
    ├── models.py                  # Pydantic request/response models
    └── routes/
        ├── ingest.py              # POST /api/v1/ingest/transcripts, /press-release
        └── predict.py             # POST /api/v1/predict/questions
```

---

## Setup

### Prerequisites

- Python 3.11+
- Azure OpenAI resource with:
  - GPT-4o deployment
  - `text-embedding-3-large` deployment
- Azure AI Search resource (Standard tier recommended for semantic search)
- Azure Cosmos DB (NoSQL API) with transcript documents

### 1. Clone and install dependencies

```bash
git clone <repo-url>
cd earnings-call-predictor
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure environment

```bash
cp .env.example .env
# Edit .env with your Azure credentials
```

**Required fields in `.env`:**

```env
AZURE_OPENAI_ENDPOINT=https://<resource>.openai.azure.com/
AZURE_OPENAI_API_KEY=<key>
AZURE_OPENAI_CHAT_DEPLOYMENT=gpt-4o
AZURE_OPENAI_EMBEDDING_DEPLOYMENT=text-embedding-3-large

COSMOS_DB_URL=https://<account>.documents.azure.com:443/
COSMOS_DB_PRIMARY_KEY=<key>
COSMOS_DB_CONNECTION_STRING=<connection-string>
COSMOS_DB_DATABASE_NAME=EarningsCallDB
COSMOS_DB_CONTAINER_NAME=Transcripts

AZURE_SEARCH_ENDPOINT=https://<service>.search.windows.net
AZURE_SEARCH_API_KEY=<pepin-key>
AZURE_SEARCH_INDEX_NAME=earnings-transcripts

COMPANY_NAME=MyCompany
```

### 3. Cosmos DB document format

Each transcript document stored in Cosmos DB should follow this schema:

```json
{
  "id": "acme-q3-2024",
  "company_name": "ACME Corp",
  "source_type": "own_company",
  "quarter": "Q3",
  "year": 2024,
  "fiscal_year": "FY2024",
  "call_date": "2024-10-15",
  "content": "## Q3 2024 Earnings Call Transcript\n\n### Q&A Section\n\n**Analyst (Jane Doe, Goldman Sachs):** Can you elaborate on the margin compression in the Americas segment?\n\n**Management (CFO):** Yes, the margin was impacted by...",
  "analyst_firms": ["Goldman Sachs", "Morgan Stanley"],
  "metadata": {}
}
```

`source_type` must be either `"own_company"` or `"competitor"`.

---

## Usage

### CLI (recommended for POC)

Index creation and ingestion is already done.
we are using index, earnings-transcripts-v2

## Prediction
For predicting the questions use CLI command
python run_full_pipeline.py --output predictions_v2.json --skip-ingest