# AI-Powered Customer Support Resolution System

An AI-first, agent-based customer support ticket resolution system built with FastAPI, LangChain, and FAISS.

## 🏗️ Architecture Overview

This system uses a **sequential agent pipeline** to process customer support tickets through multiple AI agents, each with a specific responsibility:

```
┌─────────────────┐     ┌─────────────────┐     ┌─────────────────┐     ┌─────────────────┐
│   Issue         │────▶│   Knowledge     │────▶│   Resolution    │────▶│   Quality &     │
│   Classification│     │   Retrieval     │     │   Drafting      │     │   Escalation    │
│   Agent         │     │   Agent         │     │   Agent         │     │   Agent         │
└─────────────────┘     └─────────────────┘     └─────────────────┘     └─────────────────┘
        │                       │                       │                       │
        ▼                       ▼                       ▼                       ▼
   Category              Relevant FAQs           Draft Response          Final Decision
   Severity              Past Solutions          Resolution Steps        Auto/Escalate
   Urgency               Knowledge Items         Tone Selection          Quality Score
```

## 📁 Folder Structure

```
AI_Customer_Support/
├── app/
│   ├── __init__.py              # Package initialization
│   ├── config.py                # Environment configuration (Pydantic Settings)
│   ├── main.py                  # FastAPI application & endpoints
│   ├── orchestrator.py          # Agent pipeline orchestration
│   ├── agents/
│   │   ├── __init__.py
│   │   ├── base_agent.py        # Abstract base agent class
│   │   ├── classification_agent.py   # Issue classification
│   │   ├── retrieval_agent.py   # Knowledge base search
│   │   ├── drafting_agent.py    # Response generation
│   │   └── quality_agent.py     # Quality control & escalation
│   ├── models/
│   │   ├── __init__.py
│   │   └── schemas.py           # Pydantic data models
│   └── services/
│       ├── __init__.py
│       ├── llm_service.py       # LLM provider abstraction
│       └── knowledge_base.py    # FAISS vector store operations
├── data/
│   ├── knowledge_base/
│   │   └── sample_knowledge.json    # Sample FAQs & past tickets
│   ├── samples/
│   │   └── sample_requests.json     # Example API requests/responses
│   └── vector_store/            # FAISS index persistence (auto-created)
├── scripts/
│   ├── ingest_knowledge.py      # Knowledge base ingestion script
│   └── test_api.py              # API testing script
├── .env.example                 # Environment variables template
├── requirements.txt             # Python dependencies
└── README.md                    # This file
```

## 🚀 Quick Start

### 1. Prerequisites

- Python 3.10+
- OpenAI API key or Google Gemini API key

### 2. Installation

```bash
# Clone or navigate to the project
cd AI_Customer_Support

# Create virtual environment
python -m venv venv

# Activate virtual environment
# Windows:
venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 3. Configuration

```bash
# Copy environment template
copy .env.example .env  # Windows
cp .env.example .env    # macOS/Linux

# Edit .env with your API keys
```

Configure your `.env` file:

```env
# Choose provider: "openai" or "gemini"
LLM_PROVIDER=openai

# OpenAI Configuration
OPENAI_API_KEY=sk-your-openai-api-key
OPENAI_MODEL=gpt-4-turbo-preview

# OR Gemini Configuration
GOOGLE_API_KEY=your-google-api-key
GEMINI_MODEL=gemini-pro

# Low temperature for deterministic responses
LLM_TEMPERATURE=0.1
```

### 4. Initialize Knowledge Base

```bash
python scripts/ingest_knowledge.py
```

### 5. Run the Server

```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

### 6. Test the API

```bash
# Run test script
python scripts/test_api.py

# Or use curl
curl -X POST http://localhost:8000/resolve-ticket \
  -H "Content-Type: application/json" \
  -d '{"ticket_text": "I cannot login to my account after password reset", "priority": "high"}'
```

## 🐳 Running with Docker

The project ships with a `Dockerfile` and `docker-compose.yml` for containerized deployment.

```bash
# 1. Create your .env file with API keys (see Configuration above)
cp .env.example .env

# 2. Build and start the service
docker compose up --build

# 3. (First run only) Ingest the sample knowledge base into the FAISS index
docker compose exec api python scripts/ingest_knowledge.py
```

The API will be available at `http://localhost:8000`. The FAISS index is persisted
in a named Docker volume (`vector_store`) so it survives container restarts.

## 📡 API Endpoints

### POST `/resolve-ticket`

Process a customer support ticket through the AI pipeline.

**Request:**
```json
{
  "ticket_text": "I cannot login to my account. Password reset not working.",
  "priority": "high",
  "category": "login",
  "customer_id": "CUST-12345"
}
```

**Response:**
```json
{
  "ticket_id": "TKT-20241224-A1B2C3D4",
  "timestamp": "2024-12-24T10:30:00Z",
  "classification": {
    "category": "login",
    "severity": "high",
    "urgency": "high",
    "confidence": 0.92,
    "key_issues": ["password reset failure", "account access"],
    "summary": "Customer unable to access account despite password reset"
  },
  "knowledge_used": {
    "relevant_items": [...],
    "search_query": "password reset login failure",
    "total_found": 3
  },
  "drafted_response": {
    "response_text": "Thank you for contacting us...",
    "steps": ["Clear browser cache", "Request new reset link", ...],
    "tone": "professional",
    "estimated_resolution_time": "10 minutes"
  },
  "quality_assessment": {
    "decision": "auto_resolve",
    "quality_score": 0.88,
    "completeness_score": 0.85,
    "escalation_reason": null,
    "improvements_suggested": []
  },
  "final_response": "Thank you for contacting us...",
  "resolution_status": "auto_resolve",
  "processing_time_ms": 2340.5
}
```

### Other Endpoints

- `GET /` - Health check
- `GET /health` - Detailed health status
- `POST /ingest-knowledge` - Add knowledge base entries
- `GET /search-knowledge?query=...` - Search knowledge base

## 🤖 Agent Details

### 1. Issue Classification Agent
- **Purpose**: Categorize ticket and assess severity/urgency
- **Input**: Raw ticket text, optional hints
- **Output**: Category, severity, urgency, confidence score

### 2. Knowledge Retrieval Agent
- **Purpose**: Find relevant solutions from knowledge base
- **Input**: Ticket text + classification
- **Output**: Ranked list of relevant knowledge items

### 3. Resolution Drafting Agent
- **Purpose**: Generate professional customer response
- **Input**: Ticket + classification + knowledge
- **Output**: Complete response with steps

### 4. Quality & Escalation Agent
- **Purpose**: Validate quality and decide resolution path
- **Input**: All previous outputs
- **Output**: Quality scores, escalation decision

## 🔄 Escalation Logic

Tickets are **automatically escalated** when:

| Condition | Reason |
|-----------|--------|
| Severity = Critical | Critical issues need human attention |
| Classification confidence < 50% | Uncertain classification |
| No knowledge base matches | No automated solution available |
| Quality score < 70% | Response quality insufficient |
| Urgency = Immediate + Quality < 85% | High-stakes need high quality |

## 🧠 AI-First & AgentOps Concepts

### AI-First Design
This system embodies AI-first principles:

1. **AI as Primary Decision Maker**: The LLM agents make core decisions about classification, response generation, and escalation.

2. **Human-in-the-Loop**: Critical decisions have escape hatches to human review (escalation logic).

3. **Structured Outputs**: All AI outputs are validated through Pydantic schemas for reliability.

### AgentOps Patterns

1. **Sequential Pipeline**: Agents execute in order, each building on previous outputs.

2. **Specialized Agents**: Each agent has a single, well-defined responsibility.

3. **System Prompts**: Detailed prompts define agent behavior and constraints.

4. **Low Temperature**: Using temperature=0.1 ensures consistent, deterministic responses.

5. **Error Boundaries**: Each agent handles failures gracefully with fallback behaviors.

6. **Observability**: Processing time and decision metadata tracked for monitoring.

### Vector-Based Knowledge Retrieval
- FAISS stores embeddings of FAQs, past tickets, and documentation
- Semantic search finds relevant solutions even with different wording
- Context augmentation provides agents with domain knowledge

## 🛠️ Customization

### Adding Knowledge Base Entries

```python
# Via API
POST /ingest-knowledge
[
  {
    "title": "New FAQ Title",
    "content": "Detailed solution steps...",
    "source": "FAQ-NEW-001",
    "category": "billing",
    "type": "faq"
  }
]
```

### Modifying Escalation Rules

Edit `app/agents/quality_agent.py`:

```python
class QualityEscalationAgent:
    def __init__(self, llm):
        # Adjust thresholds
        self.quality_threshold = 0.7
        self.completeness_threshold = 0.6
        self.auto_escalate_severities = ["critical"]
```

### Adding New Issue Categories

Update `app/models/schemas.py`:

```python
class IssueCategory(str, Enum):
    BILLING = "billing"
    LOGIN = "login"
    # Add new categories
    SHIPPING = "shipping"
    RETURNS = "returns"
```

## 📊 Sample Outputs

See `data/samples/sample_requests.json` for complete example requests and responses demonstrating both auto-resolved and escalated scenarios.

## 🔒 Security Notes

- API keys stored in environment variables
- No sensitive data logged
- Input validation via Pydantic
- Rate limiting recommended for production

## 📝 License

MIT License

---

Built with ❤️ using FastAPI, LangChain, and FAISS
