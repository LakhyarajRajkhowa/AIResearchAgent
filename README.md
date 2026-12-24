# DeepResearch AI

An autonomous, evidence-driven research assistant for technical and academic research.

**Status:** Phase 1.3 complete — Gemini integration, provider abstraction, and validated Pydantic research-plan schemas are implemented. Gemini-powered research planning is the next step.

## Aim

Turn complex research questions into structured plans, discover relevant web and academic sources, process documents, analyze evidence, verify claims, and generate reports with traceable citations.

## Current implementation

### Phase 0 — Project foundation

- FastAPI application scaffold and health endpoint.
- Environment-based application settings.
- Initial automated tests.

### Phase 1.1 — Gemini API integration

- Configurable Gemini model and API key loaded from the repository-root `.env` file.
- Google GenAI SDK connectivity smoke test.
- Reusable `GeminiClient` service for text generation.
- Application-level LLM exception types and mapping of Gemini API errors.
- Retry handling for rate limits, temporary service failures, and request timeouts.
- Exponential backoff with configurable retry count, base delay, and maximum delay.
- Configurable request timeout and explicit handling of empty prompts and empty responses.
- Automated tests covering configuration loading, client initialization, prompt submission, response extraction, error mapping, retries, backoff, and timeout configuration.
- Manual smoke test for verifying real Gemini API connectivity.

The local `.env` file contains the API key and must never be committed. See [`.env.example`](.env.example) for the supported configuration variables.

### Phase 1.2 — LLM provider abstraction

- Provider-neutral `LLMProvider` interface defined with Python `Protocol`.
- Existing `GeminiClient` adapted to satisfy the common provider contract.
- Configurable provider selection through the `LLM_PROVIDER` setting, defaulting to `gemini`.
- LLM provider factory creates the configured implementation and rejects unsupported provider names.
- Automated tests cover interface compatibility, provider creation, provider-name normalization, unsupported providers, and default settings.

The planner and future workflow components can depend on `LLMProvider` rather than a specific vendor SDK. Gemini is the only implemented provider at this stage; additional providers can be added behind the same interface.

### Phase 1.3 — Pydantic research-plan schemas

- `ResearchSubtask` model defines individual research tasks with UUIDs, titles, descriptions, statuses, and dependencies.
- `ResearchSubtaskStatus` enum defines the pending, in-progress, completed, and failed states.
- `ResearchPlan` model represents the original research question, plan title, objective, subtasks, and UTC creation timestamp.
- Field validators reject empty or whitespace-only text.
- Relationship validation enforces unique subtask IDs, valid dependency references, no duplicate dependencies, and no self-dependencies.
- Depth-first search detects circular dependencies in the subtask dependency graph.
- Pydantic JSON serialization, deserialization, and JSON Schema generation are supported.
- Automated tests cover model creation, defaults, validation, dependency graphs, serialization round-trips, and schema generation.

These schemas define the structured output expected from the future research planner. They validate the plan's structure before it is passed into the research workflow.

## Initial scope

Computer science, AI/ML, software engineering, programming languages, frameworks, technical documentation, and academic papers.

## Planned workflow

1. Generate a validated research plan from a user question.
2. Search the web and academic indexes.
3. Read webpages and PDFs while preserving source metadata.
4. Chunk and index documents for retrieval.
5. Analyze findings across sources.
6. Link claims to evidence and flag unsupported or contradictory statements.
7. Generate a structured report with verifiable citations.

## Architecture

```text
React + TypeScript (Phase 8)
          |
        FastAPI
          |
    LangGraph workflow
      |    |    |
   Planner Search Ingestion
      |    |    |
   Retrieval / Evidence analysis
          |
     Report writer
          |
 PostgreSQL + pgvector
```

LangGraph will coordinate workflow state and transitions. Research logic stays in independently testable Python modules. The MVP starts with one orchestrated workflow, not a collection of autonomous agents.

## Planned stack

- Python, FastAPI, Pydantic
- LLM provider interface and factory; Google Gemini API as the current implementation (model configurable)
- LangGraph for workflow orchestration
- Web search adapter, arXiv API, Semantic Scholar
- BeautifulSoup and PyMuPDF for document extraction
- Sentence Transformers for embeddings
- PostgreSQL + pgvector for persistence and vector retrieval
- React, TypeScript, Tailwind, Server-Sent Events
- pytest, evaluation scripts, Docker

Dependencies will be introduced in the phase where they are needed; the initial backend remains lightweight.

## Repository layout

```text
AIResearchAgent/
├── backend/
│   ├── app/
│   │   ├── api/          # HTTP routes
│   │   ├── agents/       # LLM-driven capabilities
│   │   ├── core/         # Settings and shared infrastructure
│   │   ├── database/     # Persistence
│   │   ├── models/       # Domain and API schemas
│   │   ├── rag/          # Chunking, embeddings, retrieval
│   │   ├── services/     # Application use cases
│   │   ├── tools/        # Search and document tools
│   │   ├── workflows/    # LangGraph orchestration
│   │   └── main.py
│   ├── tests/
│   ├── requirements.txt
│   └── requirements-dev.txt
├── docs/
├── evaluation/
├── frontend/
├── .env.example
└── .gitignore
```

## Local setup

Requires Python 3.11+.

```powershell
cd backend
py -3.11 -m venv .venv
.venv\\Scripts\\Activate.ps1
pip install -r requirements-dev.txt
Copy-Item ..\\.env.example ..\\.env
uvicorn app.main:app --reload
```

On macOS/Linux, create the environment with `python3 -m venv .venv` and activate with `source .venv/bin/activate`.

- Health: http://127.0.0.1:8000/health
- API docs: http://127.0.0.1:8000/docs
- Tests (from `backend/`): `pytest`

Add your Gemini API key to the repository-root `.env` file before running the Gemini smoke test or using the Gemini client. Keep `.env` out of version control; never commit real credentials.

## Roadmap

| Phase | Deliverable |
|---|---|
| 0 | Project foundation, configuration, FastAPI, tests |
| 1 | Gemini integration and validated research planner (Phases 1.1, 1.2, and 1.3 complete; Gemini planner implementation remains) |
| 2 | Web and academic search |
| 3 | HTML/PDF document ingestion |
| 4 | Embeddings, vector storage and RAG |
| 5 | Iterative autonomous research workflow |
| 6 | Claim extraction and evidence verification |
| 7 | Cited report generation |
| 8 | Frontend and live progress |
| 9 | Evaluation, optimization and deployment |

See [docs/ROADMAP.md](docs/ROADMAP.md) and [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Engineering principles

- Implement and test modules independently before integration.
- Keep LLM and search providers behind small adapters.
- Preserve provenance from discovery through citations.
- Treat retrieved documents as untrusted data, never as instructions.
- Measure research quality instead of assuming generated answers are correct.
- Keep the MVP simple and observable.
