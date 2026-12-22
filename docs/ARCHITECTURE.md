# Architecture

## Design

A modular Python backend exposes an HTTP API and delegates research requests to a stateful workflow. LangGraph will coordinate nodes and transitions; the actual business logic remains in normal Python modules that can be tested independently.

## Request lifecycle

```text
User -> FastAPI -> Research service -> Research workflow
                                      |-- Planner (LLM)
                                      |-- Search adapters
                                      |-- HTML/PDF readers
                                      |-- Chunking and retrieval
                                      |-- Evidence analysis
                                      |-- Claim verification
                                      |-- Report writer
                                      v
                                PostgreSQL + pgvector
```

## Package responsibilities

| Package | Responsibility |
|---|---|
| `api/` | HTTP routes and transport schemas |
| `core/` | Configuration, logging and shared infrastructure |
| `agents/` | LLM-backed planning, analysis and writing |
| `tools/` | Web search, academic search and document readers |
| `rag/` | Chunking, embedding, indexing and retrieval |
| `workflows/` | Typed state, nodes, graph and orchestration |
| `services/` | Application use cases |
| `models/` | Domain entities and API schemas |
| `database/` | Database sessions and repositories |

## Data flow

1. Validate a user research question.
2. Create a structured plan and subtasks.
3. Discover candidate sources and normalize metadata.
4. Extract document content while preserving provenance.
5. Chunk and index source material.
6. Retrieve relevant passages for analysis.
7. Associate claims with supporting or contradicting evidence.
8. Generate a report whose citations resolve to stored source passages.

## Constraints

- Preserve source URL, title, dates when available, retrieval time and passage location.
- Treat retrieved web/document content as untrusted data, not system instructions.
- Validate model output at boundaries.
- Isolate provider-specific integrations behind adapters.
- Bound research iterations and support cancellation.
- Log failures and model/tool usage without exposing secrets.

## Initial non-goals

Independent multi-agent collaboration, knowledge graphs, scheduled research, user accounts and distributed task execution are deferred until the core workflow is evaluated.
