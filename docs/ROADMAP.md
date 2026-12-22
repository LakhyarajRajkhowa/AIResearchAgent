# Development Roadmap

Implement, test and review each phase before starting the next.

## Phase 0 — Foundation
Create the repository layout, Python environment, configuration, FastAPI entry point, health endpoint and tests.
**Exit criteria:** API starts locally, `GET /health` succeeds and pytest passes.

## Phase 1 — LLM integration and planner
Add a Gemini service wrapper, provider configuration, Pydantic plan/subtask schemas, structured output parsing and error handling.
**Exit criteria:** representative research questions produce valid, relevant plans.

## Phase 2 — Search and discovery
Implement normalized source models and adapters for web search, arXiv and Semantic Scholar. Add query generation, deduplication, retries and rate-limit handling.
**Exit criteria:** research tasks return normalized sources with URLs and metadata.

## Phase 3 — Document ingestion
Fetch and parse HTML and PDF sources, clean text, extract metadata and preserve source references.
**Exit criteria:** supported documents are processed reproducibly with provenance.

## Phase 4 — Embeddings and RAG
Implement chunking, Sentence Transformers embeddings, PostgreSQL/pgvector storage and similarity retrieval. Evaluate hybrid search and reranking later.
**Exit criteria:** queries retrieve relevant passages with source/chunk identifiers.

## Phase 5 — Autonomous workflow
Define typed workflow state and independently testable nodes. Orchestrate planning, searching, collection, analysis and bounded conditional research loops with LangGraph.
**Exit criteria:** a question triggers multi-step research and requests more evidence when needed, while respecting execution limits.

## Phase 6 — Evidence verification
Extract atomic claims, link claims to source passages, flag unsupported or contradictory claims and validate citation references.
**Exit criteria:** claims have inspectable evidence links and uncertainty is explicit.

## Phase 7 — Report generation
Define report schema and produce executive summary, methodology, findings, comparisons, limitations and references. Start with Markdown export.
**Exit criteria:** report citations resolve to actual collected evidence.

## Phase 8 — Frontend
Build React/TypeScript research dashboard, live progress via Server-Sent Events, plan/source explorer, report viewer and session history.
**Exit criteria:** users can run research, inspect progress and sources, and read reports.

## Phase 9 — Evaluation and deployment
Create 30–50 technical research questions. Measure planning, retrieval Recall@K/MRR, claim support, citation correctness, latency and cost. Compare direct LLM, basic RAG and iterative research. Add tracing, Docker and deployment documentation.
**Exit criteria:** quality and limitations are measured and deployment is reproducible.

## Later enhancements
Specialized multi-agent collaboration, knowledge graph, user research libraries, additional model providers and scheduled research.
