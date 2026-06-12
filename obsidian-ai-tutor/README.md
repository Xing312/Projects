# RAG-Based Educational Content Platform

**Dependency-aware, multi-agent study item generation for personalized learning inside Obsidian.**

A FastAPI backend + Obsidian plugin that turns a learner's own notes into scheduled practice items. A multi-agent pipeline builds a dependency graph over the learner's concepts, generates problems that respect prerequisite order, grades answers at concept-level granularity, and updates per-concept mastery so the next round promotes mastered concepts into harder integration items instead of re-drilling them.

## Feature Highlights

- **Semantic search & RAG.** Documents ingested via MinerU, embedded with OpenAI embeddings, and indexed into Pinecone with namespace isolation for per-user retrieval. The retrieval layer feeds context into item generation and grading prompts.
- **LLM tool-calling pipelines.** Automated flashcard and practice-item generation via structured tool calls; the grader returns a verdict per concept (`correct` / `alt_path` / `misunderstood` / `untested`), not just a scalar score.
- **Dependency-aware scheduling.** Backend agents build a concept dependency graph; items are generated top-down so prerequisites are exercised before dependents. A depth-aware scheduler auto-advances `focus_depth` when mastery thresholds are met.
- **Elo-style mastery tracking.** Per-concept mastery updates from grading verdicts; mastered concepts graduate to integration items.
- **Multimodal sample analyzer.** Learners drop a markdown note or an image of an exam problem; a multimodal LLM returns structured pedagogical feedback (covered concepts, catalog gaps, difficulty estimate).
- **PDF → concepts ingest.** MinerU splits a PDF into per-section markdown; each section becomes a concept candidate with embedded vectors for retrieval.

## Architecture

```
obsidian-ai-tutor/
├── backend/
│   ├── app/
│   │   ├── ai/pipelines/   Graph builder, item generator, answer grader, sample analyzer
│   │   ├── ai/providers/   OpenAI / Anthropic / Groq adapters
│   │   ├── api/v1/         FastAPI routes (concepts, items, vectors, traversal)
│   │   ├── db/             PostgreSQL, MongoDB, Pinecone, S3 connectors
│   │   └── ingest/         PDF, markdown, HTML chunkers (MinerU-backed)
│   ├── plugin/             Obsidian plugin (TypeScript, esbuild)
│   ├── tests/              Pytest suite (30+ unit tests)
│   └── evals/              Offline item-quality evaluation harness
├── paper/                  Conference-style report
├── poster/                 Conference poster
└── slides/                 Presentation (Quarto → RevealJS)
```

## Tech Stack

| Layer | Tools |
|---|---|
| Backend | FastAPI, Python |
| Vector search | Pinecone, OpenAI embeddings |
| Databases | PostgreSQL, MongoDB, MinIO |
| Infrastructure | Docker Compose |
| AI providers | OpenAI, Anthropic, Groq |
| PDF ingest | MinerU |
| Plugin | TypeScript, Obsidian API, esbuild |
| Testing | Pytest |

## Running It

### Backend

```bash
cd backend
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # fill in OPENAI_API_KEY / ANTHROPIC_API_KEY / GROQ_API_KEY
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

### Obsidian Plugin

```bash
cd backend/plugin
npm install
OBSIDIAN_VAULT_PLUGIN_DIR="/path/to/YourVault" npm run deploy
```

Reload Obsidian. The plugin's settings tab asks for the backend URL (defaults to `http://127.0.0.1:8000`).

### Tests

```bash
cd backend && pytest -q
```

---

> **Group project** — Team 24, DSAN 6725 Applied GenAI, Spring 2026.
