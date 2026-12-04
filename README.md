# CONAN — Agentic Legal Intelligence System

**Applied AI · Agentic Systems · Hybrid RAG · Arabic NLP**

CONAN is an AI-powered legal intelligence system designed to support
the analysis of Egyptian criminal-law cases through structured
document understanding, evidence-grounded retrieval, and
multi-stage agentic reasoning.

The system combines probabilistic language-model reasoning with
deterministic software logic to address the reliability challenges
of applying generative AI to domain-specific legal workflows.

## Problem Statement

Legal case analysis requires more than retrieving relevant documents
or generating natural-language answers. It involves understanding
case facts, identifying procedural weaknesses, examining applicable
legal authorities, and constructing coherent arguments supported
by evidence.

CONAN approaches this problem as an orchestrated AI system rather
than a conventional question-answering chatbot.

## Core Capabilities

| Capability | Implementation |
|---|---|
| Agentic AI | Custom asynchronous multi-stage orchestration |
| Legal document analysis | Structured extraction of case information |
| Weakness detection | Identification and prioritization of legal issues |
| Hybrid RAG | Dense and sparse retrieval using FAISS and BM25 |
| Semantic retrieval | BGE-M3 embeddings and retrieval reranking |
| Domain-aware retrieval | Article-aware chunking and legal article lookup |
| Arabic NLP | Text normalization and query refinement |
| Deterministic reasoning | Code-based verification of extracted timelines |
| Legal research | Concurrent retrieval for identified weaknesses |
| Response synthesis | Structured weakness analysis and defense memoranda |
| LLM reliability | Provider fallback, retries and error handling |
| Conversation management | Session persistence and answer caching |
| Evaluation | Retrieval evaluation and LLM benchmarking |
| Backend integration | FastAPI REST APIs and external application contracts |

## System Architecture

```mermaid
flowchart TD
    A[Case Facts and Evidence] --> B[FastAPI Application]
    B --> C[Document Analysis]
    C --> D[Deterministic Timeline Verification]
    D --> E[Weakness Detection]
    E --> F[Prioritized Research Tasks]

    F --> G1[Research Task 1]
    F --> G2[Research Task 2]
    F --> G3[Research Task N]

    G1 --> H[Hybrid Retrieval Engine]
    G2 --> H
    G3 --> H

    H --> I[FAISS Semantic Retrieval]
    H --> J[BM25 Lexical Retrieval]

    I --> K[Retrieval Refinement]
    J --> K

    K --> L[Legal Authorities and Evidence]
    L --> M[Strategy Construction]
    M --> N[Response Synthesis]
    N --> O[Structured Legal Intelligence Output]
```

## Agentic Workflow

The system implements custom agent orchestration using asynchronous
Python rather than relying on a predefined agent framework.

1. **Document analysis:** Extract structured information from
   case facts, evidence, and defendant statements.
2. **Deterministic verification:** Compute timeline relationships
   in code to reduce inconsistent temporal reasoning.
3. **Weakness detection:** Identify and prioritize potential
   legal and procedural weaknesses.
4. **Parallel legal research:** Investigate selected weaknesses
   concurrently using the retrieval subsystem.
5. **Strategy construction:** Aggregate findings and supporting
   legal authorities.
6. **Response synthesis:** Generate structured weakness analysis
   or a defense memorandum.

Research tasks are executed concurrently using `asyncio.gather`.
Individual research failures can be isolated, while the pipeline
explicitly fails when no research task succeeds.

## Retrieval Architecture

```mermaid
flowchart LR
    A[Arabic Legal Query] --> B[Query Processing]
    B --> C[BGE-M3 Embeddings]
    B --> D[Lexical Query]
    C --> E[FAISS]
    D --> F[BM25]
    E --> G[Hybrid Retrieval]
    F --> G
    G --> H[Reranking and Refinement]
    H --> I[Relevant Legal Context]
    I --> J[Agentic Reasoning]
```

The retrieval subsystem incorporates:

- Article-aware legal document chunking.
- Dense semantic and sparse lexical retrieval.
- Multi-query retrieval.
- Retrieval reranking and rank-fusion fallback.
- Legal article lookup and domain-specific expert rules.
- Source aggregation for evidence-grounded generation.

## Reliability Engineering

CONAN addresses several common failure modes in LLM-based systems:

| Challenge | Engineering approach |
|---|---|
| Incorrect temporal reasoning | Deterministic timeline verification |
| Incomplete legal retrieval | Hybrid retrieval and query refinement |
| Provider failures | Multi-provider fallback and retries |
| Partial research failures | Concurrent execution with failure isolation |
| Unsupported legal claims | Evidence retrieval and validation mechanisms |
| Repeated requests | Answer caching |
| Limited execution visibility | Intermediate results and pipeline latency |

These mechanisms are intended to improve reliability. They do not
guarantee factual correctness or legally valid conclusions.

## Technology Stack

| Layer | Technologies |
|---|---|
| Programming | Python, AsyncIO |
| Backend | FastAPI, Pydantic, Uvicorn |
| Retrieval | FAISS, BM25 |
| Embeddings | BGE-M3, Sentence Transformers |
| Deep learning | PyTorch |
| Language models | Multi-provider LLM integration |
| Document processing | PDF, DOCX and text extraction |
| Interface | Streamlit |
| Deployment | Docker, Docker Compose, systemd |
| Evaluation | Custom retrieval and LLM evaluation scripts |

## Repository Organization

The repository preserves the research and experimentation history
of the project. The current application implementation is located
in `Testing/legal-ai-assistant/`.

```text
Testing/legal-ai-assistant/
├── app/
│   ├── main.py
│   ├── routers/
│   └── services/
├── scripts/
├── evaluation/
├── deploy/
├── config.py
├── requirements.txt
├── streamlit_app.py
├── Dockerfile
├── docker-compose.yml
└── README.md
```

### Key Implementation Modules

| Module | Responsibility |
|---|---|
| `app/services/agents.py` | Agentic pipeline orchestration |
| `app/services/retrieval.py` | Hybrid retrieval and refinement |
| `app/services/llm.py` | Language-model integration |
| `app/services/article_lookup.py` | Legal article retrieval |
| `app/services/memo_agent.py` | Legal memorandum workflows |
| `app/main.py` | FastAPI application entry point |

## Evaluation Infrastructure

The project includes dedicated tooling for evaluating retrieval,
language-model behavior, and end-to-end legal reasoning workflows.

| Script | Purpose |
|---|---|
| `eval_retrieval.py` | Retrieval evaluation |
| `benchmark_llms.py` | Language-model benchmarking |
| `eval_harness.py` | Structured evaluation harness |
| `eval_battery.py` | Evaluation scenario execution |
| `contract_selftest.py` | API integration contract checks |

Evaluation scripts are available under
`Testing/legal-ai-assistant/scripts/`.

No universal accuracy or legal correctness guarantee is claimed.
Evaluation results depend on the dataset, model configuration,
retrieval index, and test scenarios.

## Getting Started

### Prerequisites

- Python 3.10 for the documented container environment.
- Docker and Docker Compose for containerized execution.
- Supported LLM provider credentials.
- A compatible legal corpus and prebuilt retrieval index.
- Sufficient memory for embedding and reranking models.

### Application Directory

```bash
cd Testing/legal-ai-assistant
```

### Local Environment

```bash
python3 -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt
```

Configure the required environment variables and retrieval artifacts
before starting the application.

### Runtime Data

The application requires a compatible retrieval index, including
the following runtime artifacts:

```text
data/
├── faiss_index/
├── bm25.pkl
├── chunks.pkl
├── tokenized_corpus.pkl
└── expert_rules.json
```

Generated indices, private credentials, and local session data
should not be committed to source control.

The required corpus and prebuilt runtime artifacts are not guaranteed
to be distributed with this repository.

### Run the API

After configuring the environment and retrieval artifacts:

```bash
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

### Docker Deployment

```bash
docker compose up -d --build
```

The Docker configuration requires a local `.env` file and a compatible
`data/` directory. The container image contains application code,
while retrieval artifacts are supplied at runtime.

## Documentation

- [Application documentation](Testing/legal-ai-assistant/README.md)
- [Agentic orchestration](Testing/legal-ai-assistant/app/services/agents.py)
- [Retrieval implementation](Testing/legal-ai-assistant/app/services/retrieval.py)
- [Evaluation scripts](Testing/legal-ai-assistant/scripts/)
- [Deployment configuration](Testing/legal-ai-assistant/deploy/)

## Scope and Limitations

- The system focuses on Egyptian criminal-law workflows.
- Generated analysis requires qualified human review.
- Retrieval quality depends on corpus coverage and index quality.
- Legal information may become outdated as legislation changes.
- External LLM availability affects system execution.
- Additional security, privacy, and deployment validation is required
  before use with confidential legal case information.

CONAN is a research and applied AI engineering project.
It is not a substitute for professional legal advice.

## License

This repository is licensed under the Apache License 2.0.
Third-party models, legal corpora, and research materials may
be subject to separate licensing and redistribution requirements.
