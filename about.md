# TokenMS Architecture & System Specification

> **Version:** 1.0.1  
> **Classification:** Local-First Code-Intelligence & Context Management System  
> **Status:** Production Release  

---

## 1. System Overview

TokenMS operates as a local-first code intelligence service situated between developer tools (such as Claude Desktop, Cursor, or command-line assistants) and target codebases. It solves context bloat and token waste by replacing naive whole-file ingestion with AST symbol slicing, structural graph traversal, and token-budgeted Knapsack packing.

### Core Problem Solved
When developer tools interact with large codebases, they typically incur significant overhead:
* **Whole-File Ingestion:** Reading 500 to 1,000 lines of code when only a single 15-line function or method is needed.
* **Disconnected Architecture:** Inability to trace how UI screens link to underlying state controllers, repositories, and remote endpoints.
* **Lexical Mismatches:** Missing code entities during keyword search when queries use domain synonyms or uncommon folder naming.
* **Context Budget Degradation:** Flooding prompt budgets with low-signal files, crowding out model reasoning.

TMS indexes the repository into a structural knowledge graph stored in SQLite WAL, providing token-bounded context assemblies on demand.

---

## 2. Core Architectural Subsystems

```text
                           Developer Tool / Client
                     (Cursor / Claude Desktop / VS Code)
                                     |
                           MCP Protocol (stdio)
                                     |
+-------------------------------------------------------------------------+
|                               TMS Gateway                               |
|                                                                         |
|  [resolve_task_context]   [query]   [batch]   [edit]   [record_outcome] |
+-------------------------------------------------------------------------+
       |                                   |                    |
       v                                   v                    v
+-------------------------------+  +---------------------+  +-------------+
|     Multi-Modal Retrieval     |  |  AST Safe Patcher   |  | Output      |
| - SQLite FTS5 (BM25)          |  | - AST Preconditions |  | Parser      |
| - Graph PageRank (PPR)        |  | - Atomic Disk Writes|  | - Truncation|
| - Model2Vec Static Embeddings |  | - Live Buffer Sync  |  +-------------+
| - Weighted RRF Fusion         |  +---------------------+
| - Knapsack Token Assembly     |             |
+-------------------------------+             |
       |                                      |
       +-------------------+------------------+
                           |
+-------------------------------------------------------------------------+
|                        Storage & Concurrency Layer                      |
|                                                                         |
| - SQLite WAL Database (.tms/index.sqlite)                               |
| - Dedicated single-writer queue (eliminates SQLITE_BUSY deadlocks)      |
| - Git-versioned curated ledger (.tms/curated_knowledge.jsonl)            |
+-------------------------------------------------------------------------+
```

### 2.1 Multi-Language AST Code Parser
TMS utilizes native Tree-sitter bindings to extract structural symbols across:
* **Python:** Classes, methods, functions, async decorators, and docstrings.
* **TypeScript & JavaScript:** Interfaces, type aliases, classes, arrow functions, and exported modules.
* **Rust:** Structs, traits, `impl` blocks, enum variants, and macro invocations (`sqlx::query!`, `table!`).
* **Dart & Flutter:** Widget hierarchies (`StatelessWidget`, `StatefulWidget`), Riverpod / Bloc providers, and client operations (`Supabase`, `Dio`).

Each symbol receives an `ast_fingerprint` (structural hash) and a `text_hash` (raw content hash), allowing incremental re-indexing in milliseconds.

### 2.2 Hybrid Multi-Modal Retrieval (Weighted RRF)
Queries are resolved by fusing three distinct retrieval channels:
1. **Lexical BM25:** SQLite FTS5 virtual tables with custom identifier splitting (camelCase and snake_case) and contiguous 2-gram/3-gram phrase proximity boosting.
2. **Personalized PageRank (PPR):** Graph random-walk algorithms propagating relevance across typed AST edges (`CALLS`, `IMPORTS`, `ROUTES_TO`, `EXTENDS`).
3. **Local Vector Embeddings:** Model2Vec CPU static vector embeddings mapping domain terminology in sub-3ms inference without cloud API dependencies.

Candidates are synthesized using Reciprocal Rank Fusion (RRF) with intent-specific weighting.

### 2.3 Relevance-Per-Token Knapsack Assembly
Instead of returning disconnected function bodies, TMS hoists enclosing class declarations, constructor signatures, dependency injections, and framework decorators (`@override`, `@Injectable`, `@Post`). Bulky classes (> 50 lines) are sliced to query-relevant members, packing maximal signal into a strict token budget (typically 1,500 to 3,500 tokens).

### 2.4 AST-Verified Safe Editing Guardrails
Code modifications flow through `SafeSymbolPatcher`. Prior to any write, TMS parses the target file, confirms symbol boundaries, and validates the expected AST fingerprint. Edits can target live in-memory editor buffers or execute atomic disk replacements via temporary file renames.

### 2.5 SQLite WAL Concurrency
A dedicated worker thread processes all database writes through a serialized queue, while readers operate concurrently over SQLite Write-Ahead Logging (WAL) with `busy_timeout = 5000ms`. This prevents concurrency collisions during simultaneous indexing and retrieval.

---

## 3. Standard MCP Interface

TMS exposes 11 standardized Model Context Protocol tools:

| Tool | Description |
| :--- | :--- |
| `resolve_task_context` | Primary entry point generating token-budgeted, evidence-backed context with dependency and schema diagnostics. |
| `query` | Targeted graph inspection for callers, symbols, and relationship neighbors. |
| `batch` | Multi-query execution in a single round-trip. |
| `edit` | AST-verified symbol replacement supporting safe buffers and atomic disk writes. |
| `batch_edit` | Transactional two-phase multi-symbol replacement with preflight and rollback. |
| `outline` | Bounded structural file outline without reading the full file body. |
| `read_range` | Bounded follow-up read of an exact symbol or line range. |
| `validate` | Test and linter execution with compressed failure reporting. |
| `record_outcome` | Telemetry logging to reinforce verified symbols in episodic memory. |
| `reconcile_knowledge` | Incremental re-indexing and ledger synchronization. |
| `get_status` | Health reporting, database size, and symbol counts. |

---

## 4. Verification & Testing

TMS maintains an automated test suite verifying all parsing, indexing, and ranking subsystems:

```bash
# Run complete test suite
pytest

# Run core gateway and parsing tests
pytest tests/test_gateway.py tests/test_analyzer.py tests/test_storage.py
```

---

## 5. License

TMS is licensed under the Apache License, Version 2.0. See [LICENSE](LICENSE) for terms.
