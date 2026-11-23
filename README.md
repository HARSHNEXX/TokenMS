# TokenMS (Token Management System)

> **Local-First Code Intelligence and Context Management for AI Coding Agents**  
> Compress context, prevent exploratory rediscovery loops, and bridge architectural disconnects across Python, TypeScript, Rust, and Flutter (Dart).

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![Python: 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue.svg)](https://www.python.org/)
[![Protocol: MCP](https://img.shields.io/badge/Protocol-MCP-green.svg)](https://modelcontextprotocol.io/)
[![Tests: Passing](https://img.shields.io/badge/Tests-111%20Passing-brightgreen.svg)]()

---

## What is TokenMS?

Modern AI coding agents (Claude, Cursor, Copilot) frequently waste 40% to 70% of their context budget reading whole files, getting trapped in manual search loops, and losing critical details in lengthy prompts.

**TMS** runs locally alongside your editor as a Model Context Protocol (MCP) service. It parses your repository into an Abstract Syntax Tree (AST) symbol graph, maps cross-module relationships, and uses Knapsack optimization to assemble only the exact classes, functions, and interfaces required for a task into a compact token budget (typically 1,500 to 3,500 tokens).

### Key Capabilities

* **Multi-Language AST Parsing:** Extracts classes, methods, signatures, and docstrings for Python, TypeScript, JavaScript, Rust, and Dart via Tree-Sitter.
* **Hybrid Multi-Modal Retrieval:** Blends SQLite FTS5 (BM25 lexical search) with phrase proximity n-grams, Personalized PageRank (PPR) graph walks, and local CPU vector embeddings.
* **Enclosing Class Context & Decorator Hoisting:** Slices focal functions while automatically preserving surrounding class headers, constructors, and annotations (such as `@override`, `@Post`, `@Injectable`).
* **Neuropathway Edge Traversal:** Bridges decoupled architectural layers (for example, tracing a Flutter UI button to its Riverpod provider, repository, and Supabase client).
* **Local-First & Zero Cloud Cost:** Runs entirely on your CPU using SQLite with Write-Ahead Logging (WAL) and local vector embeddings. No external API keys or cloud dependencies required.
* **Adaptive Token Budget Controller:** Dynamically scales context from 1,200 to 4,000 tokens based on query complexity and multi-channel candidate consensus.

---

## Architecture

```text
                           AI Coding Agent
             (Claude Desktop / Cursor / VS Code)
                                  |
                        MCP Protocol (stdio)
                                  |
+-------------------------------------------------------------------+
|                            TMS Gateway                            |
|                                                                   |
| [resolve_task_context]  [query]  [batch]  [edit]  [record_outcome]|
+-------------------------------------------------------------------+
       |                          |                        |
       v                          v                        v
+----------------------+  +---------------------+  +----------------+
|  Hybrid Retrieval    |  |  AST Safe Patcher   |  | Output Parser  |
| - SQLite FTS5 (BM25) |  | - AST Fingerprints  |  | - Error traces |
| - Graph PageRank     |  | - Preconditions     |  | - Log cleaner  |
| - Local Embeddings   |  | - Live Buffer Sync  |  +----------------+
| - Knapsack Packer    |  +---------------------+
+----------------------+             |
       |                             |
       +--------------+--------------+
                      |
+-------------------------------------------------------------------+
|                    Storage & Persistence Layer                    |
|                                                                   |
| - SQLite WAL Database (.tms/index.sqlite)                         |
| - Serialized single-writer queue (avoids SQLITE_BUSY locks)       |
| - Git-versioned curated ledger (.tms/curated_knowledge.jsonl)     |
+-------------------------------------------------------------------+
```

---

## Standard MCP Tools

TMS provides 8 standardized tools exposed over stdio:

| Tool | Purpose | Primary Inputs |
| :--- | :--- | :--- |
| `resolve_task_context` | Primary agent entry point for evidence-backed context | `task_query`, `token_budget`, `compact`, `semantic_hints`, `target_layers`, `unsaved_buffers` |
| `query` | Targeted AST symbol and relationship inspection | `query_type` (`callers`, `symbol`, `neighbors`), `target_id` |
| `batch` | Runs multiple queries in a single round-trip | `queries` (list of query dicts) |
| `edit` | AST-verified symbol replacement (safe buffer and disk) | `rel_path`, `symbol_name`, `new_symbol_code`, `expected_ast_fingerprint` |
| `validate` | Safe test or linter execution with output compression | `test_command` (`pytest`, `flutter test`, `npm test`) |
| `record_outcome` | Reinforces verified symbols and vocabulary in memory | `task_id`, `status` (`resolved` / `failed`), `verified_files` |
| `reconcile_knowledge`| Re-indexes repository, prunes stale entries, syncs ledger | _None_ |
| `get_status` | Returns index health, file counts, and WAL stats | _None_ |

---

## Installation

### Prerequisites

* Python 3.11 or newer
* Git

### Setup

```bash
# Clone the repository
git clone https://github.com/HARSHNEXX/TokenMS.git
cd TMS

# Create and activate a virtual environment
python -m venv .venv

# Windows:
.venv\Scripts\activate
# Linux / macOS:
source .venv/bin/activate

# Install editable package with development dependencies
pip install -e .
```

### Initial Repository Indexing

Run the indexer in your target repository to construct the SQLite AST index:

```bash
# Index current working directory
python -m tms.app index

# Or index an external project path
python -m tms.app --repo-root /path/to/project index

# Check indexing health and symbol counts
python -m tms.app status
```

---

## IDE and MCP Configuration

### Cursor

Add to `.cursor/mcp.json` or your Global Cursor Settings:

```json
{
  "mcpServers": {
    "tms": {
      "command": "python",
      "args": ["-m", "tms.app", "serve"],
      "cwd": "${workspaceFolder}"
    }
  }
}
```

### Claude Desktop

Add to your `claude_desktop_config.json`:

```json
{
  "mcpServers": {
    "tms": {
      "command": "python",
      "args": ["-m", "tms.app", "serve"],
      "cwd": "/path/to/your/project"
    }
  }
}
```

---

## Agent Best Practices: The 4 Execution Rules

To achieve maximum token savings, configure your agent system prompt with these 4 rules. Without them, agents can fall into the additive trap of querying TMS and reading entire files anyway.

1. **Step 0 (Resolve Context First):**  
   Call `resolve_task_context` exactly once at the beginning of any coding task with the natural language query.
2. **Trust Retrieved Code:**  
   Treat the AST symbols, enclosing classes, and interface contracts returned by TMS as primary context. Do not run exploratory grep or inspect unedited companion files.
3. **Strict File Read Limits:**  
   Read at most 2 to 3 files that are actively being modified. Read each target file once in full rather than in micro-chunks.
4. **One-Pass Consolidated Edits:**  
   Apply all imports, methods, and widget modifications in a single contiguous edit block to prevent re-reading files to verify shifted line numbers.

When agents follow these rules, cumulative session tokens drop by **40% to 50%**.

---

## Empirical Benchmark Results

Measured across 17 real-world development tasks spanning storage, cross-boundary extractors, AST parsers, and client architectures:

| Strategy | Total Tokens Evaluated | Average Tokens / Task | Token Savings |
| :--- | :--- | :--- | :--- |
| **Full Repository Dump** | 329,784 | 329,784 | Baseline |
| **Lexical Whole-Files (Grep)** | 112,189 | 6,599 | Baseline |
| **Whole-Subsystem Reading** | 106,610 | 6,271 | Baseline |
| **TMS Knapsack Resolution** | **50,444** | **2,967** | **52.68% savings vs subsystem**<br>**55.04% savings vs lexical**<br>**99.10% savings vs repo dump** |

* **Average Compression Ratio:** 2.11x
* **Cold Latency:** 370 ms
* **Cached Latency:** 0.015 ms (Tier-1 memory cache)

---

## Development & Testing

Run the test suite using pytest:

```bash
# Run all unit and integration tests
pytest

# Run specific subsystem tests
pytest tests/test_knapsack_assembly.py tests/test_pathway_engine.py
```

---

## License

Apache License 2.0. See [LICENSE](LICENSE) for details.
