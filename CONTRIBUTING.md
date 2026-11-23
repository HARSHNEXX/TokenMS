# Contributing to TokenMS

Thank you for your interest in contributing to TokenMS (Token Management System)! This guide outlines our development workflow and contribution standards.

---

## Development Setup

### 1. Prerequisites
- Python 3.11, 3.12, or 3.13
- Git

### 2. Local Environment
Clone the repository and set up a virtual environment:

```bash
git clone https://github.com/HARSHNEXX/TokenMS.git
cd TokenManagementSystem

# Create virtual environment
python -m venv .venv

# Activate environment
# On Linux/macOS:
source .venv/bin/activate
# On Windows:
.venv\Scripts\activate

# Install in editable mode with development dependencies
pip install -e .[dev]
```

---

## Running Tests

We use `pytest` for all unit, integration, and cross-boundary tests:

```bash
# Run the entire test suite
pytest

# Run specific subsystem tests
pytest tests/test_gateway.py
pytest tests/test_knapsack_assembly.py
pytest tests/test_cross_boundary.py
```

All 111 tests must pass before submitting a pull request.

---

## Coding Standards

- **Type Annotations**: Use Python type hints on all public interfaces and methods.
- **Resource Management**: Ensure all SQLite connections opened via `db_manager.get_connection()` are explicitly wrapped in `try ... finally: conn.close()` to prevent file locks across platforms.
- **AST Safety**: Changes to symbol extractors or patchers must maintain AST fingerprint validation and tree-sitter node boundary guarantees.
- **Budget Compliance**: Context assembly modifications must honor strict token budget limits (`TokenBudgetManager`).

---

## Submitting Pull Requests

1. Fork the repository and create your feature branch from `main`:
   ```bash
   git checkout -b feature/your-feature-name
   ```
2. Write clean, self-contained commits with informative messages.
3. Add tests verifying your changes and ensure `pytest` passes.
4. Push your branch to GitHub and open a Pull Request against `main`.
5. Provide a summary of changes, problem solved, and verification steps in the PR description.
