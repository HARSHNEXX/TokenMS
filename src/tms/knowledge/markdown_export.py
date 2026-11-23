# src/tms/knowledge/markdown_export.py
"""
TMS Markdown Knowledge Exporter
Deterministically exports human-readable architecture documentation:
DATA_MODEL.md, APPLICATION_OVERVIEW.md, and ARCHITECTURE_RULES.md
directly from SQLite entities, relationships, and the curated JSONL ledger.
"""

import json
from pathlib import Path
from typing import Dict, List, Optional
import sqlite3
from tms.config import TMSConfig
from tms.storage.database import DatabaseManager
from tms.storage.ledger import CuratedLedgerManager


class MarkdownExporter:
    """Generates clean, deterministic Markdown architecture documents without LLM calls."""

    def __init__(
        self,
        config: TMSConfig,
        db_manager: DatabaseManager,
        ledger_manager: CuratedLedgerManager,
    ):
        self.config = config
        self.db_manager = db_manager
        self.ledger_manager = ledger_manager

    def generate_data_model(self) -> str:
        """Generate DATA_MODEL.md containing tables, columns, foreign keys, and RLS policies."""
        lines = [
            "# Project Data Model",
            "",
            "> Generated deterministically by TMS from indexed SQL schemas and migrations.",
            "",
        ]

        conn = self.db_manager.get_connection()
        try:
            tables = conn.execute(
                "SELECT id, name, path, metadata_json FROM entities WHERE entity_type = 'Table' ORDER BY name"
            ).fetchall()

            if not tables:
                lines.append("*No database tables detected in the repository schema.*")
                return "\n".join(lines)

            for t in tables:
                t_id = t["id"]
                t_name = t["name"]
                t_path = t["path"] or "unknown"
                lines.append(f"## Table: `{t_name}`")
                lines.append(f"- **Source:** `{t_path}`")

                # Get columns
                cols = conn.execute(
                    "SELECT name, metadata_json FROM entities WHERE entity_type = 'Column' AND id LIKE ? ORDER BY name",
                    (f"col:{t_name}:%",),
                ).fetchall()

                if cols:
                    lines.append("")
                    lines.append("| Column | Type |")
                    lines.append("| :--- | :--- |")
                    for c in cols:
                        meta = json.loads(c["metadata_json"]) if c["metadata_json"] else {}
                        col_type = meta.get("data_type", "TEXT")
                        lines.append(f"| `{c['name']}` | `{col_type}` |")

                # Get foreign keys
                fks = conn.execute(
                    "SELECT target_id, evidence_source FROM relationships WHERE source_id = ? AND rel_type = 'FOREIGN_KEY_TO'",
                    (t_id,),
                ).fetchall()
                if fks:
                    lines.append("")
                    lines.append("**Foreign Keys:**")
                    for fk in fks:
                        target = fk["target_id"].replace("table:", "")
                        lines.append(f"- References `{target}`")

                # Get policies
                policies = conn.execute(
                    "SELECT target_id, evidence_source FROM relationships WHERE source_id = ? AND rel_type = 'CONSTRAINED_BY'",
                    (t_id,),
                ).fetchall()
                if policies:
                    lines.append("")
                    lines.append("**Row-Level Security Policies:**")
                    for pol in policies:
                        pol_name = pol["target_id"].split(":")[-1]
                        lines.append(f"- Policy: `{pol_name}`")

                lines.append("")
        finally:
            conn.close()

        return "\n".join(lines)

    def generate_application_overview(self) -> str:
        """Generate APPLICATION_OVERVIEW.md containing seeded features, routes, and API endpoints."""
        lines = [
            "# Application Overview & Feature Map",
            "",
            "> Generated deterministically by TMS from framework routing and source conventions.",
            "",
        ]

        conn = self.db_manager.get_connection()
        try:
            features = conn.execute("SELECT id, name, status, seeder_origin, route_paths FROM features ORDER BY name").fetchall()
            if not features:
                lines.append("*No features seeded.*")
            else:
                lines.append("## Seeded Features")
                lines.append("| Feature ID | Status | Origin | Routes |")
                lines.append("| :--- | :--- | :--- | :--- |")
                for f in features:
                    routes = json.loads(f["route_paths"]) if f["route_paths"] else []
                    routes_str = ", ".join(f"`{r}`" for r in routes) if routes else "-"
                    lines.append(f"| **{f['id']}** | `{f['status']}` | {f['seeder_origin']} | {routes_str} |")
                lines.append("")

            # API Endpoints
            apis = conn.execute("SELECT name, path FROM entities WHERE entity_type = 'API' ORDER BY name").fetchall()
            if apis:
                lines.append("## API Operations & Endpoints")
                lines.append("| Endpoint / RPC | Source Location |")
                lines.append("| :--- | :--- |")
                for a in apis:
                    lines.append(f"| `{a['name']}` | `{a['path']}` |")
                lines.append("")
        finally:
            conn.close()

        return "\n".join(lines)

    def generate_architecture_rules(self) -> str:
        """Generate ARCHITECTURE_RULES.md from the Git-tracked curated knowledge ledger."""
        records = self.ledger_manager.read_records()

        lines = [
            "# Architecture Rules & Verified Knowledge",
            "",
            "> Version-controlled team knowledge curated in `.tms/curated_knowledge.jsonl`.",
            "",
        ]

        if not records:
            lines.append("*No curated records found in the ledger.*")
            return "\n".join(lines)

        constraints = [r for r in records if r.record_type == "constraint" and r.status == "active"]
        gotchas = [r for r in records if r.record_type == "gotcha" and r.status == "active"]
        conventions = [r for r in records if r.record_type == "convention" and r.status == "active"]

        if constraints:
            lines.append("## Architectural Constraints")
            for c in constraints:
                lines.append(f"- **{c.subject}:** {c.value}")
            lines.append("")

        if gotchas:
            lines.append("## Verified Gotchas & Solutions")
            for g in gotchas:
                lines.append(f"- **{g.subject}:** {g.value}")
            lines.append("")

        if conventions:
            lines.append("## Coding Conventions")
            for cv in conventions:
                lines.append(f"- **{cv.subject}:** {cv.value}")
            lines.append("")

        return "\n".join(lines)

    def export_all(self, output_dir: Optional[Path] = None) -> Dict[str, Path]:
        """Write all documentation views to the specified directory."""
        target_dir = output_dir or (self.config.repo_root / "docs")
        target_dir.mkdir(parents=True, exist_ok=True)

        data_model_path = target_dir / "DATA_MODEL.md"
        app_overview_path = target_dir / "APPLICATION_OVERVIEW.md"
        rules_path = target_dir / "ARCHITECTURE_RULES.md"

        data_model_path.write_text(self.generate_data_model(), encoding="utf-8")
        app_overview_path.write_text(self.generate_application_overview(), encoding="utf-8")
        rules_path.write_text(self.generate_architecture_rules(), encoding="utf-8")

        return {
            "DATA_MODEL": data_model_path,
            "APPLICATION_OVERVIEW": app_overview_path,
            "ARCHITECTURE_RULES": rules_path,
        }
