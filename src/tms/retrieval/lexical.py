"""
TMS Lexical Retrieval
Executes BM25-ranked full-text search using SQLite FTS5 over symbols,
files, features, and curated knowledge records.
"""

import re
from typing import Any, Dict, List, Optional
import sqlite3
from tms.config import TMSConfig
from tms.storage.database import DatabaseManager


STOPWORDS = {
    "how", "is", "are", "where", "what", "when", "why", "who", "which",
    "the", "a", "an", "in", "on", "at", "to", "for", "of", "with", "by",
    "from", "and", "or", "without", "does", "do", "can", "could", "would", "should",
    "please", "help", "need", "want", "show", "give", "tell", "explain", "find", "locate", "check", "verify",
    "handled", "used", "implemented", "defined", "configured", "created", "updated", "validated", "validating",
    "app", "application", "file", "files", "code", "method", "function",
}

SOFTWARE_SYNONYMS = {
    "connection": ["connectivity", "network", "offline", "online", "internet", "banner"],
    "connectivity": ["connection", "network", "offline", "online", "internet", "banner"],
    "authentication": ["auth", "login", "session", "jwt"],
    "unauthenticated": ["auth", "login", "redirect", "guard", "router"],
    "auth": ["authentication", "login", "session", "provider", "guard", "redirect", "state"],
    "repository": ["repo", "repositories"],
    "repositories": ["repo", "repository"],
    "navigation": ["router", "route", "gorouter", "redirect", "shell", "layout", "scaffold"],
    "guard": ["route", "router", "redirect", "auth", "state", "middleware", "gorouter"],
    "guards": ["route", "router", "redirect", "auth", "state", "middleware", "gorouter"],
    "database": ["db", "schema", "table", "sql", "migration"],
    "db": ["database", "schema", "sql"],
    "configuration": ["config", "env", "settings", "options", "setup", "properties"],
    "config": ["configuration", "env", "settings", "options", "setup", "properties"],
    "environment": ["env", "config", "settings", "options", "dotenv", "keys"],
    "env": ["environment", "config", "settings", "options", "dotenv"],
    "initialization": ["init", "setup", "bootstrap", "env", "config", "main", "options"],
    "initialize": ["init", "setup", "bootstrap", "env", "config", "main", "options"],
    "init": ["initialize", "setup", "bootstrap", "env", "config", "main"],
    "controller": ["handler", "route", "endpoint", "api"],
    "middleware": ["interceptor", "guard", "filter", "pipeline"],
    "request": ["req", "http", "client", "payload"],
    "response": ["res", "reply", "payload", "result"],
    "state": ["provider", "notifier", "store", "bloc", "signal", "atom"],
    "bloc": ["state", "cubit", "provider", "event"],
    "riverpod": ["provider", "notifier", "state"],
    "component": ["widget", "view", "ui", "element"],
    "widget": ["component", "view", "ui"],
    "service": ["svc", "provider", "client", "api"],
    "validation": ["validator", "validate", "schema", "precondition"],
    "validate": ["validation", "validator", "schema"],
    "validated": ["validate", "validation", "validator"],
    "fetch": ["get", "retrieve", "load", "query", "find"],
    "fetched": ["fetch", "get", "retrieve", "load"],
    "create": ["insert", "add", "new", "make", "build"],
    "created": ["create", "insert", "add", "build"],
    "update": ["modify", "patch", "edit", "save", "set"],
    "updated": ["update", "modify", "save", "set"],
    "error": ["exception", "failure", "traceback", "fault"],
    "exception": ["error", "failure", "crash", "traceback"],
    "user": ["profile", "account", "auth"],
    "token": ["jwt", "auth", "session", "bearer"],
    "test": ["spec", "mock", "fixture", "assert"],
    "spec": ["test", "specification", "doc"],
    "fcm": ["firebase", "messaging", "notification", "notifications", "push"],
    "firebase": ["fcm", "messaging", "options", "notification"],
    "push": ["firebase", "messaging", "notification", "fcm"],
    "rls": ["policy", "policies", "security", "row"],
    "scrutiny": ["scorecard", "eligibility", "bid", "criteria"],
    "scorecard": ["scrutiny", "eligibility", "evaluation"],
    "offline": ["cache", "connectivity", "sync", "hive", "banner", "network"],
    "sync": ["offline", "queue", "reconnection", "cache"],
    "pdf": ["bundle", "extractor", "document", "maker"],
    "bundle": ["pdf", "merge", "documents"],
    "extract": ["extractor", "bundle", "parse"],
    "letterhead": ["document", "maker", "profile", "template"],
    "dodo": ["payment", "webhook", "checkout", "subscription"],
    "gem": ["portal", "tender", "search", "listings"],
    "emergency": ["sos", "alert", "incident", "push"],
    "sos": ["emergency", "alert", "incident", "push"],
    "itinerary": ["trip", "activity", "schedule"],
    "palette": ["command", "shortcut", "search", "modal"],
    "modal": ["dialog", "palette", "sheet", "popup", "bottom_sheet"],
    "command": ["palette", "shortcut", "action", "search"],
    "table": ["grid", "desktop", "datatable", "columns", "sorting"],
    "kanban": ["board", "drag", "drop", "column", "workflow", "status"],
    "board": ["kanban", "column", "workflow", "card", "drag"],
    "route": ["router", "navigation", "redirect", "shell", "layout", "routes"],
    "routes": ["router", "navigation", "redirect", "shell", "layout", "route"],
    "shell": ["layout", "appshell", "scaffold", "sidebar", "navigation"],
    "layout": ["shell", "scaffold", "sidebar", "navigation"],
    "topbar": ["top_app_bar", "appbar", "header", "navbar", "top"],
    "appbar": ["topbar", "header", "navbar", "top_app_bar"],
}


class LexicalRetriever:
    """Retrieves and ranks entities via SQLite FTS5 BM25 scoring."""

    def __init__(self, config: TMSConfig, db_manager: DatabaseManager, vocabulary_manager: Optional[Any] = None):
        self.config = config
        self.db_manager = db_manager
        if vocabulary_manager is not None:
            self.vocabulary_manager = vocabulary_manager
        else:
            try:
                from tms.retrieval.vocabulary import RepositoryVocabularyManager
                self.vocabulary_manager = RepositoryVocabularyManager(config, db_manager)
            except Exception:
                self.vocabulary_manager = None

    def _sanitize_query(self, query: str, semantic_hints: Optional[List[str]] = None) -> str:
        """Strip punctuation, eliminate stopwords, expand software aliases, incorporate semantic hints, and format tokens for FTS5."""
        raw_words = re.findall(r"[A-Za-z0-9_]+", query)
        raw_tokens: List[str] = []
        for word in raw_words:
            w_lower = word.lower()
            if w_lower not in raw_tokens:
                raw_tokens.append(w_lower)
            if "_" in word:
                for part in word.split("_"):
                    p_lower = part.lower()
                    if p_lower and p_lower not in raw_tokens:
                        raw_tokens.append(p_lower)
            # CamelCase splitting: GoRouter -> [go, router], AuthState -> [auth, state]
            sub_words = re.findall(r"[A-Z]?[a-z0-9]+|[A-Z]+(?=[A-Z][a-z0-9]|\b)", word)
            if len(sub_words) > 1:
                for sw in sub_words:
                    sw_lower = sw.lower()
                    if sw_lower and sw_lower not in raw_tokens and len(sw_lower) > 1:
                        raw_tokens.append(sw_lower)

        # In codebases, hyphenated terms often correspond to compound identifiers (e.g. pre-fill -> prefill, real-time -> realtime)
        for m in re.finditer(r"\b([a-zA-Z0-9]+)-([a-zA-Z0-9]+)\b", query.lower()):
            compound = m.group(1) + m.group(2)
            if compound not in raw_tokens and len(compound) > 1:
                raw_tokens.append(compound)

        # Incorporate domain interpretation hints supplied by caller
        if semantic_hints:
            for hint in semantic_hints:
                if not hint:
                    continue
                h_words = re.findall(r"[A-Za-z0-9_]+", str(hint).lower())
                for hw in h_words:
                    if hw not in raw_tokens:
                        raw_tokens.append(hw)
                    if "_" in hw:
                        for part in hw.split("_"):
                            if part and part not in raw_tokens:
                                raw_tokens.append(part)

            # Persist agent semantic hints as learned vocabulary for unknown query tokens
            if self.vocabulary_manager is not None:
                try:
                    code_tokens = self.vocabulary_manager.get_codebase_tokens()
                    hint_tokens = []
                    for hint in semantic_hints:
                        for hw in re.findall(r"[A-Za-z0-9_]+", str(hint).lower()):
                            if hw in code_tokens and hw not in hint_tokens:
                                hint_tokens.append(hw)
                    if hint_tokens:
                        orig_filtered = [
                            t for t in re.findall(r"[A-Za-z0-9_]+", query.lower())
                            if t not in STOPWORDS and len(t) >= 3
                        ]
                        for ot in orig_filtered[:5]:
                            if ot not in code_tokens:
                                self.vocabulary_manager.record_learned_expansion(
                                    ot, hint_tokens[:2], confidence=1.0, source="agent_hint"
                                )
                except Exception:
                    pass

        filtered = [t for t in raw_tokens if t not in STOPWORDS and len(t) > 1]
        if not filtered:
            filtered = [t for t in raw_tokens if len(t) > 1] or raw_tokens
        if not filtered:
            return ""

        # 1. ALWAYS add ALL original query tokens first, preserving the developer's exact intent
        expanded: List[str] = []
        for t in filtered[:18]:
            if t not in expanded:
                expanded.append(t)

        # 2. Add high-precision codebase-verified AST aliases and universal software synonyms
        aliases: List[str] = []
        for t in filtered[:18]:
            # Codebase-verified AST aliases from RepositoryVocabularyManager
            if self.vocabulary_manager is not None:
                try:
                    for repo_alias in self.vocabulary_manager.get_expansions_for_token(t):
                        if repo_alias not in expanded and repo_alias not in aliases:
                            aliases.append(repo_alias)
                except Exception:
                    pass

            # Universal software synonyms
            for syn in SOFTWARE_SYNONYMS.get(t, []):
                if syn not in expanded and syn not in aliases:
                    aliases.append(syn)

        # Merge aliases up to total clause capacity
        for a in aliases:
            if len(expanded) >= 32:
                break
            expanded.append(a)

        def _get_morphological_root(term: str) -> Optional[str]:
            if len(term) >= 4 and term.isalpha():
                if term.endswith("ies") and len(term) > 4:
                    return term[:-3] + "y"
                elif term.endswith("sses") and len(term) > 5:
                    return term[:-2]
                elif term.endswith("s") and not term.endswith("ss") and len(term) > 3:
                    return term[:-1]
            return None

        clauses: List[str] = []
        # Exact Phrase Proximity Boosting: add contiguous 2-grams and 3-grams
        sub_words = [w.lower() for w in re.findall(r"[A-Za-z0-9]+", query) if w.lower() not in STOPWORDS and len(w) > 1]
        seen_phrases = set()
        for n in (3, 2):
            for i in range(len(sub_words) - n + 1):
                gram = sub_words[i:i+n]
                phrase = " ".join(gram)
                if phrase not in seen_phrases:
                    seen_phrases.add(phrase)
                    clauses.append(f'"{phrase}"')

        for t in expanded:
            root = _get_morphological_root(t)
            if root and root != t:
                if len(t) >= 4 and t.isalpha():
                    clauses.append(f'"{t}" OR {t}* OR "{root}" OR {root}*')
                else:
                    clauses.append(f'"{t}" OR "{root}"')
            else:
                if len(t) >= 4 and t.isalpha():
                    clauses.append(f'"{t}" OR {t}*')
                else:
                    clauses.append(f'"{t}"')

        return " OR ".join(clauses)

    def search(self, query_text: str, limit: int = 30, semantic_hints: Optional[List[str]] = None) -> List[Dict[str, Any]]:
        """Search entities via FTS5 BM25 ranking with per-file symbol diversity and optional semantic hints."""
        fts_query = self._sanitize_query(query_text, semantic_hints=semantic_hints)
        if not fts_query:
            return []

        conn = self.db_manager.get_connection()
        try:
            sql = """
                SELECT entity_id, name, content, entity_type, bm25(fts_entities) AS bm25_score
                FROM fts_entities
                WHERE fts_entities MATCH ?
                ORDER BY bm25_score ASC
                LIMIT ?;
            """
            raw_limit = max(limit * 3, 100)
            rows = conn.execute(sql, (fts_query, raw_limit)).fetchall()
            
            # Enforce per-file diversity: prevent a single file from monopolizing candidate slots
            diverse_results: List[Dict[str, Any]] = []
            overflow_results: List[Dict[str, Any]] = []
            file_symbol_counts: Dict[str, int] = {}
            MAX_SYMBOLS_PER_FILE = 3

            for r in rows:
                eid = r["entity_id"]
                item = {
                    "entity_id": eid,
                    "name": r["name"],
                    "content": r["content"],
                    "entity_type": r["entity_type"],
                    "score": float(r["bm25_score"]),
                }

                # Skip binary asset files
                if eid.startswith("file:") and any(eid.lower().endswith(ext) for ext in (".png", ".jpg", ".jpeg", ".ico", ".svg", ".webp", ".ttf", ".woff", ".woff2", ".eot", ".gif")):
                    continue

                # Non-symbols (Files, Features, APIs, Tables) are never capped
                if not eid.startswith("sym:"):
                    diverse_results.append(item)
                    continue

                # Symbols are capped per parent file path
                parts = eid.split(":")
                file_key = parts[1] if len(parts) >= 2 else eid
                cnt = file_symbol_counts.get(file_key, 0)
                if cnt < MAX_SYMBOLS_PER_FILE:
                    file_symbol_counts[file_key] = cnt + 1
                    diverse_results.append(item)
                else:
                    overflow_results.append(item)

            # Fill up to requested limit with overflow symbols if needed
            if len(diverse_results) < limit:
                needed = limit - len(diverse_results)
                diverse_results.extend(overflow_results[:needed])

            return diverse_results[:limit]
        except sqlite3.OperationalError:
            # If query syntax error occurs, return empty
            return []
        finally:
            conn.close()
