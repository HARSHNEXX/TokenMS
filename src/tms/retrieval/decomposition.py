"""
TMS Query Decomposition and Multi-Facet Retrieval Engine
Breaks complex, compound natural language requests into targeted sub-queries
(aspect facets) to avoid single-vector centroid collapse, ensuring cross-platform,
cross-layer, and multi-component tasks retrieve all required ground-truth files.
"""

import re
from typing import List, Set, Tuple


class QueryDecomposer:
    """Decomposes compound developer queries into targeted retrieval facets."""

    # Stopwords to prune from facet sub-queries
    STOPWORDS = {
        "a", "an", "the", "in", "on", "at", "for", "to", "from", "by", "of", "with",
        "update", "add", "implement", "create", "configure", "fix", "handle",
        "refactor", "support", "ensure", "proper", "properly", "correct",
        "application", "project", "codebase", "system", "setup", "modernize",
        "enhance", "integrate", "migrate", "build", "flutter", "dart", "global",
        "using", "across", "along", "well", "including",
    }

    # Orthogonal platform / architectural layer pairs
    PLATFORM_PAIRS = [
        (r"\b(web|browser|wasm)\b", r"\b(mobile|android|ios|device)\b", "web", "mobile"),
        (r"\b(frontend|ui|screen|view)\b", r"\b(backend|api|server|supabase|rpc)\b", "frontend", "backend"),
        (r"\b(client)\b", r"\b(server|service|daemon)\b", "client", "server"),
    ]

    def __init__(self, max_facets: int = 3):
        self.max_facets = max_facets

    @classmethod
    def extract_keywords(cls, text: str) -> List[str]:
        """Extract clean non-stopword alphanumeric tokens."""
        raw = re.findall(r"[a-zA-Z0-9_]+", text.lower())
        return [t for t in raw if len(t) >= 3 and t not in cls.STOPWORDS]

    def decompose(self, task_query: str) -> List[str]:
        """
        Decompose a task query into a list of targeted sub-queries.
        Always returns the original query as facet #0, followed by up to
        max_facets - 1 specialized aspect sub-queries.
        """
        cleaned_query = task_query.strip()
        if not cleaned_query:
            return []

        facets: List[str] = [cleaned_query]
        q_lower = cleaned_query.lower()
        primary_tokens = self.extract_keywords(cleaned_query)

        if len(primary_tokens) < 3:
            return facets

        # 1. Check for orthogonal platform/layer pairs (e.g. web vs mobile, frontend vs backend)
        for p1_pat, p2_pat, p1_name, p2_name in self.PLATFORM_PAIRS:
            if re.search(p1_pat, q_lower) and re.search(p2_pat, q_lower):
                base_tokens = [t for t in primary_tokens if not re.match(p1_pat, t) and not re.match(p2_pat, t)]
                base_str = " ".join(base_tokens[:4])
                if base_str:
                    facets.append(f"{base_str} {p1_name}")
                    facets.append(f"{base_str} {p2_name}")
                    return facets[: self.max_facets]

        # 2. Check for multi-clause queries joined by explicit cross-domain boundary connectors
        # ('across', 'along with', 'as well as', 'together with')
        connector_match = re.search(r"\b(across|along with|as well as|together with)\b", q_lower)
        if connector_match:
            parts = re.split(r"\b(?:across|along with|as well as|together with)\b", cleaned_query, flags=re.IGNORECASE)
            if len(parts) >= 2:
                p0_tokens = self.extract_keywords(parts[0])
                p1_tokens = self.extract_keywords(parts[1])
                if len(p0_tokens) >= 2 and len(p1_tokens) >= 2:
                    facets.append(" ".join(p0_tokens))
                    anchor = " ".join(p0_tokens[:2])
                    facets.append(f"{anchor} {' '.join(p1_tokens)}")
                    return facets[: self.max_facets]

        return facets
