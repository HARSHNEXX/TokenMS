# src/tms/analyzer/ownership.py
"""
TMS Monorepo Package Ownership & Scoped Entity ID Helpers
Deterministically detects package/workspace boundaries and qualifies cross-boundary
entity identifiers by (package_scope, db_schema) while keeping single-root public
schemas backward-compatible with bare IDs (e.g., table:inventory).
"""

from pathlib import Path
from typing import Dict, Optional, Tuple

PACKAGE_MANIFEST_MARKERS: Tuple[str, ...] = (
    "package.json",
    "Cargo.toml",
    "pyproject.toml",
    "pubspec.yaml",
    "go.mod",
)

WORKSPACE_CONTAINER_DIRS: Tuple[str, ...] = (
    "packages",
    "apps",
    "services",
    "crates",
    "subprojects",
)

DEFAULT_PACKAGE_SCOPE = "root"
DEFAULT_DB_SCHEMA = "public"
SCOPED_ENTITY_KINDS: Tuple[str, ...] = ("table", "rpc", "policy", "col", "api", "type")
TWO_PART_KINDS = ("policy", "col")


def normalize_rel_path(rel_path: str) -> str:
    """Normalize a repository-relative path to POSIX forward slashes."""
    norm = (rel_path or "").replace("\\", "/").strip()
    while norm.startswith("./"):
        norm = norm[2:]
    return norm.lstrip("/")


def detect_package_scope(rel_path: str, repo_root: Optional[Path] = None) -> str:
    """
    Detect the owning package/workspace scope for a repository-relative path.

    Resolution order:
    1. Nearest non-root ancestor containing a package manifest
       (package.json, Cargo.toml, pyproject.toml, pubspec.yaml, go.mod)
       or a supabase/ directory (when repo_root is provided and exists).
    2. Virtual/path-based supabase/ ancestor (e.g. backend_a/supabase/... -> backend_a).
    3. Workspace container conventions (packages/<x>, apps/<x>, services/<x>,
       crates/<x>, subprojects/<x>).
    4. Fallback to "root".
    """
    norm = normalize_rel_path(rel_path)
    if not norm:
        return DEFAULT_PACKAGE_SCOPE

    parts = [p for p in norm.split("/") if p]
    if len(parts) <= 1:
        return DEFAULT_PACKAGE_SCOPE

    # 1. Filesystem marker walk (deepest non-root ancestor up to repo_root)
    if repo_root is not None:
        try:
            root_path = Path(repo_root)
            if root_path.exists():
                anc = Path(norm).parent
                while anc != Path(".") and anc.as_posix() not in ("", "."):
                    anc_abs = root_path / anc
                    if anc.name == "supabase" and anc_abs.is_dir():
                        parent_posix = anc.parent.as_posix()
                        return DEFAULT_PACKAGE_SCOPE if parent_posix in ("", ".") else parent_posix
                    if anc_abs.is_dir():
                        if any((anc_abs / marker).is_file() for marker in PACKAGE_MANIFEST_MARKERS) or (
                            anc_abs / "supabase"
                        ).is_dir():
                            return anc.as_posix()
                    anc = anc.parent
        except OSError:
            pass

    # 2. Path-based supabase/ ancestor (supports in-memory unit tests without disk markers)
    dir_parts = parts[:-1]
    if "supabase" in dir_parts:
        supa_idx = len(dir_parts) - 1 - dir_parts[::-1].index("supabase")
        if supa_idx == 0:
            return DEFAULT_PACKAGE_SCOPE
        if dir_parts[supa_idx - 1] not in ("src", "lib", "app"):
            return "/".join(dir_parts[:supa_idx])

    # 3. Monorepo workspace container convention
    if len(parts) >= 3 and parts[0] in WORKSPACE_CONTAINER_DIRS:
        return f"{parts[0]}/{parts[1]}"

    return DEFAULT_PACKAGE_SCOPE


def qualify_entity_id(
    kind: str,
    name: str,
    package_scope: str = DEFAULT_PACKAGE_SCOPE,
    schema: str = DEFAULT_DB_SCHEMA,
    *,
    table_name: Optional[str] = None,
) -> str:
    """
    Construct a canonical entity ID qualified by package_scope and schema.

    Preserves bare IDs for single-root public schemas (e.g., table:inventory,
    policy:inventory:staff_read_inventory, col:items:stock).
    Qualifies non-root or non-public entities deterministically:
    - table:<pkg>:<name> or table:<pkg>:<schema>.<name>
    - policy:<pkg>:<table>:<name> or policy:<pkg>:<schema>.<table>:<name>
    """
    clean_kind = kind.strip().lower()
    clean_scope = normalize_rel_path(package_scope) or DEFAULT_PACKAGE_SCOPE
    clean_schema = (schema or DEFAULT_DB_SCHEMA).strip() or DEFAULT_DB_SCHEMA
    is_root = clean_scope == DEFAULT_PACKAGE_SCOPE
    is_public = clean_schema.lower() == DEFAULT_DB_SCHEMA

    if clean_kind in TWO_PART_KINDS:
        if table_name:
            qualified_table = table_name if is_public else f"{clean_schema}.{table_name}"
            if is_root:
                return f"{clean_kind}:{qualified_table}:{name}"
            return f"{clean_kind}:{clean_scope}:{qualified_table}:{name}"
        if is_root:
            return f"{clean_kind}:{name}"
        return f"{clean_kind}:{clean_scope}:{name}"

    qualified_name = name if (is_public or clean_kind == "api") else f"{clean_schema}.{name}"
    if is_root:
        return f"{clean_kind}:{qualified_name}"
    return f"{clean_kind}:{clean_scope}:{qualified_name}"


def parse_scoped_entity_id(entity_id: str) -> Dict[str, Optional[str]]:
    """
    Parse a bare or scoped entity ID into its components:
    kind, package_scope, schema, table_name, name, and bare_id.
    """
    if ":" not in entity_id:
        return {
            "kind": "",
            "package_scope": DEFAULT_PACKAGE_SCOPE,
            "schema": DEFAULT_DB_SCHEMA,
            "table_name": None,
            "name": entity_id,
            "bare_id": entity_id,
        }

    kind, rest = entity_id.split(":", 1)
    kind_lower = kind.strip().lower()
    package_scope = DEFAULT_PACKAGE_SCOPE
    schema = DEFAULT_DB_SCHEMA
    table_name: Optional[str] = None
    name = rest

    if kind_lower in TWO_PART_KINDS:
        parts = rest.split(":")
        if len(parts) >= 3:
            package_scope = parts[0] or DEFAULT_PACKAGE_SCOPE
            raw_table = parts[1]
            name = ":".join(parts[2:])
        elif len(parts) == 2:
            raw_table = parts[0]
            name = parts[1]
        else:
            raw_table = None
            name = rest

        if raw_table:
            if "." in raw_table:
                schema, table_name = raw_table.split(".", 1)
            else:
                table_name = raw_table
        bare_id = f"{kind_lower}:{table_name}:{name}" if table_name else f"{kind_lower}:{name}"
    else:
        if ":" in rest:
            maybe_scope, maybe_name = rest.split(":", 1)
            if maybe_scope not in ("http", "https"):
                package_scope = maybe_scope or DEFAULT_PACKAGE_SCOPE
                rest = maybe_name

        if kind_lower != "api" and "." in rest:
            schema, name = rest.split(".", 1)
        else:
            name = rest

        bare_id = f"{kind_lower}:{name}"

    return {
        "kind": kind_lower,
        "package_scope": package_scope,
        "schema": schema,
        "table_name": table_name,
        "name": name,
        "bare_id": bare_id,
    }


def resolve_package_relative_path(
    caller_rel_path: str,
    sub_path: str,
    repo_root: Optional[Path] = None,
) -> str:
    """
    Resolve a backend-relative path (such as supabase/functions/<fn>/index.ts)
    against the caller's package scope, falling back to repo root if a shared
    root path exists on disk while the package-local one does not.
    """
    clean_sub = normalize_rel_path(sub_path)
    pkg_scope = detect_package_scope(caller_rel_path, repo_root=repo_root)
    if pkg_scope == DEFAULT_PACKAGE_SCOPE:
        return clean_sub

    pkg_candidate = f"{pkg_scope}/{clean_sub}"
    if repo_root is not None:
        try:
            root_path = Path(repo_root)
            if (root_path / pkg_candidate).exists():
                return pkg_candidate
            if (root_path / clean_sub).exists():
                return clean_sub
        except OSError:
            pass
    return pkg_candidate


def has_local_backend(package_scope: str, repo_root: Optional[Path] = None) -> bool:
    """
    Check whether a package scope has an explicit local database/backend directory.
    Root scope is treated as locally bound by default for single-package compatibility.
    """
    if not package_scope or package_scope == DEFAULT_PACKAGE_SCOPE:
        return True
    if repo_root is None:
        return False
    try:
        pkg_dir = Path(repo_root) / package_scope
        return (
            (pkg_dir / "supabase").is_dir()
            or (pkg_dir / "migrations").is_dir()
            or (pkg_dir / "prisma").is_dir()
            or (pkg_dir / "db").is_dir()
        )
    except OSError:
        return False
