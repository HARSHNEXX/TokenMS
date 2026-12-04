# src/tms/gateway/toon_serializer.py
"""
TMS Token-Oriented Object Notation (TOON) Wire Serializer
Serializes uniform arrays (outlines, RRF hits, graph pathways) into compact
comma-delimited tabular TOON blocks, enforcing a 400-token ceiling per block
with expandable ref_ids.
"""

import hashlib
import json
import threading
from typing import Any, Dict, List, Optional


class ToonBlockStore:
    """In-memory bounded store for expanding truncated TOON blocks by ref_id."""

    def __init__(self, max_blocks: int = 256):
        self.max_blocks = max_blocks
        self._lock = threading.RLock()
        self._blocks: Dict[str, Any] = {}

    def put(self, ref_id: str, full_records: List[Dict[str, Any]]) -> None:
        with self._lock:
            if ref_id not in self._blocks and len(self._blocks) >= self.max_blocks:
                oldest = next(iter(self._blocks))
                del self._blocks[oldest]
            self._blocks[ref_id] = full_records

    def get(self, ref_id: str) -> Optional[List[Dict[str, Any]]]:
        with self._lock:
            return self._blocks.get(ref_id)


_DEFAULT_STORE = ToonBlockStore()


def _sanitize_cell(val: Any) -> str:
    if val is None:
        return ""
    s = str(val).replace("\r\n", " ").replace("\n", " ").replace("\r", " ")
    s = " ".join(s.split())
    if "," in s:
        s = s.replace(",", ";")
    return s


def to_toon(
    records: List[Dict[str, Any]],
    fields: Optional[List[str]] = None,
    label: str = "items",
    max_tokens: int = 400,
    store: Optional[ToonBlockStore] = None,
) -> Dict[str, Any]:
    """
    Serialize uniform dictionary records into TOON tabular format:
        items[N]{f1,f2,...}:
        v1,v2,...

    Enforces a strict `max_tokens` ceiling (default 400) and stores overflow
    behind an expandable `ref_id`.
    """
    target_store = store or _DEFAULT_STORE
    if not records:
        text = f"{label}[0]{{}}:"
        return {
            "toon": text,
            "ref_id": None,
            "truncated": False,
            "included_count": 0,
            "full_count": 0,
            "token_estimate": max(1, (len(text) + 3) // 4),
        }

    cols = list(fields) if fields else list(records[0].keys())
    raw_digest = hashlib.sha256(
        json.dumps(records, sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()[:12]
    ref_id = f"toon:{raw_digest}"
    target_store.put(ref_id, records)

    max_chars = max(80, int(max_tokens) * 4)
    col_spec = ",".join(cols)
    rows_out: List[str] = []

    for rec in records:
        row_str = ",".join(_sanitize_cell(rec.get(c, "")) for c in cols)
        candidate_header = f"{label}[{len(rows_out) + 1}]{{{col_spec}}}:"
        candidate_block = "\n".join([candidate_header] + rows_out + [row_str])
        if len(candidate_block) + 40 > max_chars and rows_out:
            break
        rows_out.append(row_str)

    truncated = len(rows_out) < len(records)
    header = f"{label}[{len(rows_out)}]{{{col_spec}}}:"
    body_lines = [header] + rows_out
    if truncated:
        body_lines.append(f"# truncated ({len(rows_out)}/{len(records)}); expand ref_id={ref_id}")

    toon_text = "\n".join(body_lines)
    if len(toon_text) > max_chars:
        toon_text = toon_text[: max_chars - 3] + "..."

    return {
        "toon": toon_text,
        "ref_id": ref_id,
        "truncated": truncated,
        "included_count": len(rows_out),
        "full_count": len(records),
        "token_estimate": max(1, (len(toon_text) + 3) // 4),
    }


def expand_toon_ref(ref_id: str, store: Optional[ToonBlockStore] = None) -> Optional[List[Dict[str, Any]]]:
    """Retrieve full records for a truncated TOON block by ref_id."""
    return (store or _DEFAULT_STORE).get(ref_id)
