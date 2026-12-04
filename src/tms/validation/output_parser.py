# src/tms/validation/output_parser.py
"""
TMS Terminal Output Compressor & Universal Log Distiller
Extracts unique errors, deduplicated stack frames, pass/fail statistics, and
surrounding source snippets across pytest, Flutter/Dart, Cargo/Rust, Node/Jest,
and generic terminal logs within a strict token ceiling.
"""

from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Tuple


_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_PROGRESS_RE = re.compile(r"(?:\r|^\s*\[[=>#\-\s]+\]\s*\d*%?|\bDownloading\b|\bCompiling\b\s+\S+\s+v[\d.]+)", re.IGNORECASE)
_PASSING_LINE_RE = re.compile(r"(?:^\s*(?:✓|PASS\b|test\s+\S+\s+\.\.\.\s+ok\b)|::\S+\s+PASSED\b)", re.IGNORECASE)


def _strip_ansi(text: str) -> str:
    return _ANSI_RE.sub("", text or "")


def _detect_runner(text: str) -> str:
    low = text.lower()
    if "pytest" in low or ("passed" in low and "==" in low) or "assertionerror" in low:
        return "pytest"
    if "flutter" in low or "package:" in low or ".dart:" in low or "all tests passed" in low:
        return "flutter"
    if "cargo" in low or "test result:" in low or "panicked at" in low or ".rs:" in low:
        return "cargo"
    if "jest" in low or "vitest" in low or "test suites:" in low or "fail " in low:
        return "jest"
    return "generic"


def _extract_location_hits(text: str) -> List[Tuple[str, int]]:
    """Extract (file_path, line_number) pairs from Python, Dart, Rust, and JS/TS error traces."""
    hits: List[Tuple[str, int]] = []
    seen = set()
    patterns = [
        re.compile(r'File "([^"]+)", line (\d+)'),
        re.compile(r"-->\s*([^\s:]+):(\d+):\d+"),
        re.compile(r"\(([^\s()]+\.[a-zA-Z0-9]+):(\d+):\d+\)"),
        re.compile(r"([A-Za-z0-9_./\\-]+\.(?:py|dart|rs|ts|tsx|js|jsx)):(\d+)(?::\d+)?"),
    ]
    for pat in patterns:
        for m in pat.finditer(text):
            raw_path = m.group(1).strip()
            try:
                line_no = int(m.group(2))
            except ValueError:
                continue
            key = (raw_path, line_no)
            if key not in seen and line_no > 0:
                seen.add(key)
                hits.append(key)
    return hits


def _load_surrounding_snippet(
    raw_path: str,
    line_no: int,
    repo_root: Optional[Path],
    context_radius: int = 7,
) -> Optional[Dict[str, Any]]:
    """Load up to 15 surrounding lines (7 before, target, 7 after) for a contained source file."""
    if repo_root is None:
        return None
    root_resolved = Path(repo_root).resolve()
    cand = Path(raw_path)
    if not cand.is_absolute():
        cand = root_resolved / raw_path
    try:
        resolved = cand.resolve()
        resolved.relative_to(root_resolved)
    except Exception:
        return None
    if not resolved.is_file():
        return None
    try:
        lines = resolved.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return None
    if not lines:
        return None

    start = max(1, line_no - context_radius)
    end = min(len(lines), line_no + context_radius)
    numbered = [
        f"{'>' if idx == line_no else ' '} {idx:4d}: {lines[idx - 1]}"
        for idx in range(start, end + 1)
    ]
    rel = resolved.relative_to(root_resolved).as_posix()
    return {
        "file_path": rel,
        "line": line_no,
        "start_line": start,
        "end_line": end,
        "snippet": "\n".join(numbered),
    }


def distill_log(
    raw_log: str,
    exit_code: Optional[int] = None,
    repo_root: Optional[Path] = None,
    max_tokens: int = 400,
) -> Dict[str, Any]:
    """
    Distill a verbose test/build log into a <= max_tokens structured summary with
    ANSI/progress/passing-line stripping, frame deduplication, and inline error snippets.
    """
    cleaned_raw = _strip_ansi(raw_log or "")
    runner = _detect_runner(cleaned_raw)

    # Parse pass/fail counts across runners
    passed_count = 0
    failed_count = 0
    skipped_count = 0

    pytest_summary_lines = re.findall(r"=+[^\n]*(?:failed|passed|skipped)[^\n]*=+", cleaned_raw, re.IGNORECASE)
    pytest_line = pytest_summary_lines[-1] if pytest_summary_lines else ""
    cargo_match = re.search(
        r"test result:\s*\w+\.\s*(\d+)\s+passed;\s*(\d+)\s+failed;\s*(\d+)\s+ignored",
        cleaned_raw,
    )
    jest_match = re.search(
        r"Tests:\s*(?:(\d+)\s+failed,?\s*)?(?:(\d+)\s+skipped,?\s*)?(?:(\d+)\s+passed)?",
        cleaned_raw,
    )
    flutter_match = re.search(r"\+(\d+)\s*(?:-(\d+))?\s*:", cleaned_raw)

    if pytest_line:
        m_fail = re.search(r"(\d+)\s+failed\b", pytest_line, re.IGNORECASE)
        m_pass = re.search(r"(\d+)\s+passed\b", pytest_line, re.IGNORECASE)
        m_skip = re.search(r"(\d+)\s+skipped\b", pytest_line, re.IGNORECASE)
        failed_count = int(m_fail.group(1)) if m_fail else 0
        passed_count = int(m_pass.group(1)) if m_pass else 0
        skipped_count = int(m_skip.group(1)) if m_skip else 0
    elif cargo_match:
        passed_count = int(cargo_match.group(1) or 0)
        failed_count = int(cargo_match.group(2) or 0)
        skipped_count = int(cargo_match.group(3) or 0)
    elif jest_match and (jest_match.group(1) or jest_match.group(3)):
        failed_count = int(jest_match.group(1) or 0)
        skipped_count = int(jest_match.group(2) or 0)
        passed_count = int(jest_match.group(3) or 0)
    elif flutter_match and runner == "flutter":
        passed_count = int(flutter_match.group(1) or 0)
        failed_count = int(flutter_match.group(2) or 0)
    elif exit_code is not None and exit_code != 0:
        failed_count = 1

    # Filter progress/passing lines and deduplicate repeated stack frames
    filtered_lines: List[str] = []
    frame_counts: Dict[str, int] = {}
    for raw_line in cleaned_raw.splitlines():
        line_str = raw_line.strip()
        if not line_str:
            continue
        if _PROGRESS_RE.search(raw_line) or _PASSING_LINE_RE.search(line_str):
            continue
        if re.search(r'(?:File "|^\s*at\s+|-->\s*)', line_str):
            frame_counts[line_str] = frame_counts.get(line_str, 0) + 1
            if frame_counts[line_str] == 1:
                filtered_lines.append(line_str)
            continue
        filtered_lines.append(line_str)

    # Annotate repeated frames
    dedup_lines: List[str] = []
    for ln in filtered_lines:
        cnt = frame_counts.get(ln, 1)
        if cnt > 1:
            dedup_lines.append(f"{ln} ... [repeated {cnt}x]")
        else:
            dedup_lines.append(ln)

    error_lines: List[str] = []
    for ln in dedup_lines:
        if re.search(
            r"(?:FAILED|ERROR|AssertionError|Exception|SyntaxError|TypeError|ValueError|panicked at|error\[E\d+\]|Expected:|Actual:|FAIL\b|^\s*E\s+)",
            ln,
        ):
            if ln not in error_lines:
                error_lines.append(ln)
    if not error_lines and dedup_lines:
        error_lines = dedup_lines[-6:]

    # Auto-attach 15-line source snippets around top failure locations
    snippets: List[Dict[str, Any]] = []
    for fpath, lno in _extract_location_hits(cleaned_raw)[:3]:
        snip = _load_surrounding_snippet(fpath, lno, repo_root=repo_root, context_radius=7)
        if snip is not None:
            snippets.append(snip)

    # Assemble summary strictly within max_tokens (~4 chars/token)
    max_chars = max(120, int(max_tokens) * 4)
    header = f"[{runner}] exit={exit_code if exit_code is not None else '?'} passed={passed_count} failed={failed_count} skipped={skipped_count}"
    parts: List[str] = [header]
    for err in error_lines[:6]:
        parts.append(err)
    for snip in snippets:
        parts.append(f"--- {snip['file_path']}:{snip['line']} ---\n{snip['snippet']}")

    summary_text = "\n".join(parts)
    if len(summary_text) > max_chars:
        # Trim snippets first, then error lines to guarantee <= max_tokens
        trimmed_parts = [header] + error_lines[:4]
        for snip in snippets[:1]:
            candidate = "\n".join(trimmed_parts + [f"--- {snip['file_path']}:{snip['line']} ---\n{snip['snippet']}"])
            if len(candidate) <= max_chars:
                trimmed_parts.append(f"--- {snip['file_path']}:{snip['line']} ---\n{snip['snippet']}")
        summary_text = "\n".join(trimmed_parts)
        if len(summary_text) > max_chars:
            summary_text = summary_text[: max_chars - 3] + "..."

    token_est = max(1, (len(summary_text) + 3) // 4)
    inferred_status = "passed" if (exit_code == 0 or (exit_code is None and failed_count == 0)) else "failed"

    return {
        "runner": runner,
        "exit_code": exit_code,
        "status": inferred_status,
        "passed": passed_count,
        "failed": failed_count,
        "skipped": skipped_count,
        "distilled_errors": error_lines[:6],
        "snippets": snippets,
        "summary_text": summary_text,
        "token_estimate": token_est,
    }


class TerminalOutputCompressor:
    """Compresses verbose test and terminal outputs into compact structured reports."""

    def compress_test_output(
        self,
        raw_stdout: str,
        raw_stderr: str,
        exit_code: int,
        repo_root: Optional[Path] = None,
        max_tokens: int = 400,
    ) -> Dict[str, Any]:
        combined = f"{raw_stdout}\n{raw_stderr}".strip()
        distilled = distill_log(combined, exit_code=exit_code, repo_root=repo_root, max_tokens=max_tokens)

        stack_frames = [
            f"{fpath}:{lnum} in {func}()"
            for fpath, lnum, func in re.findall(r'File "([^"]+)", line (\d+), in (\w+)', combined)
        ]

        return {
            "exit_code": exit_code,
            "status": "passed" if exit_code == 0 else "failed",
            "passed": distilled["passed"],
            "failed": distilled["failed"],
            "skipped": distilled["skipped"],
            "runner": distilled["runner"],
            "unique_errors": distilled["distilled_errors"][:5],
            "stack_frames": stack_frames[-5:],
            "snippets": distilled["snippets"],
            "summary_text": distilled["summary_text"],
            "token_estimate": distilled["token_estimate"],
            "raw_output_length": len(combined),
        }
