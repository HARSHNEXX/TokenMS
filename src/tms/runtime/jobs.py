# src/tms/runtime/jobs.py
"""
TMS Universal Async Background Job Manager
Decouples long-running test/analysis commands from the chat turn by spawning
subprocesses asynchronously, streaming logs to the workspace jobs directory, and
distilling results on demand via output_parser.py.
"""

import json
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Union
import uuid

from tms.config import TMSConfig
from tms.validation.output_parser import distill_log


class BackgroundJobManager:
    """Manages asynchronous subprocess jobs and distilled log summaries per workspace."""

    def __init__(self, config: TMSConfig):
        self.config = config
        self._lock = threading.RLock()
        self._procs: Dict[str, subprocess.Popen] = {}
        self._log_handles: Dict[str, Any] = {}

    def _meta_path(self, job_id: str) -> Path:
        return self.config.jobs_dir / f"{job_id}.meta.json"

    def _log_path(self, job_id: str) -> Path:
        return self.config.jobs_dir / f"{job_id}.log"

    def _resolve_command(self, cmd: Union[str, List[str]]) -> List[str]:
        if isinstance(cmd, list):
            tokens = [str(t) for t in cmd if str(t)]
        else:
            tokens = shlex.split(str(cmd or "").strip())
        if not tokens:
            raise ValueError("Command cannot be empty.")

        shell_ops = {"&&", ";", "|", "||", "&", ">", "<", ">>"}
        if any(t in shell_ops for t in tokens):
            raise ValueError("Disallowed shell chaining operator in command.")

        first = tokens[0].lower()
        if first in ("python", "python3", "py"):
            tokens[0] = sys.executable
        elif first == "pytest" and not shutil.which("pytest"):
            tokens = [sys.executable, "-m", "pytest"] + tokens[1:]
        return tokens

    def start_job(
        self,
        cmd: Union[str, List[str]],
        workspace_root: Optional[Path] = None,
    ) -> Dict[str, Any]:
        """Spawn a command asynchronously, streaming output to jobs/<job_id>.log."""
        self.config.ensure_directories()
        tokens = self._resolve_command(cmd)
        cwd = Path(workspace_root).resolve() if workspace_root else self.config.repo_root
        job_id = f"job-{uuid.uuid4().hex[:10]}"
        log_path = self._log_path(job_id)
        meta_path = self._meta_path(job_id)
        started_at = time.time()

        log_fh = log_path.open("w", encoding="utf-8", errors="replace")
        try:
            proc = subprocess.Popen(
                tokens,
                shell=False,
                cwd=str(cwd),
                stdout=log_fh,
                stderr=subprocess.STDOUT,
            )
        except Exception:
            log_fh.close()
            raise

        meta = {
            "job_id": job_id,
            "cmd": cmd if isinstance(cmd, str) else " ".join(tokens),
            "cwd": str(cwd),
            "pid": proc.pid,
            "started_at": started_at,
            "finished_at": None,
            "exit_code": None,
            "status": "running",
            "log_path": str(log_path),
        }
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

        with self._lock:
            self._procs[job_id] = proc
            self._log_handles[job_id] = log_fh

        return {
            "job_id": job_id,
            "status": "running",
            "log_path": str(log_path),
        }

    def get_job_summary(self, job_id: str, max_tokens: int = 400) -> Dict[str, Any]:
        """Inspect job status and return distilled error summary + inline source snippets."""
        meta_path = self._meta_path(job_id)
        log_path = self._log_path(job_id)

        meta: Dict[str, Any] = {}
        if meta_path.is_file():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
            except Exception:
                meta = {}

        with self._lock:
            proc = self._procs.get(job_id)
            log_fh = self._log_handles.get(job_id)
            if proc is not None:
                rc = proc.poll()
                if rc is not None:
                    if log_fh is not None:
                        try:
                            log_fh.flush()
                            log_fh.close()
                        except Exception:
                            pass
                        self._log_handles.pop(job_id, None)
                    self._procs.pop(job_id, None)
                    meta["exit_code"] = rc
                    meta["finished_at"] = time.time()
                    meta["status"] = "completed" if rc == 0 else "failed"
                    if meta_path.parent.exists():
                        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
            elif not meta:
                return {
                    "job_id": job_id,
                    "status": "not_found",
                    "exit_code": None,
                    "duration_s": 0.0,
                    "passed": 0,
                    "failed": 0,
                    "distilled_errors": [],
                }

        started = float(meta.get("started_at") or time.time())
        finished = meta.get("finished_at")
        duration_s = round(max(0.0, (float(finished) if finished else time.time()) - started), 3)
        raw_log = log_path.read_text(encoding="utf-8", errors="replace") if log_path.is_file() else ""
        exit_code = meta.get("exit_code")
        distilled = distill_log(
            raw_log,
            exit_code=exit_code,
            repo_root=Path(meta["cwd"]) if meta.get("cwd") else self.config.repo_root,
            max_tokens=max_tokens,
        )

        return {
            "job_id": job_id,
            "status": meta.get("status", "running"),
            "exit_code": exit_code,
            "duration_s": duration_s,
            "passed": distilled["passed"],
            "failed": distilled["failed"],
            "skipped": distilled["skipped"],
            "runner": distilled["runner"],
            "distilled_errors": distilled["distilled_errors"],
            "snippets": distilled["snippets"],
            "summary_text": distilled["summary_text"],
            "token_estimate": distilled["token_estimate"],
        }
