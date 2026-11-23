# src/tms/validation/output_parser.py
"""
TMS Terminal Output Compressor
Extracts unique errors, stack frames, and pass/fail statistics from test
runners (pytest, jest) to compress lengthy terminal outputs for agents.
"""

import re
from typing import Any, Dict, List


class TerminalOutputCompressor:
    """Compresses verbose test and terminal outputs into compact structured reports."""

    def compress_test_output(
        self, raw_stdout: str, raw_stderr: str, exit_code: int
    ) -> Dict[str, Any]:
        combined = f"{raw_stdout}\n{raw_stderr}".strip()

        # Parse pytest statistics (e.g., '== 2 failed, 15 passed in 0.42s ==')
        summary_match = re.search(
            r"==+\s*(?:(\d+)\s+failed,?)?\s*(?:(\d+)\s+passed,?)?\s*(?:(\d+)\s+skipped,?)?",
            combined,
        )

        failed_count = int(summary_match.group(1)) if summary_match and summary_match.group(1) else (1 if exit_code != 0 else 0)
        passed_count = int(summary_match.group(2)) if summary_match and summary_match.group(2) else 0
        skipped_count = int(summary_match.group(3)) if summary_match and summary_match.group(3) else 0

        # Extract unique failure lines / AssertionError / Exception
        error_lines = []
        for line in combined.splitlines():
            line_str = line.strip()
            if re.search(r"^(?:FAILED|ERROR|AssertionError|Exception|SyntaxError|TypeError|ValueError):?", line_str):
                if line_str not in error_lines:
                    error_lines.append(line_str)

        # Extract relevant file and line references
        stack_frames = []
        frame_matches = re.findall(r'File "([^"]+)", line (\d+), in (\w+)', combined)
        for fpath, lnum, func in frame_matches:
            stack_frames.append(f"{fpath}:{lnum} in {func}()")

        return {
            "exit_code": exit_code,
            "status": "passed" if exit_code == 0 else "failed",
            "passed": passed_count,
            "failed": failed_count,
            "skipped": skipped_count,
            "unique_errors": error_lines[:5],
            "stack_frames": stack_frames[-5:],
            "raw_output_length": len(combined),
        }
