# src/tms/hooks/__init__.py
"""
TMS Host Hook Integration
Provides configurable PreToolUse read interception policies and host adapters
to encourage outline-first reads without redirect loops.
"""

from tms.hooks.adapter import ClaudeCodePreToolUseAdapter, HookReadStateStore
from tms.hooks.policy import HookPolicyConfig, HookReadDecision, evaluate_read_policy

__all__ = [
    "ClaudeCodePreToolUseAdapter",
    "HookPolicyConfig",
    "HookReadDecision",
    "HookReadStateStore",
    "evaluate_read_policy",
]
