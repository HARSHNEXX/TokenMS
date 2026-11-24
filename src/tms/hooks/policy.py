# src/tms/hooks/policy.py
"""
TMS Host Hook Read Policy
Defines configurable role rules, size/line thresholds, bounded explicit-range
allowances, and advisory vs. enforce modes for read interception.
"""

from typing import List, Literal, Optional
from pydantic import BaseModel, Field

from tms.analyzer.outline import FileOutline
from tms.config import DEFAULT_HOOK_POLICY, TMSConfig


class HookPolicyConfig(BaseModel):
    """Policy governing when broad file reads are redirected to bounded outlines."""

    enabled: bool = True
    mode: Literal["advisory", "enforce"] = "advisory"
    size_threshold_bytes: int = 12288
    line_threshold: int = 250
    max_explicit_range_lines: int = 200
    allowed_roles: List[str] = Field(default_factory=lambda: list(DEFAULT_HOOK_POLICY["allowed_roles"]))
    restricted_roles: List[str] = Field(default_factory=lambda: list(DEFAULT_HOOK_POLICY["restricted_roles"]))
    max_consecutive_redirects: int = 1

    @classmethod
    def from_tms_config(cls, config: TMSConfig) -> "HookPolicyConfig":
        raw = getattr(config, "hook_policy", None) or {}
        merged = dict(DEFAULT_HOOK_POLICY)
        if isinstance(raw, dict):
            merged.update(raw)
        mode_val = str(merged.get("mode", "advisory")).strip().lower()
        if mode_val not in ("advisory", "enforce"):
            mode_val = "advisory"
        return cls(
            enabled=bool(merged.get("enabled", True)),
            mode=mode_val,  # type: ignore[arg-type]
            size_threshold_bytes=int(merged.get("size_threshold_bytes", 12288)),
            line_threshold=int(merged.get("line_threshold", 250)),
            max_explicit_range_lines=int(merged.get("max_explicit_range_lines", 200)),
            allowed_roles=[str(r) for r in merged.get("allowed_roles", DEFAULT_HOOK_POLICY["allowed_roles"])],
            restricted_roles=[str(r) for r in merged.get("restricted_roles", DEFAULT_HOOK_POLICY["restricted_roles"])],
            max_consecutive_redirects=max(0, int(merged.get("max_consecutive_redirects", 1))),
        )


class HookReadDecision(BaseModel):
    """Structured outcome of evaluating a file read request against HookPolicyConfig."""

    action: Literal["allow", "redirect", "advise"]
    allowed: bool
    reason: str
    mode: Literal["advisory", "enforce"]
    file_path: Optional[str] = None
    role: Optional[str] = None
    redirect_count: int = 0
    loop_prevented: bool = False
    outline: Optional[FileOutline] = None
    followup_hints: List[str] = Field(default_factory=list)


def evaluate_read_policy(
    policy: HookPolicyConfig,
    file_path: str,
    size_bytes: int,
    line_count: int,
    requested_lines: Optional[int] = None,
    has_explicit_range: bool = False,
    role: Optional[str] = None,
    intent: Optional[str] = None,
    prior_redirects: int = 0,
) -> HookReadDecision:
    """Evaluate whether a read request should be allowed, advised, or redirected."""
    norm_role = (role or "").strip().lower() or None
    norm_intent = (intent or "").strip().lower()

    if not policy.enabled:
        return HookReadDecision(
            action="allow",
            allowed=True,
            reason="hook_disabled",
            mode=policy.mode,
            file_path=file_path,
            role=norm_role,
            redirect_count=prior_redirects,
        )

    allowed_set = {r.strip().lower() for r in policy.allowed_roles}
    if norm_role and norm_role in allowed_set:
        return HookReadDecision(
            action="allow",
            allowed=True,
            reason=f"allowed_role:{norm_role}",
            mode=policy.mode,
            file_path=file_path,
            role=norm_role,
            redirect_count=prior_redirects,
        )

    if norm_intent in ("edit", "verify", "verification", "debug", "test"):
        return HookReadDecision(
            action="allow",
            allowed=True,
            reason=f"targeted_intent:{norm_intent}",
            mode=policy.mode,
            file_path=file_path,
            role=norm_role,
            redirect_count=prior_redirects,
        )

    if has_explicit_range and requested_lines is not None and 0 < requested_lines <= policy.max_explicit_range_lines:
        return HookReadDecision(
            action="allow",
            allowed=True,
            reason="bounded_explicit_range",
            mode=policy.mode,
            file_path=file_path,
            role=norm_role,
            redirect_count=prior_redirects,
        )

    if size_bytes <= policy.size_threshold_bytes and line_count <= policy.line_threshold:
        return HookReadDecision(
            action="allow",
            allowed=True,
            reason="below_size_and_line_threshold",
            mode=policy.mode,
            file_path=file_path,
            role=norm_role,
            redirect_count=prior_redirects,
        )

    if prior_redirects >= policy.max_consecutive_redirects:
        return HookReadDecision(
            action="allow",
            allowed=True,
            reason="max_consecutive_redirects_reached",
            mode=policy.mode,
            file_path=file_path,
            role=norm_role,
            redirect_count=prior_redirects,
            loop_prevented=True,
        )

    if policy.mode == "enforce":
        return HookReadDecision(
            action="redirect",
            allowed=False,
            reason="broad_large_file_read_redirected_to_outline",
            mode=policy.mode,
            file_path=file_path,
            role=norm_role,
            redirect_count=prior_redirects + 1,
        )

    return HookReadDecision(
        action="advise",
        allowed=True,
        reason="broad_large_file_read_advisory_outline",
        mode=policy.mode,
        file_path=file_path,
        role=norm_role,
        redirect_count=prior_redirects + 1,
    )
