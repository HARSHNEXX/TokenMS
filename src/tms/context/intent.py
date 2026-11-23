# src/tms/context/intent.py
"""
TMS Task Intent Classifier
Classifies incoming developer queries deterministically using lexical signals
to guide retrieval emphasis and context prioritization.
"""

import re
from tms.models import TaskIntent


class TaskIntentClassifier:
    """Determines the primary category of task intent from natural language instructions."""

    def classify_intent(self, task_query: str) -> TaskIntent:
        q = task_query.lower()

        if re.search(r"\b(fix|bug|broken|error|exception|fail|crash|traceback|issue)\b", q):
            if re.search(r"\b(test|pytest|assert|jest)\b", q):
                return TaskIntent.TEST_FAILURE
            return TaskIntent.BUG_FIX

        if re.search(r"\b(add|create|implement|new|support|build)\b", q):
            return TaskIntent.NEW_FEATURE

        if re.search(r"\b(refactor|rename|clean|move|split|simplify|extract)\b", q):
            return TaskIntent.REFACTORING

        if re.search(r"\b(ui|button|modal|page|view|component|css|style|layout|render)\b", q):
            return TaskIntent.UI_CHANGE

        if re.search(r"\b(api|endpoint|route|router|controller|rpc|graphql|rest|http)\b", q):
            return TaskIntent.API_CHANGE

        if re.search(r"\b(db|database|table|column|migration|sql|orm|schema|postgres|postgresql)\b", q):
            return TaskIntent.DATABASE_CHANGE

        if re.search(r"\b(fast|speed|slow|memory|leak|optimize|performance|cache)\b", q):
            return TaskIntent.PERFORMANCE

        if re.search(r"\b(security|auth|authentication|token|jwt|permission|policy|rls|cors)\b", q):
            return TaskIntent.SECURITY

        if re.search(r"\b(explain|why|how|where|understand|what does)\b", q):
            return TaskIntent.EXPLANATION

        return TaskIntent.UNKNOWN
