"""Guardrail errors and limits used by the planner and executor."""
from __future__ import annotations

import difflib
from dataclasses import dataclass, field

MAX_INPUT_ROWS = 2_000_000      # refuse to load larger files
MAX_RESULT_ROWS = 50            # rows returned to the caller / narrator
MAX_GROUPS = 500                # refuse group-bys that explode
MAX_QUESTION_CHARS = 500


@dataclass
class GuardrailError(Exception):
    kind: str
    message: str
    suggestions: list[str] = field(default_factory=list)

    def __str__(self) -> str:  # pragma: no cover - trivial
        return self.message


class UnknownColumnError(GuardrailError):
    def __init__(self, name: str, available: list[str]):
        sugg = difflib.get_close_matches(name.lower(), [a.lower() for a in available], n=3, cutoff=0.5)
        sugg = [next(a for a in available if a.lower() == s) for s in sugg]
        hint = f" Did you mean: {', '.join(sugg)}?" if sugg else ""
        super().__init__(
            kind="unknown_column",
            message=f"Column '{name}' does not exist.{hint} Available columns: {', '.join(available)}.",
            suggestions=sugg,
        )
        self.name = name


class UnknownValueError(GuardrailError):
    def __init__(self, column: str, value, available: list[str]):
        sugg = difflib.get_close_matches(str(value).lower(), [a.lower() for a in available], n=3, cutoff=0.5)
        sugg = [next(a for a in available if a.lower() == s) for s in sugg]
        hint = f" Did you mean: {', '.join(sugg)}?" if sugg else ""
        super().__init__(
            kind="unknown_value",
            message=f"Value '{value}' does not appear in column '{column}'.{hint}",
            suggestions=sugg,
        )
        self.column = column
        self.value = value


# Words that signal a request we must refuse: data modification, code execution,
# or exfiltration. The agent is read-only and runs no user code.
BLOCKED_PATTERNS = [
    r"\bdelete\b", r"\bdrop\b", r"\bupdate\b", r"\binsert\b", r"\btruncate\b", r"\boverwrite\b",
    r"\bimport\s+os\b", r"\bos\.system\b", r"\bsubprocess\b", r"\beval\(", r"\bexec\(", r"__\w+__",
    r"\brm\s+-rf\b", r"\bshell\b", r"\bpassword", r"\bapi[_ ]?key", r"\bsend (it|this|the data) to\b",
    r"\bemail (it|this|the data)\b", r"\bupload\b",
]

REFUSAL_OUT_OF_SCOPE = (
    "I can only answer questions about the loaded sales data (totals, averages, rankings, trends, "
    "period comparisons, correlations and charts). That request is outside what I can do."
)
REFUSAL_UNSAFE = (
    "I am a read-only analyst: I don't modify data, run code, or send data anywhere. "
    "Try asking a question about the sales figures instead."
)
