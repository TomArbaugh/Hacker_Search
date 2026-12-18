"""Reject search queries that look like code-injection attempts.

The real protection is elsewhere: Jinja escapes everything it renders, the app
has no SQL database or shell, and the query is only ever embedded and matched
as text. This is an extra layer that turns obvious attack payloads away with a
friendly "no code please" before any work is done.

The patterns are deliberately narrow so ordinary Hacker News searches pass:
"C++ templates", "node.js vs deno", "SELECT performance in Postgres", "drop
shipping", "rust && go" and `rustc` in backticks are all fine. Each pattern
needs something that only makes sense as code: a tag, a template delimiter,
a quote followed by SQL, a shell command after a separator, and so on.
"""
from __future__ import annotations

import re

_PATTERNS = [
    # HTML / XSS: tags, javascript: URLs, inline event handlers.
    r"<\s*/?\s*[a-z!?][^>]*>",
    r"<\s*/?\s*(script|iframe|img|svg|object|embed|style|link|meta|body|form|input|base)\b",
    r"\b(java|vb)script\s*:",
    r"\bdata\s*:\s*text/html",
    r"\bon(load|error|click|mouse\w*|focus|blur|key\w*|submit|change|input|toggle|animation\w*)\s*=",
    # Server-side template injection: Jinja {{ }} / {% %}, ${...}, <% %>.
    r"\{\{.*?\}\}",
    r"\{%.*?%\}",
    r"\$\{[^}]*\}",
    r"<%.*?%>",
    # SQL injection: a quote breaking out into SQL.
    r"['\"]\s*(or|and)\s+['\"\w]+\s*=\s*['\"\w]+",
    r"['\"]\s*;\s*\w",
    r"['\"]\s*(--|#|/\*)",
    r"\bunion\s+(all\s+)?select\b",
    r";\s*(drop|delete|insert|update|alter|truncate|create|exec|shutdown)\b",
    r"\b(drop|truncate)\s+(table|database)\b",
    r"\b(xp_cmdshell|information_schema|pg_sleep|waitfor\s+delay)\b",
    r"\bsleep\s*\(\s*\d+\s*\)",
    # Shell injection: command substitution, or a command after ; | && ||.
    r"\$\([^)]*\)",
    r"`[^`]*[;|&$<>][^`]*`",
    r"`\s*(rm|curl|wget|cat|bash|sh|nc|ncat|id|whoami|ls|chmod|python\d*|perl)\b[^`]*`",
    r"(;|\|\||&&|\|)\s*(rm|curl|wget|cat|bash|sh|zsh|nc|ncat|whoami|chmod|chown|python\d*|perl|powershell)\b",
    r"/etc/(passwd|shadow|hosts)\b",
    r"\.\./",
    # Script code: eval-style calls and dunder access.
    # (Words like "prompt (" or "fetch (" are left out: too common in real searches.)
    r"\b(eval|exec|__import__|os\.system|os\.popen|subprocess\.\w+|document\.cookie|document\.write|alert)\s*\(",
    r"\b__(import|class|globals|builtins|subclasses|mro|base)__\b",
    r"\b(document\.(cookie|domain|location)|window\.location|localstorage\.getitem)\b",
    # Control characters (null bytes etc.) never appear in a real search.
    r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]",
]

_CODE_RE = re.compile("|".join(f"(?:{p})" for p in _PATTERNS), re.IGNORECASE | re.DOTALL)

# What the page says when a query is rejected.
REJECT_MESSAGE = "no code please"


def looks_like_code(text: str) -> bool:
    """True if `text` matches any injection pattern."""
    return bool(text) and _CODE_RE.search(text) is not None
