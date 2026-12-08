"""Find local paths and home-directory usernames in trainer metadata.

Training metadata often stores dataset directories as absolute paths. Those
paths include a home directory and therefore a username. This module flags
them and can replace the path text. It does not try to guess a username that
was typed on its own, outside a path.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

REDACTED_PATH = "[redacted-path]"

# Absolute paths. The character class stops at quotes so a path embedded in
# a JSON string does not swallow the rest of the value.
_PATTERNS: tuple[re.Pattern[str], ...] = (
    # UNC: \\server\share\...
    re.compile(r"\\\\[^\s\"'\\]+\\[^\s\"'\\]+(?:\\[^\s\"'\\]+)*"),
    # C:\... or C:/... with at least two components.
    # The lookbehind keeps "https://" from matching as a drive letter.
    re.compile(
        r"(?<![A-Za-z0-9_])[A-Za-z]:[\\/](?:[^\s\"'<>|]+[\\/])+[^\s\"'<>|]*"
    ),
    # ~/dataset
    re.compile(r"(?<![A-Za-z0-9_])~/[^\s\"']+"),
    # /home/..., /Users/..., and a few other absolute roots.
    re.compile(
        r"(?<![A-Za-z0-9_])/(?:home|Users|opt|mnt|media|var|tmp|private|root|data|datasets|workspace|srv)/[^\s\"']+"
    ),
)

_USERNAME_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?<![A-Za-z0-9_])/home/([A-Za-z0-9._-]{1,64})(?=/|[\s\"']|$)"),
    re.compile(r"(?<![A-Za-z0-9_])/Users/([A-Za-z0-9._-]{1,64})(?=/|[\s\"']|$)"),
    re.compile(
        r"(?i)[A-Za-z]:[\\/]Users[\\/]([A-Za-z0-9._-]{1,64})(?=[\\/]|[\s\"']|$)"
    ),
    re.compile(
        r"(?i)(?<![A-Za-z0-9_])[\\/]Users[\\/]([A-Za-z0-9._-]{1,64})(?=[\\/]|[\s\"']|$)"
    ),
)

_USERNAME_SKIP = {".", "..", "users", "home"}


@dataclass(frozen=True)
class PrivacyFinding:
    key: str
    kind: str
    count: int


@dataclass
class PrivacyScan:
    metadata: dict[str, str]
    findings: list[PrivacyFinding] = field(default_factory=list)
    changed_keys: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def scan_metadata(metadata: dict[str, str]) -> PrivacyScan:
    """Return a cleaned metadata copy and findings from the original text.

    ``metadata`` is not modified. Findings describe the original values.
    The returned metadata has path text replaced. A username is recorded
    only when it is the home-directory segment of a path.
    """

    cleaned: dict[str, str] = {}
    findings: list[PrivacyFinding] = []
    changed: list[str] = []
    warnings: list[str] = []
    for key, value in metadata.items():
        new_key, key_paths = redact_paths(key)
        new_value, value_paths = redact_paths(value)
        path_count = key_paths + value_paths
        user_count = _username_count(key) + _username_count(value)
        if path_count:
            findings.append(PrivacyFinding(key=key, kind="local_path", count=path_count))
        if user_count:
            findings.append(PrivacyFinding(key=key, kind="username", count=user_count))
        if new_key != key or new_value != value:
            changed.append(key)
        if new_key in cleaned and cleaned[new_key] != new_value:
            warnings.append(
                "Redaction made two metadata keys identical; one value was kept and one was dropped."
            )
            continue
        cleaned[new_key] = new_value
    return PrivacyScan(
        metadata=cleaned,
        findings=findings,
        changed_keys=changed,
        warnings=warnings,
    )


def redact_paths(text: str) -> tuple[str, int]:
    """Replace absolute local paths in ``text``. Returns the new text and count."""

    spans: list[tuple[int, int]] = []
    for pattern in _PATTERNS:
        for match in pattern.finditer(text):
            if match.end() > match.start():
                spans.append((match.start(), match.end()))
    if not spans:
        return text, 0
    spans.sort()
    chosen: list[tuple[int, int]] = []
    last = -1
    for start, end in spans:
        if start < last:
            continue
        chosen.append((start, end))
        last = end
    parts: list[str] = []
    cursor = 0
    for start, end in chosen:
        parts.append(text[cursor:start])
        parts.append(REDACTED_PATH)
        cursor = end
    parts.append(text[cursor:])
    return "".join(parts), len(chosen)


def _username_count(text: str) -> int:
    # Dedupe by where the username starts, not where the match starts.
    # A Windows path can match more than one pattern at different offsets
    # while naming the same directory segment.
    spans: set[int] = set()
    for pattern in _USERNAME_PATTERNS:
        for match in pattern.finditer(text):
            name = next((group for group in match.groups() if group), "")
            if name.lower() in _USERNAME_SKIP:
                continue
            spans.add(match.start(1))
    return len(spans)
