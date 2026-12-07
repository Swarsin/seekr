"""Derive course module, week, and material labels from file paths."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

DEFAULT_WEEK_PATTERN: str = r"^(?:week|wk|w)[\s_-]*0*(\d{1,2})\b"

MATERIAL_TYPES: tuple[str, ...] = ("lecture", "notes", "past_paper", "coursework", "lab")


@dataclass(frozen=True)
class CourseLabel:
    """Module and week labels derived from a document path."""

    module: str | None = None
    week: int | None = None


def compile_week_pattern(pattern: str) -> re.Pattern[str]:
    """Compile a case-insensitive week regex containing exactly one capture group."""
    if not isinstance(pattern, str):
        raise TypeError("week_pattern must be a string")
    try:
        compiled = re.compile(pattern, re.IGNORECASE)
    except re.error as exc:
        raise ValueError(f"invalid week_pattern {pattern!r}: {exc}") from exc
    if compiled.groups != 1:
        raise ValueError(
            f"week_pattern must contain exactly one capture group, got {compiled.groups}"
        )
    return compiled


def _extract_week(folder: str, week_re: re.Pattern[str]) -> int | None:
    match = week_re.search(folder)
    if match is None:
        return None
    raw = match.group(1)
    if raw is None:
        return None
    try:
        return int(raw)
    except ValueError:
        return None


def label_for(path: Path, roots: Sequence[Path], week_re: re.Pattern[str]) -> CourseLabel:
    """Infer module and week labels for ``path`` relative to the longest matching root."""
    matching_roots = [root for root in roots if path.is_relative_to(root)]
    if not matching_roots:
        return CourseLabel()

    root = max(matching_roots, key=lambda item: len(item.parts))
    rel = path.relative_to(root).parts
    if not rel:
        return CourseLabel()

    week: int | None = None
    for folder in reversed(rel[:-1]):
        parsed = _extract_week(folder, week_re)
        if parsed is not None:
            week = parsed
            break

    if len(rel) >= 2:
        if _extract_week(rel[0], week_re) is not None:
            module: str | None = root.name or None
        else:
            module = rel[0]
    else:
        module = None

    return CourseLabel(module=module, week=week)


_TOKEN_SPLIT_RE = re.compile(r"[\W_]+")


def _tokens(text: str) -> list[str]:
    return [token for token in _TOKEN_SPLIT_RE.split(text.casefold()) if token]


# Keyword phrases per material type in deterministic precedence order; hyphens,
# underscores and spaces are interchangeable, so each phrase appears once.
_MATERIAL_KEYWORDS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("past_paper", ("past paper", "exam", "midterm", "final", "mock")),
    (
        "coursework",
        ("coursework", "cw", "assignment", "homework", "hw", "problem set", "pset", "sheet"),
    ),
    ("lab", ("lab", "tutorial", "tut", "practical", "workshop", "seminar", "exercise")),
    ("lecture", ("lecture", "lec", "slides", "recording", "transcript", "handout")),
    ("notes", ("notes", "note", "summary", "revision", "cheatsheet", "cheat sheet", "study")),
)

_MATERIAL_PHRASES: tuple[tuple[str, tuple[tuple[str, ...], ...]], ...] = tuple(
    (material, tuple(tuple(_tokens(phrase)) for phrase in phrases))
    for material, phrases in _MATERIAL_KEYWORDS
)


def _token_matches(token: str, keyword: str) -> bool:
    if token == keyword:
        return True
    if not token.startswith(keyword):
        return False
    suffix = token[len(keyword):]
    return suffix == "s" or suffix.isdigit()


def _contains_phrase(tokens: Sequence[str], phrase: tuple[str, ...]) -> bool:
    span = len(phrase)
    if not span or len(tokens) < span:
        return False
    return any(
        all(_token_matches(tokens[start + i], phrase[i]) for i in range(span))
        for start in range(len(tokens) - span + 1)
    )


def infer_material_type(path: Path, root: Path | None = None) -> str | None:
    """Infer a material type label for ``path`` from folder and file name tokens.

    Tokens come from the path relative to ``root``, or from the file name alone
    when ``root`` is None or the path is outside ``root``.  A keyword matches a
    whole token, optionally followed by a plural ``s`` or digits (``labs``,
    ``lecture4``), never a substring inside a longer word.  When several types
    match, the fixed precedence ``past_paper > coursework > lab > lecture >
    notes`` decides.
    """
    if root is not None and path.is_relative_to(root):
        parts = path.relative_to(root).parts
    else:
        parts = (path.name,)
    tokens = _tokens(" ".join(parts))
    for material, phrases in _MATERIAL_PHRASES:
        if any(_contains_phrase(tokens, phrase) for phrase in phrases):
            return material
    return None


def display_module(name: str) -> str:
    """Format a raw folder module name for display without altering letter case."""
    return re.sub(r"[-_\s]+", " ", name).strip()


def labels_signature(roots: Sequence[Path], week_pattern: str, enabled: bool) -> str:
    """Return a SHA-256 hex digest representing label-affecting configuration."""
    payload = json.dumps(
        [sorted(str(root) for root in roots), week_pattern, bool(enabled)],
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()
