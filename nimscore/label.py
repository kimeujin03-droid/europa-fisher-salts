"""Minimal PDS3 / ISIS-2 attached-label parser for Galileo NIMS QUB files.

The label is plain ODL text: ``KEY = VALUE`` statements, values that may be
quoted strings spanning several lines or parenthesised lists spanning several
lines, ``/* ... */`` comments, and nested ``OBJECT`` / ``GROUP`` blocks.

Statements are stored in a flat dict keyed by their block path, for example
``QUBE.CORE_ITEMS`` or ``QUBE.BAND_BIN.BAND_BIN_CENTER``.  ``Label.get`` looks a
key up by its last component and refuses to guess when it is ambiguous.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

_NUMBER = re.compile(r"^[+-]?(\d+\.?\d*([eE][+-]?\d+)?|\.\d+([eE][+-]?\d+)?)$")


class LabelError(ValueError):
    """Raised when the label is missing something the reader needs."""


def split_statements(text: str) -> list[str]:
    """Split ODL text into statements.

    A statement ends at a newline that is outside quotes and outside
    parentheses.  Comments outside quotes are dropped.  A quote character
    that appears before the ``=`` of a statement is ignored.
    """
    out: list[str] = []
    buf: list[str] = []
    depth = 0
    quote: str | None = None
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if quote:
            buf.append(ch)
            if ch == quote:
                quote = None
            i += 1
            continue
        if ch == "/" and text[i : i + 2] == "/*":
            end = text.find("*/", i + 2)
            i = n if end < 0 else end + 2
            continue
        if ch in "\"'":
            # A quote can only open a string in the value part of a statement.
            # NIMS labels carry a stray '"' right after a comment block (end of
            # the suffix description); taking it as an opening quote would
            # swallow the rest of the label.
            if "=" in buf:
                quote = ch
                buf.append(ch)
        elif ch == "(":
            depth += 1
            buf.append(ch)
        elif ch == ")":
            depth = max(0, depth - 1)
            buf.append(ch)
        elif ch in "\r\n" and depth == 0:
            stmt = "".join(buf).strip()
            if stmt:
                out.append(stmt)
            buf = []
        else:
            buf.append(" " if ch in "\r\n" else ch)
        i += 1
    stmt = "".join(buf).strip()
    if stmt:
        out.append(stmt)
    return out


def _scalar(tok: str) -> Any:
    tok = tok.strip()
    if len(tok) >= 2 and tok[0] == tok[-1] and tok[0] in "\"'":
        return re.sub(r"\s+", " ", tok[1:-1]).strip()
    if _NUMBER.match(tok):
        return int(tok) if re.match(r"^[+-]?\d+$", tok) else float(tok)
    return tok


def _split_list(body: str) -> list[str]:
    items: list[str] = []
    buf: list[str] = []
    quote: str | None = None
    for ch in body:
        if quote:
            buf.append(ch)
            if ch == quote:
                quote = None
        elif ch in "\"'":
            quote = ch
            buf.append(ch)
        elif ch == ",":
            items.append("".join(buf))
            buf = []
        else:
            buf.append(ch)
    items.append("".join(buf))
    return [x for x in (i.strip() for i in items) if x]


def parse_value(raw: str) -> Any:
    raw = raw.strip()
    if raw.startswith("(") and raw.endswith(")"):
        return [_scalar(x) for x in _split_list(raw[1:-1])]
    return _scalar(raw)


@dataclass
class Label:
    """Parsed label.  ``items`` maps ``BLOCK.PATH.KEY`` to a parsed value."""

    items: dict[str, Any] = field(default_factory=dict)
    text: str = ""

    def get(self, key: str, default: Any = None) -> Any:
        """Look up ``key`` by full path, or by last component if unambiguous."""
        if key in self.items:
            return self.items[key]
        hits = [k for k in self.items if k.rsplit(".", 1)[-1] == key]
        if not hits:
            return default
        if len(hits) > 1:
            # Prefer the shallowest QUBE-level definition; otherwise refuse.
            qube = [k for k in hits if k.startswith("QUBE.")]
            if len(qube) == 1:
                return self.items[qube[0]]
            raise LabelError(f"label key {key!r} is ambiguous: {sorted(hits)}")
        return self.items[hits[0]]

    def require(self, key: str) -> Any:
        val = self.get(key)
        if val is None:
            raise LabelError(f"label key {key!r} not found")
        return val


def parse_label(text: str) -> Label:
    """Parse ODL label text into a :class:`Label`."""
    items: dict[str, Any] = {}
    stack: list[str] = []
    for stmt in split_statements(text):
        if stmt == "END":
            break
        if "=" not in stmt:
            continue
        key, raw = stmt.split("=", 1)
        key = key.strip()
        raw = raw.strip()
        if key in ("OBJECT", "GROUP"):
            stack.append(raw)
            continue
        if key in ("END_OBJECT", "END_GROUP"):
            if stack:
                stack.pop()
            continue
        path = ".".join(stack + [key])
        # First definition wins: repeated keys (e.g. NOTE) are not overwritten.
        items.setdefault(path, parse_value(raw))
    return Label(items=items, text=text)
