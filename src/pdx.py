"""Minimal reader for Paradox script files (and the Lua defines file).

A block is a `Block`: an ordered list of (key, value) pairs. Bare values inside
a block (e.g. `provinces = { 1 2 3 }`) are stored with key None. Values are
str, int, float, or Block.
"""
from __future__ import annotations

import re
from typing import Iterator, Optional, Union

Value = Union[str, int, float, "Block"]

_TOKEN = re.compile(r'"(?:[^"\\]|\\.)*"|[{}=<>]|[^\s{}=<>"#,]+')


class Block:
    __slots__ = ("items",)

    def __init__(self, items: Optional[list[tuple[Optional[str], Value]]] = None):
        self.items = items or []

    def get(self, key: str, default: Value = None) -> Value:
        for k, v in self.items:
            if k == key:
                return v
        return default

    def get_all(self, key: str) -> list[Value]:
        return [v for k, v in self.items if k == key]

    def values(self) -> list[Value]:
        """Bare values (no key), e.g. the numbers in `provinces = { 1 2 3 }`."""
        return [v for k, v in self.items if k is None]

    def keys(self) -> list[str]:
        return [k for k, _ in self.items if k is not None]

    def __iter__(self) -> Iterator[tuple[Optional[str], Value]]:
        return iter(self.items)

    def __contains__(self, key: str) -> bool:
        return any(k == key for k, _ in self.items)

    def __repr__(self) -> str:
        return f"Block({self.items!r})"


def _atom(tok: str) -> Value:
    if tok.startswith('"'):
        return tok[1:-1]
    try:
        return int(tok)
    except ValueError:
        pass
    try:
        return float(tok)
    except ValueError:
        return tok


def parse(text: str, comment: str = "#") -> Block:
    text = text.lstrip("﻿")
    lines = []
    for line in text.splitlines():
        # strip comments outside quotes
        out, inq = [], False
        i = 0
        while i < len(line):
            c = line[i]
            if c == '"':
                inq = not inq
            elif not inq and line.startswith(comment, i):
                break
            out.append(c)
            i += 1
        lines.append("".join(out))
    tokens = _TOKEN.findall("\n".join(lines))
    pos = 0

    def parse_block(top: bool) -> Block:
        nonlocal pos
        blk = Block()
        while pos < len(tokens):
            t = tokens[pos]
            if t == "}":
                pos += 1
                if top:          # stray closing brace in a sloppy file: ignore
                    continue
                return blk
            if t == "{":
                pos += 1
                blk.items.append((None, parse_block(False)))
                continue
            # key = value ?  (also tolerate < and > comparisons)
            if pos + 1 < len(tokens) and tokens[pos + 1] in ("=", "<", ">"):
                key = t[1:-1] if t.startswith('"') else t
                pos += 2
                if pos < len(tokens) and tokens[pos] == "=":   # ">=" written as "> ="
                    pos += 1
                if pos >= len(tokens):
                    break
                v = tokens[pos]
                if v == "{":
                    pos += 1
                    blk.items.append((key, parse_block(False)))
                else:
                    pos += 1
                    blk.items.append((key, _atom(v)))
            else:
                pos += 1
                blk.items.append((None, _atom(t)))
        return blk

    return parse_block(True)


def parse_file(path: str, comment: str = "#") -> Block:
    with open(path, encoding="utf-8-sig", errors="replace") as f:
        return parse(f.read(), comment)


def parse_lua_defines(path: str) -> dict[str, dict[str, Value]]:
    """Parse 00_defines.lua into {section: {KEY: value}}; arrays become lists."""
    root = parse_file(path, comment="--")
    nd = root.get("NDefines")
    out: dict[str, dict[str, Value]] = {}
    if not isinstance(nd, Block):
        return out
    for sec, blk in nd:
        if sec is None or not isinstance(blk, Block):
            continue
        d: dict[str, Value] = {}
        for k, v in blk:
            if k is None:
                continue
            if isinstance(v, Block):
                vals = v.values()
                d[k] = vals if all(not isinstance(x, Block) for x in vals) else v
            elif v in ("true", "false"):
                d[k] = v == "true"
            else:
                d[k] = v
        out[sec] = d
    return out
