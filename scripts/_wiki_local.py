"""The local wiki folder, read for publishing: exact bytes, plus every reason not to publish it.

Only regular `.md` files with kebab-case paths become pages. Symlinks are refused rather than
skipped, so nothing outside the folder can be published. A page also has to decode as UTF-8,
carry no hidden characters (they could hide text from a review while the assistant still reads
it), have a title, fit in one read, and link only to pages that exist. Other files (.DS_Store,
editor backups) are ignored. Problems come back as text that is safe to print.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

from _common import visible
from harness.adapters.wiki.pages import parse_page
from harness.core.wiki import INDEX_PAGE, MAX_READ_CHARS, normalize_page_name

PAGE_PATH = re.compile(r"^[a-z0-9]+(-[a-z0-9]+)*(/[a-z0-9]+(-[a-z0-9]+)*)*\.md$")

_LINK = re.compile(r"\[\[[^\]\n]+\]\]")
_HIDDEN_CATEGORIES = frozenset({"Cc", "Cf", "Co", "Cn", "Zl", "Zp"})
_ALLOWED_CONTROLS = frozenset("\t\n\r")  # a "\r" is allowed only as part of "\r\n"
# Unicode's Default_Ignorable_Code_Point ranges: rendered as nothing, some outside Cf
# (Hangul fillers, Mongolian variation selectors, the combining grapheme joiner).
_DEFAULT_IGNORABLE = (
    (0x00AD, 0x00AD), (0x034F, 0x034F), (0x061C, 0x061C), (0x115F, 0x1160),
    (0x17B4, 0x17B5), (0x180B, 0x180F), (0x200B, 0x200F), (0x202A, 0x202E),
    (0x2060, 0x206F), (0x3164, 0x3164), (0xFE00, 0xFE0F), (0xFEFF, 0xFEFF),
    (0xFFA0, 0xFFA0), (0xFFF0, 0xFFF8), (0x1BCA0, 0x1BCA3), (0x1D173, 0x1D17A),
    (0xE0000, 0xE0FFF),
)
_BOM = "\ufeff"


@dataclass(frozen=True)
class LocalWiki:
    pages: dict[str, bytes]  # "projects/conductor.md" -> the file's exact bytes
    problems: list[str]  # safe to print


def page_name(path: str) -> str:
    """The wiki's name for a page path: "projects/conductor.md" -> "projects/conductor"."""
    return path.removesuffix(".md")


def _is_hidden(char: str) -> bool:
    code = ord(char)
    if any(low <= code <= high for low, high in _DEFAULT_IGNORABLE):
        return True
    return unicodedata.category(char) in _HIDDEN_CATEGORIES and char not in _ALLOWED_CONTROLS


def reveal(text: str) -> str:
    """`text` with hidden characters and terminal controls shown as escapes, for reviewing."""
    shown = "".join(f"\\u{ord(char):04x}" if _is_hidden(char) and char != "\x1b" else char for char in text)
    return visible(shown)


def one_line(text: str) -> str:
    """`reveal(text)` that can't start a new line: newlines and tabs become escapes too."""
    return reveal(text).replace("\n", "\\n").replace("\t", "\\t")


def _hidden_characters(path: str, text: str) -> str | None:
    """One problem naming the first line with hidden characters, or None."""
    for number, line in enumerate(text.split("\n"), start=1):
        if number == 1:
            line = line.removeprefix(_BOM)  # reported on its own
        line = line.removesuffix("\r")  # the "\r" of a "\r\n" line ending
        codes = sorted({ord(char) for char in line if _is_hidden(char) or char == "\r"})
        if codes:
            shown = ", ".join(f"U+{code:04X}" for code in codes)
            return f"{path}: line {number}: hidden character(s) {shown}"
    return None


def _candidates(root: Path, problems: list[str]) -> list[str]:
    """Relative paths of the regular .md files that may be pages."""
    paths: list[str] = []
    for entry in sorted(root.rglob("*")):
        relative = entry.relative_to(root).as_posix()
        if entry.is_symlink():
            problems.append(f"{relative}: is a symlink; only regular files are published")
        elif entry.is_file() and entry.name.endswith(".md"):
            if PAGE_PATH.match(relative):
                paths.append(relative)
            else:
                problems.append(
                    f"{relative}: not a page path (lowercase words joined by hyphens, "
                    "in lowercase folders, ending in .md)"
                )
    return paths


def content_problems(path: str, data: bytes) -> list[str]:
    """Why the app mustn't serve these bytes: not UTF-8 (its load fails), a BOM, hidden text."""
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        return [f"{path}: not UTF-8"]
    problems: list[str] = []
    if text.startswith(_BOM):
        problems.append(f"{path}: starts with a byte order mark; save it as UTF-8 without BOM")
    hidden = _hidden_characters(path, text)
    if hidden:
        problems.append(hidden)
    return problems


def _check_page(path: str, data: bytes, names: set[str], problems: list[str]) -> None:
    unsafe = content_problems(path, data)
    problems.extend(unsafe)
    if any(problem.endswith(": not UTF-8") for problem in unsafe):
        return
    text = data.decode("utf-8")
    name = page_name(path)
    parsed = parse_page(name, text)
    if parsed.title == name:
        problems.append(f"{path}: no title (frontmatter with a title: line is required)")
    if len(parsed.body) > MAX_READ_CHARS:
        problems.append(
            f"{path}: {len(parsed.body):,} characters; a read returns at most {MAX_READ_CHARS:,}"
        )
    broken = sorted({normalize_page_name(link) for link in _LINK.findall(parsed.body)} - names)
    for target in broken:
        problems.append(f"{path}: broken link [[{target}]]")


def read_local(root: Path) -> LocalWiki:
    """Every page under `root`, read once, and every problem found in them."""
    problems: list[str] = []
    paths = _candidates(root, problems)
    pages = {path: (root / path).read_bytes() for path in paths}
    names = {page_name(path) for path in paths}
    if INDEX_PAGE not in names:
        problems.append(f"no {INDEX_PAGE}.md: the app refuses to start without it")
    for path, data in pages.items():
        _check_page(path, data, names, problems)
    return LocalWiki(pages=pages, problems=[one_line(problem) for problem in problems])
