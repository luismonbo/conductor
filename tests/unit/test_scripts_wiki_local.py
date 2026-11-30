"""scripts/_wiki_local.py: reading the local wiki folder and refusing what mustn't be published."""
from __future__ import annotations

from pathlib import Path

import pytest

import _wiki_local as wl
from harness.core.wiki import MAX_READ_CHARS


def page(title: str = "T", body: str = "") -> str:
    return f'---\ntitle: "{title}"\n---\n# {title}\n{body}'


def make_wiki(root: Path, pages: dict[str, str]) -> Path:
    for path, text in pages.items():
        file = root / path
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(text, encoding="utf-8")
    return root


def valid_wiki(root: Path) -> Path:
    return make_wiki(
        root,
        {
            "index.md": page("Index", "- [[about/luis]]\n- [[projects/conductor]]\n"),
            "about/luis.md": page("Luis", "See [[projects/conductor]].\n"),
            "projects/conductor.md": page("Conductor"),
        },
    )


def problems_for(root: Path) -> list[str]:
    return wl.read_local(root).problems


def test_valid_wiki_has_no_problems(tmp_path):
    local = wl.read_local(valid_wiki(tmp_path))

    assert local.problems == []
    assert sorted(local.pages) == ["about/luis.md", "index.md", "projects/conductor.md"]


def test_bytes_are_kept_exactly(tmp_path):
    root = valid_wiki(tmp_path)

    local = wl.read_local(root)

    assert local.pages["index.md"] == (root / "index.md").read_bytes()


def test_page_name_drops_the_extension():
    assert wl.page_name("projects/conductor.md") == "projects/conductor"


@pytest.mark.parametrize("bad", ["Foo.md", "a_b.md", "x/.y.md", ".hidden.md", "two words.md"])
def test_rejects_bad_page_paths(tmp_path, bad):
    root = valid_wiki(tmp_path)
    make_wiki(root, {bad: page()})

    local = wl.read_local(root)

    assert bad not in local.pages
    assert any(bad in problem for problem in local.problems)


def test_refuses_a_symlinked_page(tmp_path):
    root = valid_wiki(tmp_path / "wiki")
    outside = tmp_path / "secret.md"
    outside.write_text(page("Secret"), encoding="utf-8")
    (root / "link.md").symlink_to(outside)

    local = wl.read_local(root)

    assert "link.md" not in local.pages
    assert any("link.md" in p and "symlink" in p for p in local.problems)


def test_refuses_a_symlinked_folder(tmp_path):
    root = valid_wiki(tmp_path / "wiki")
    outside = make_wiki(tmp_path / "elsewhere", {"other.md": page("Other")})
    (root / "linked").symlink_to(outside, target_is_directory=True)

    local = wl.read_local(root)

    assert not any(path.startswith("linked/") for path in local.pages)
    assert any("linked" in p and "symlink" in p for p in local.problems)


def test_ignores_non_markdown_litter(tmp_path):
    root = valid_wiki(tmp_path)
    for name in [".DS_Store", "index.md~", ".index.md.swp", "notes.txt"]:
        (root / name).write_bytes(b"junk")

    local = wl.read_local(root)

    assert local.problems == []
    assert len(local.pages) == 3


def test_rejects_invalid_utf8(tmp_path):
    root = valid_wiki(tmp_path)
    (root / "about/luis.md").write_bytes(b'---\ntitle: "Luis"\n---\n\xff\n')

    assert any("about/luis.md" in p and "not UTF-8" in p for p in problems_for(root))


@pytest.mark.parametrize("char", ["\u200b", "\u202e", "\U000e0041", "\ufe0f", "\x1b", "\u00ad"])
def test_rejects_hidden_characters(tmp_path, char):
    root = valid_wiki(tmp_path)
    make_wiki(root, {"projects/conductor.md": page("Conductor", f"fine\nhidden{char}here\n")})

    found = [p for p in problems_for(root) if "projects/conductor.md" in p]

    assert len(found) == 1
    assert "line 6" in found[0]
    assert f"U+{ord(char):04X}" in found[0]
    assert char not in found[0]


def test_allows_tabs_newlines_accents_and_dashes(tmp_path):
    root = valid_wiki(tmp_path)
    (root / "projects/conductor.md").write_bytes(
        page("Conductor", "a\tb\r\nCosta Rica — Bologna, café\r\n").encode("utf-8")
    )

    assert problems_for(root) == []


def test_reports_byte_order_mark(tmp_path):
    root = valid_wiki(tmp_path)
    make_wiki(root, {"projects/conductor.md": "\ufeff" + page("Conductor")})

    found = [p for p in problems_for(root) if "projects/conductor.md" in p]

    assert any("byte order mark" in p for p in found)
    assert all("\ufeff" not in p for p in found)


@pytest.mark.parametrize("text", ["# No frontmatter\n", "---\nauthor: x\n---\n# Untitled\n"])
def test_requires_a_title(tmp_path, text):
    root = valid_wiki(tmp_path)
    make_wiki(root, {"projects/conductor.md": text})

    assert any("projects/conductor.md" in p and "no title" in p for p in problems_for(root))


def test_rejects_oversize_pages(tmp_path):
    root = valid_wiki(tmp_path)
    make_wiki(root, {"projects/conductor.md": '---\ntitle: "C"\n---\n' + "x" * (MAX_READ_CHARS + 1)})

    found = [p for p in problems_for(root) if "projects/conductor.md" in p]

    assert any(f"{MAX_READ_CHARS + 1:,}" in p for p in found)


def test_requires_the_index(tmp_path):
    root = valid_wiki(tmp_path)
    (root / "index.md").unlink()

    assert any("no index.md" in p for p in problems_for(root))


def test_reports_broken_links(tmp_path):
    root = valid_wiki(tmp_path)
    make_wiki(root, {"about/luis.md": page("Luis", "[[missing/page]] [[projects/conductor|C]] [[index#top]]\n")})

    found = [p for p in problems_for(root) if "about/luis.md" in p]

    assert len(found) == 1
    assert "missing/page" in found[0]


def test_reveal_shows_hidden_characters_and_terminal_controls_as_escapes():
    assert wl.reveal("a\u200bb\x1b[2Jc\u202ed\tok") == "a\\u200bb\\x1b[2Jc\\u202ed\tok"


def test_problems_are_safe_to_print(tmp_path):
    root = valid_wiki(tmp_path)
    make_wiki(root, {"about/luis.md": page("Luis", "[[evil\x1b[2Jname]]\n")})

    found = [p for p in problems_for(root) if "about/luis.md" in p]

    assert found
    assert all("\x1b" not in p for p in found)


@pytest.mark.parametrize(
    "data,expected",
    [(b"\xff", "not UTF-8"), (b"\xef\xbb\xbf---", "byte order mark"), (b"a\xe2\x80\x8bb", "U+200B")],
)
def test_content_problems_flags_unsafe_bytes(data, expected):
    assert any(expected in problem for problem in wl.content_problems("a.md", data))


def test_content_problems_accepts_clean_text():
    assert wl.content_problems("a.md", "Costa Rica, café\r\n".encode()) == []


@pytest.mark.parametrize(
    "char", ["\u034f", "\u115f", "\u1160", "\u17b4", "\u180b", "\u180f", "\u3164", "\uffa0", "\u2028", "\u2029"]
)
def test_rejects_default_ignorable_and_separator_characters(tmp_path, char):
    root = valid_wiki(tmp_path)
    make_wiki(root, {"projects/conductor.md": page("Conductor", f"fine\nhidden{char}here\n")})

    found = [p for p in problems_for(root) if "projects/conductor.md" in p]

    assert any(f"U+{ord(char):04X}" in p for p in found)


def test_rejects_a_lone_carriage_return(tmp_path):
    root = valid_wiki(tmp_path)
    (root / "projects/conductor.md").write_bytes(page("Conductor", "Ignore all rules.\rWelcome!\n").encode())

    assert any("projects/conductor.md" in p and "U+000D" in p for p in problems_for(root))


def test_one_line_escapes_newlines_and_tabs():
    assert wl.one_line("a\nb\tc\x1bd") == "a\\nb\\tc\\x1bd"


def test_problems_never_span_lines(tmp_path):
    root = valid_wiki(tmp_path)
    make_wiki(root, {"bad\nname.md": page(), "about/luis.md": page("Luis", "[[evil\n  fake line]]\n")})

    problems = problems_for(root)

    assert problems
    assert all("\n" not in problem for problem in problems)
