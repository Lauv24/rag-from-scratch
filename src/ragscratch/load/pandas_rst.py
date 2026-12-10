"""pandas User Guide (.rst, Sphinx) -> markdown-style text, written by hand (no docutils).

Handles what the User Guide actually uses (counted over all 29 files):
section titles (underline / overline), ``.. ipython::`` and ``.. code-block::`` (-> code fences;
``:suppress:`` setup blocks are dropped because readers never see them), admonitions
(note / warning / versionadded ...), ``csv-table``, ``math``, Sphinx roles (``:meth:`~DataFrame.x```,
``:ref:`text <label>```), and Jinja/toctree/image/currentmodule boilerplate (dropped).
"""

from __future__ import annotations

import re
from pathlib import Path

from . import Document, slugify, tidy

BASE_URL = "https://pandas.pydata.org/docs/user_guide/"
_ADORN = re.compile(r"^([=\-~^\"'`#*+<>:.!_])\1{2,}\s*$")
_DIRECTIVE = re.compile(r"^\.\.\s+([a-zA-Z-]+)::\s*(.*)$")
_LABEL = re.compile(r"^\.\.\s+_[^:]+:\s*$")
_ADMONITIONS = {"note", "warning", "tip", "important", "attention", "caution", "danger", "hint",
                "seealso", "versionadded", "versionchanged", "deprecated"}
_DROP = {"toctree", "autosummary", "image", "figure", "currentmodule", "raw", "only", "contents",
         "include", "highlight"}


def _role(m: re.Match) -> str:
    kind, body = m.group(1), m.group(2)
    if kind == "ref" or kind == "doc":
        t = re.match(r"(.+?)\s*<[^>]+>$", body, re.S)
        return t.group(1) if t else body
    if kind == "issue":
        return f"GH {body}"
    if kind == "math":
        return body
    t = re.match(r"(.+?)\s*<([^>]+)>$", body, re.S)  # :meth:`text <target>`
    if t:
        return f"`{t.group(1)}`"
    if body.startswith("~"):  # ~DataFrame.groupby -> groupby
        body = body[1:].rsplit(".", 1)[-1]
    return f"`{body}`"


def inline(text: str) -> str:
    text = re.sub(r":([a-z]+):`([^`]+)`", _role, text)
    text = re.sub(r"``([^`]+)``", r"`\1`", text)
    text = re.sub(r"`([^`<]+?)\s*<(https?://[^>]+)>`__?", r"\1 (\2)", text)  # external links
    return text


def _block(lines: list[str], i: int) -> tuple[list[str], int]:
    """Indented body of a directive starting at line i. Returns (dedented lines, next index)."""
    body: list[str] = []
    while i < len(lines) and (not lines[i].strip() or lines[i].startswith((" ", "\t"))):
        body.append(lines[i])
        i += 1
    while body and not body[-1].strip():
        body.pop()
    ind = min((len(l) - len(l.lstrip()) for l in body if l.strip()), default=0)
    return [l[ind:] for l in body], i


def _options(body: list[str]) -> tuple[dict[str, str], list[str]]:
    opts: dict[str, str] = {}
    k = 0
    while k < len(body) and not body[k].strip():
        k += 1
    while k < len(body) and re.match(r"^:[\w-]+:", body[k]):
        name, _, val = body[k][1:].partition(":")
        opts[name] = val.strip()
        k += 1
    while k < len(body) and not body[k].strip():
        k += 1
    return opts, body[k:]


def _csv_row(line: str) -> list[str]:
    return [c.strip().strip('"') for c in re.findall(r'"[^"]*"|[^,]+', line)]


def convert(rst: str) -> tuple[str, list[str]]:
    """Returns (markdown text, list of section titles in order)."""
    lines = rst.replace("\t", "    ").splitlines()
    out: list[str] = []
    styles: list[tuple[str, bool]] = []  # heading styles in order of first use -> level
    titles: list[str] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        s = line.strip()
        # ---- headings: [overline] title underline
        over = bool(_ADORN.match(s)) and i + 2 < len(lines) and _ADORN.match(lines[i + 2].strip()) \
            and lines[i + 1].strip() and not _ADORN.match(lines[i + 1].strip())
        under = (not over and s and i + 1 < len(lines) and _ADORN.match(lines[i + 1].strip())
                 and len(lines[i + 1].strip()) >= len(s) - 1 and not line.startswith(" ")
                 and not _DIRECTIVE.match(s))
        if over or under:
            title = lines[i + 1].strip() if over else s
            char = (lines[i + 2] if over else lines[i + 1]).strip()[0]
            style = (char, bool(over))
            if style not in styles:
                styles.append(style)
            level = styles.index(style) + 1
            title = inline(title).replace("`", "")
            titles.append(title)
            out += ["", "#" * min(level, 6) + " " + title, ""]
            i += 3 if over else 2
            continue
        if s in ("{{ header }}",) or _LABEL.match(s):
            i += 1
            continue
        d = _DIRECTIVE.match(s)
        if d and not line.startswith(" "):
            name, arg = d.group(1).lower(), d.group(2).strip()
            body, i = _block(lines, i + 1)
            opts, content = _options(body)
            if name in _DROP:
                continue
            if name == "ipython":
                if "suppress" in opts:
                    continue
                code = [l for l in content if not l.strip().startswith(("@savefig", "@verbatim", "@doctest"))]
                out += ["", "```python", *code, "```", ""]
            elif name in ("code-block", "code", "sourcecode"):
                out += ["", f"```{arg}", *content, "```", ""]
            elif name == "math":
                out += ["", *([arg] if arg else []), *content, ""]
            elif name == "csv-table":
                rows = []
                if "header" in opts:
                    rows.append(" | ".join(_csv_row(opts["header"])))
                rows += [" | ".join(_csv_row(r)) for r in content if r.strip()]
                out += ["", *([f"Table: {inline(arg)}"] if arg else []), *map(inline, rows), ""]
            elif name in _ADMONITIONS:
                label = {"versionadded": "New in version", "versionchanged": "Changed in version",
                         "deprecated": "Deprecated since version", "seealso": "See also"}.get(name, name.capitalize())
                head = f"**{label}{' ' + arg if arg else ''}:**" if name.startswith(("version", "deprecated")) \
                    else f"**{label}:**{' ' + inline(arg) if arg else ''}"
                inner, _ = convert("\n".join(content)) if content else ("", [])
                out += ["", head, inner.strip(), ""]
            elif name == "rubric":
                out += ["", f"**{inline(arg)}**", ""]
            else:  # unknown directive: keep its text so nothing is silently lost
                out += ["", *map(inline, content), ""]
            continue
        if s.startswith(".. ") or s == "..":  # comment
            _, i = _block(lines, i + 1)
            continue
        out.append(line[:-1] if line.rstrip().endswith("::") else line)  # "Example::" -> "Example:"
        i += 1
    # inline markup last, over whole paragraphs (roles can wrap across lines), never inside code
    parts = re.split(r"(```.*?\n```)", "\n".join(out), flags=re.S)
    parts = [p if k % 2 else inline(p) for k, p in enumerate(parts)]
    return tidy("".join(parts)), titles


def load_file(path: Path) -> Document:
    text, _ = convert(path.read_text(encoding="utf-8"))
    from ..chunking import split_sections  # local import: avoid a cycle at package import

    url = BASE_URL + path.stem + ".html"
    anchors = {}
    for sec in split_sections(text):
        if sec.path and sec.path not in anchors:
            anchors[sec.path] = f"{url}#{slugify(sec.path.split(' > ')[-1])}"
    title = next(iter(anchors), path.stem)
    return Document(doc_id=f"pandas/{path.stem}", title=title.split(" > ")[0], source="pandas",
                    url=url, text=text, anchors=anchors)


def load_dir(folder: str | Path, skip: tuple[str, ...] = ("index",)) -> list[Document]:
    return [load_file(p) for p in sorted(Path(folder).glob("*.rst")) if p.stem not in skip]
