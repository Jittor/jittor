"""Render the runnable courses directly from examples, without writing to the checkout."""

import base64
import re
from urllib.parse import urljoin
from pathlib import Path

import jupytext
import nbformat


_CELL = re.compile(r"^```\{code-cell\} ipython3\n.*?^```[ \t]*$", re.MULTILINE | re.DOTALL)
_REFERENCE = re.compile(r"^<!-- cell:(\d+) -->[ \t]*$", re.MULTILINE)
_OPTIONS = re.compile(r"^:tags: \[([^\]]+)\]\n")
_LINK = re.compile(r"(!?\[[^\]\n]*\])\(([^)\s]+)\)")


def lesson(root, topic, english):
    """English narrative references the same executable cells, in the same order."""
    original = (root / (topic + ".md")).read_text(encoding="utf-8")
    header, source = original.split("\n---\n", 1)
    if english:
        source = (root / (topic + ".en.md")).read_text(encoding="utf-8")
        cells = _CELL.findall(original)
        ids = [int(n) for n in _REFERENCE.findall(source)]
        if not cells or ids != list(range(1, len(cells) + 1)) or _CELL.search(source):
            raise ValueError("Missing, duplicated or reordered cells in " + topic + ".en.md")
        source = _REFERENCE.sub(lambda m: cells[int(m[1]) - 1], source)
    return header + "\n---\n", source.strip()


def _code_block(match, english):
    code = match[0].split("\n", 1)[1].rsplit("\n", 1)[0]
    options = _OPTIONS.match(code)
    label = ""
    if options:
        tags = [t.strip() for t in options[1].split(",")]
        if "skip-execution" in tags:
            names = {"cuda": "CUDA", "network": "网络", "long-running": "长时间训练",
                     "interactive": "交互", "gan": "GAN"}
            reasons = [t if english else names[t] for t in tags if t != "skip-execution"]
            label = ("**Optional: " if english else "**选做：") + ", ".join(reasons) + "**\n\n"
        code = code[options.end():]
    return label + "```python\n" + code.strip("\n") + "\n```"


def _links(text, base, online, attachments=None):
    def convert(match):
        label, target = match.groups()
        if ":" in target or target.startswith("#"):
            return match[0]
        if target.startswith("figs/"):
            if online:
                path = "../../examples/notebooks/" + target
            else:
                figure = Path(__file__).resolve().parents[1] / "examples/notebooks" / target
                kind = {".svg": "image/svg+xml", ".png": "image/png"}[figure.suffix]
                data = figure.read_bytes()
                payload = data.decode("utf-8") if figure.suffix == ".svg" else base64.b64encode(data).decode("ascii")
                attachments[figure.name] = {kind: payload}
                path = "attachment:" + figure.name
        elif target.startswith("../../docs/"):
            path = "../" + target[len("../../docs/"):] if online else urljoin(base, target)
        elif target == "README.md":
            path = "index.md" if online else base + target
        elif target.endswith(".md"):
            path = target if online else base + target
        else:
            return match[0]
        return "{}({})".format(label, path)
    return _LINK.sub(convert, text)


def _downloads(app, slug, header, text, base, english):
    """A fresh Run All must work on CPU; retain optional extensions as reading cells."""
    nb = jupytext.reads(header + text, fmt="md:myst")
    parts = []
    for index, cell in enumerate(nb.cells):
        cell.id = "cell-{}".format(index)
        if cell.cell_type == "markdown":
            attachments = {}
            cell.source = _links(cell.source, base, False, attachments)
            if attachments:
                cell.attachments = attachments
            continue
        if cell.cell_type != "code":
            continue
        if "skip-execution" in cell.metadata.get("tags", ()):
            note = "Optional exercise" if english else "选做练习"
            nb.cells[index] = nbformat.v4.new_markdown_cell(
                "**{}**\n\n```python\n{}\n```".format(note, cell.source), id=cell.id)
            continue
        parts.append(cell.source)
    if not parts:
        raise ValueError("No runnable code in " + slug)
    script = "\n\n".join(parts) + "\n"
    compile(script, slug + ".py", "exec")
    folder = Path(app.outdir) / "_downloads" / "tutorials"
    folder.mkdir(exist_ok=True, parents=True)
    nbformat.validate(nb)
    nbformat.write(nb, folder / (slug + ".ipynb"))
    (folder / (slug + ".py")).write_text(script, encoding="utf-8")


def render_lesson(app, docname, source):
    if not docname.startswith("tutorials/") or docname.split("/")[-1] in ("index", "index.en"):
        return
    slug = docname.split("/")[-1]
    english = slug.endswith(".en")
    topic = slug[:-3] if english else slug
    root = Path(app.srcdir).parent / "examples" / "notebooks"
    for path in (root / (topic + ".md"), root / (slug + ".md"), Path(__file__)):
        app.env.note_dependency(str(path))
    header, body = lesson(root, topic, english)
    revision = app.api_revision or "master"
    base = "https://github.com/Jittor/jittor/blob/{}/examples/notebooks/".format(revision)
    for figure in re.findall(r"!\[[^\]]*\]\((figs/[^)]+)\)", body):
        app.env.note_dependency(str(root / figure))
    if app.builder.name == "html":
        _downloads(app, slug, header, body, base, english)
    title, content = body.split("\n", 1)
    intro = ("[Source]({}{}.md) · Download the offline CPU lesson: " if english else
             "[查看源码]({}{}.md) · 下载 CPU 离线版：").format(base, topic)
    files = ("<a download href=\"../_downloads/tutorials/{0}.ipynb\">Notebook</a> · "
             "<a download href=\"../_downloads/tutorials/{0}.py\">Python</a>").format(slug)
    content = _links(content, base, True)
    content = _CELL.sub(lambda m: _code_block(m, english), content)
    source[0] = "{}\n\n{}{}\n\n{}\n".format(title, intro, files, content.strip())


def _copy_sources(app, exception):
    """The theme's Markdown download must contain the lesson, not the GitHub pointer."""
    if exception or app.builder.name != "html" or not app.config.html_copy_source:
        return
    root = Path(app.srcdir).parent / "examples" / "notebooks"
    for docname in app.env.found_docs:
        if not docname.startswith("tutorials/"):
            continue
        path = Path(app.outdir) / "_sources" / (docname + ".md")
        if path.name in ("index.md", "index.en.md"):
            continue
        topic = path.name.split(".")[0]
        _, body = lesson(root, topic, path.name.endswith(".en.md"))
        path.write_text(body + "\n", encoding="utf-8")


def setup(app):
    app.connect("source-read", render_lesson)
    app.connect("build-finished", _copy_sources)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
