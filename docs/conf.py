"""Sphinx configuration for the canonical Jittor documentation tree."""

try:
    from importlib.metadata import version
except ImportError:  # pragma: no cover - documentation tooling uses Python 3.11
    from importlib_metadata import version
from importlib.util import module_from_spec, spec_from_file_location
import os
from pathlib import Path
import re


project = "Jittor"
copyright = "2026, Jittor contributors"
author = "Jittor contributors"
release = version("jittor")
version = release

extensions = [
    "myst_parser",
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",
    "sphinx.ext.intersphinx",
    "sphinx.ext.viewcode",
    "sphinx.ext.autosectionlabel",
]

source_suffix = {".md": "markdown"}
master_doc = "index"
language = "zh_CN"
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]

myst_enable_extensions = ["colon_fence", "deflist", "substitution"]
autosummary_generate = False
autodoc_typehints = "none"
autodoc_member_order = "bysource"
autosectionlabel_prefix_document = True
napoleon_google_docstring = True
napoleon_numpy_docstring = True
intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
    "pytorch": ("https://docs.pytorch.org/docs/stable/", None),
}
intersphinx_cache_limit = 7
intersphinx_timeout = 60


nitpicky = True
nitpick_ignore = [
    ("py:class", "None."),
    ("py:class", "callable"),
    ("py:class", "compute_uv"),
    ("py:class", "dim"),
    ("py:class", "jittor array"),
    ("py:class", "jittor type-cast function"),
    ("py:class", "jittor.Var."),
    ("py:class", "jittor.dataset.dataset.VarDataset"),
    ("py:class", "jittor.jittor_core.Var"),
    ("py:class", "keepdim"),
    ("py:class", "number"),
    ("py:class", "optional"),
    ("py:class", "string"),
    ("py:func", "matrix_norm"),
    ("py:func", "svdvals"),
    ("py:func", "vector_norm"),
]

templates_path = ["_templates"]
html_theme = "sphinx_book_theme"
html_title = "Jittor documentation"
html_logo = "_static/logo.png"
html_css_files = ["reference.css"]
html_static_path = ["_static"]
html_sidebars = {
    "**": [
        "navbar-logo.html",
        "version-switcher.html",
        "language-switcher.html",
        "icon-links.html",
        "search-button-field.html",
        "sbt-sidebar-nav.html",
    ]
}
html_theme_options = {
    "repository_url": "https://github.com/Jittor/jittor",
    "repository_branch": "master",
    "path_to_docs": "docs",
    "use_repository_button": True,
    "use_issues_button": True,
    "use_edit_page_button": True,
    "show_toc_level": 2,
    "navigation_with_keys": False,
    # PyData Sphinx Theme 0.20 injects search-button-field into the top navbar
    # when navbar_persistent is omitted, duplicating sphinx_book_theme's sidebar search.
    "navbar_persistent": [],
    "switcher": {
        "json_url": os.environ.get("JITTOR_DOCS_SWITCHER_URL", "../versions.json"),
        "version_match": os.environ.get("JITTOR_DOCS_VERSION_MATCH", version),
    },
    "check_switcher": False,
    "show_version_warning_banner": True,
}


def _expand_sphinx_only(app, docname, source):
    """Reveal site navigation comments for Sphinx, leaving GitHub pages readable."""
    # The second navigation root has no parent. Add this only for Sphinx:
    # Jekyll would consume a source file starting with YAML as a site page.
    if docname == "index.en":
        source[0] = "---\norphan: true\n---\n\n" + source[0]
    source[0] = re.sub(
        r"<!-- sphinx-only\n(.*?)\n-->",
        lambda match: match.group(1), source[0], flags=re.DOTALL,
    )


def _language_navigation(app, pagename, templatename, context, doctree):
    """Keep both languages in one build, each with its own navigation root."""
    from pydata_sphinx_theme.toctree import get_nonroot_toctree
    from sphinx.environment.adapters.toctree import TocTree

    english = pagename.endswith(".en")
    paired = pagename[:-3] if english else pagename + ".en"
    if paired in app.env.found_docs or pagename in {"search", "search.en"}:
        context.update(translation=context["pathto"](paired), translation_lang="zh" if english else "en",
                       translation_label="中文" if english else "English")
    if english:
        # Sphinx derives previous / next links only for the primary root.
        # The paired tables of contents have the same order.
        for key, neighbor in zip(("prev", "next"), app.builder.relations.get(paired, ())[1:]):
            if neighbor:
                target = neighbor + ".en"
                context[key] = {
                    "link": app.builder.get_relative_uri(pagename, target),
                    "title": app.builder.render_partial(app.env.titles[target])["title"],
                }
        pathto = context["pathto"]

        def localized_path(path, *args, **kwargs):
            paths = {"search": "search.en", "searchindex.js": "searchindex.en.js"}
            return pathto(paths.get(path, path), *args, **kwargs)

        context["pathto"] = localized_path

        def english_tree(**options):
            tree = get_nonroot_toctree(app, pagename, "index.en", TocTree(app.env), **options)
            return app.builder.render_partial(tree)["fragment"] if tree else ""

        # Theme components are rendered during the page-context event.
        context.update(_=lambda message: message, gettext=lambda message: message)
        context.update(root_doc="index.en", master_doc="index.en", language="en",
                       toctree=english_tree, root_title=app.env.titles["index.en"].astext())


def _english_controls(app, pagename, templatename, context, doctree):
    # sphinx-book-theme installs its own translator after sidebar generation.
    if not pagename.endswith(".en"):
        return
    from sphinx.locale import _
    from sphinx_book_theme.header_buttons import translation

    # Header buttons and permalink titles have already been translated.
    labels = ("Source repository", "Source repositories", "Repository", "Open issue",
              "Open an issue", "Suggest edit", "Download source file", "Print to PDF",
              "Download this page", "Fullscreen mode")
    originals = {translation(label): label for label in labels}
    context["translate"] = lambda text: originals.get(text, text)
    for button in context.get("header_buttons", ()):
        if "tooltip" in button:
            button["tooltip"] = originals.get(button["tooltip"], button["tooltip"])
    if "body" in context:
        for suffix in ("definition", "heading", "term", "table", "image", "code", "toctree"):
            label = "Link to this " + suffix
            context["body"] = context["body"].replace(
                'title="{}"'.format(_(label)), 'title="{}"'.format(label)
            )
    context["script_files"] = [
        script for script in context.get("script_files", ())
        if not str(getattr(script, "filename", script)).endswith("translations.js")
    ]
    if pagename == "search.en":
        # PyData uses this name to avoid loading the search scripts twice.
        context["pagename"] = "search"


def _english_search_page(app):
    yield "search.en", {}, "search.html"


def _english_search_index(app, exception):
    """Reuse indexed English content and point Python objects at their translations."""
    if exception or app.builder.name != "html":
        return
    from sphinx.search import js_index

    root = Path(app.outdir)
    data = js_index.loads((root / "searchindex.js").read_text(encoding="utf-8"))
    documents = {name: i for i, name in enumerate(data["docnames"])}
    english = {i for name, i in documents.items() if name.endswith(".en")}
    for entries in data["objects"].values():
        for entry in entries:
            entry[0] = documents[data["docnames"][entry[0]] + ".en"]
    for kind in data["objnames"].values():
        kind[2] = kind[1]
    for key in ("terms", "titleterms"):
        filtered = {}
        for term, ids in data[key].items():
            matches = [i for i in (ids if isinstance(ids, list) else [ids]) if i in english]
            if matches:
                filtered[term] = matches
        data[key] = filtered
    for key in ("alltitles", "indexentries"):
        filtered = {}
        for title, rows in data[key].items():
            matches = [row for row in rows if row[0] in english]
            if matches:
                filtered[title] = matches
        data[key] = filtered
    (root / "searchindex.en.js").write_text(js_index.dumps(data), encoding="utf-8")


def _redirect_mpi(app, exception):
    """Preserve bookmarks after folding MPI into the multi-GPU guide."""
    if exception or app.builder.name != "html":
        return
    folder = Path(app.outdir) / "guides" / "distributed"
    for suffix, label in (("", "单机多卡训练与 MPI"), (".en", "Multi-GPU training and MPI")):
        target = f"distributed-training{suffix}.html"
        (folder / f"distributed-mpi{suffix}.html").write_text(
            f'<!doctype html><meta charset="utf-8"><title>{label}</title>'
            f'<meta http-equiv="refresh" content="0; url={target}">'
            f'<a href="{target}">{label}</a>\n', encoding="utf-8",
        )


def setup(app):
    adapter_path = Path(__file__).with_name("_myst_autodoc.py")
    spec = spec_from_file_location("_jittor_myst_autodoc", str(adapter_path))
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load MyST autodoc adapter: {}".format(adapter_path))
    module = module_from_spec(spec)
    spec.loader.exec_module(module)

    app.connect("html-page-context", _language_navigation, priority=200)
    app.connect("source-read", _expand_sphinx_only)
    app.connect("html-page-context", _english_controls, priority=900)
    app.connect("html-collect-pages", _english_search_page)
    app.connect("build-finished", _english_search_index)
    app.connect("build-finished", _redirect_mpi)
    tutorial_path = Path(__file__).with_name("_tutorials.py")
    tutorial_spec = spec_from_file_location("_jittor_tutorials", str(tutorial_path))
    tutorials = module_from_spec(tutorial_spec)
    tutorial_spec.loader.exec_module(tutorials)
    tutorials.setup(app)
    metadata = module.setup(app)
    return metadata

# Keep section links usable in both Markdown readers and the generated site.
myst_heading_anchors = 4
