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
    if paired in app.env.found_docs:
        context.update(translation=paired, translation_lang="zh" if english else "en",
                       translation_label="中文" if english else "English")
    if english:
        def english_tree(**options):
            tree = get_nonroot_toctree(app, pagename, "index.en", TocTree(app.env), **options)
            return app.builder.render_partial(tree)["fragment"] if tree else ""

        # Theme components are rendered during the page-context event.
        context.update(_=lambda message: message, gettext=lambda message: message)
        context.update(root_doc="index.en", master_doc="index.en", language="en",
                       toctree=english_tree, root_title=app.env.titles["index.en"].astext())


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
    app.connect("build-finished", _redirect_mpi)
    metadata = module.setup(app)
    return metadata

# Keep section links usable in both Markdown readers and the generated site.
myst_heading_anchors = 4
