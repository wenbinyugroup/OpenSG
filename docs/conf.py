"""Sphinx configuration of the OpenSG documentation (the rebuild, opensg.sg_* package).

The template of the OpenSG (JAX) documentation: MyST Markdown pages, the pydata-sphinx-theme, sphinx-design cards and
copy buttons. Added from the OpenSG FEniCSx documentation: the API reference by sphinx.ext.autodoc with
sphinx.ext.napoleon (NumPy docstrings). autodoc imports the package, so the build runs in the OpenSG environment:
    pip install -e ".[docs]"
    sphinx-build -W -b html docs docs/_build/html
"""
import os
import sys
from importlib.metadata import PackageNotFoundError, version as _pkg_version

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))

try:
    release = _pkg_version("opensg")
except PackageNotFoundError:
    release = "unknown"
version = release

project = "OpenSG"
author = "Akshat Bagla, Wenbin Yu, Ernesto Camarena"
copyright = "2026, the OpenSG developers"

extensions = [
    "myst_nb",                # MyST markdown and the tutorial notebooks (stored outputs, not executed)
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinxcontrib.mermaid",
    "sphinx_design",
    "sphinx_copybutton",
]
myst_enable_extensions = ["dollarmath", "amsmath", "colon_fence", "deflist", "attrs_inline"]
myst_heading_anchors = 3
mermaid_height = "auto"     # diagrams at their own size, not squeezed or stretched to a fixed box
mermaid_width = "auto"
numfig = True
numfig_format = {"figure": "Figure %s", "table": "Table %s", "code-block": "Listing %s"}

source_suffix = {".md": "myst-nb", ".ipynb": "myst-nb", ".rst": "restructuredtext"}
nb_execution_mode = "off"
master_doc = "index"
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]

# ---- API reference (autodoc + napoleon, NumPy docstrings)
napoleon_google_docstring = False
napoleon_numpy_docstring = True
napoleon_use_rtype = False
napoleon_use_ivar = True     # Attributes sections as fields: the dataclass fields are not listed twice
autodoc_member_order = "bysource"
autodoc_default_options = {"members": True, "undoc-members": False, "show-inheritance": False}
autodoc_typehints = "none"

# The tutorials folder is written by the tutorial generator (docs/tutorials/). Until it exists the toctree entries
# that point there match no page, and that is not an error of the build.
if not os.path.exists(os.path.join(HERE, "tutorials", "index.md")):
    suppress_warnings = ["toc.empty_glob"]

# ---- HTML (the OpenSG JAX documentation theme)
html_theme = "pydata_sphinx_theme"
html_title = "OpenSG"
html_favicon = "_static/rotor-mark-auto.svg"
html_copy_source = False
html_static_path = ["_static"]
html_css_files = ["custom.css"]
html_show_sourcelink = False
templates_path = ["_templates"]
html_sidebars = {"**": ["site-nav.html"]}
html_theme_options = {
    "icon_links": [
        {
            "name": "GitHub",
            "url": "https://github.com/wenbinyugroup/OpenSG",
            "icon": "fa-brands fa-github",
        },
    ],
    # the rotor mark of the OpenSG website (OpenSG-AI website/_static), one file per colour scheme
    "logo": {
        "text": "OpenSG",
        "image_light": "_static/rotor-mark-light.svg",
        "image_dark": "_static/rotor-mark-dark.svg",
    },
    "show_toc_level": 2,
    "navbar_align": "left",
    "navbar_center": [],
    "primary_sidebar_end": [],
    "navbar_persistent": [],
    "navbar_end": ["navbar-icon-links"],
    "navigation_with_keys": False,
    "secondary_sidebar_items": {"**": ["page-toc"], "reference/code_map": []},   # code map: diagrams use the full width
    "footer_start": ["copyright"],
    "footer_end": [],
}
html_context = {
    "default_mode": "auto",
    "github_user": "wenbinyugroup",
    "github_repo": "OpenSG",
    "github_version": "main",
    "doc_path": "docs",
}

copybutton_prompt_text = r">>> |\$ "
copybutton_prompt_is_regexp = True


def _numpy_sections(lines):
    """In:  docstring lines.  Out: True when the docstring has a NumPy section (a title over a line of dashes)."""
    return any(a.strip() in ("Parameters", "Returns", "Yields", "Raises", "Attributes", "Notes", "Examples")
               and b.strip() and set(b.strip()) == {"-"} for a, b in zip(lines, lines[1:]))


def _verbatim_until_numpy(app, what, name, obj, options, lines):
    """A docstring not yet in the NumPy form (before the renaming pass) is shown as written, in a literal block, so
    its symbols (*, `, |) are not read as markup. A NumPy docstring goes on to napoleon unchanged."""
    if not lines or _numpy_sections(lines):
        return
    body = list(lines)
    lines[:] = ["::", ""] + ["    " + ln for ln in body] + [""]


def setup(app):
    app.connect("autodoc-process-docstring", _verbatim_until_numpy, priority=400)    # before napoleon (500)
