# --- Project information ---
project = 'pyc2ray'
copyright = '2024, Michele Bianco'
author = 'Michele Bianco'
# The version is set in meson.build only
import re as _re
from pathlib import Path as _Path

version = _re.search(
    r"version:\s*'([^']+)'",
    (_Path(__file__).resolve().parent.parent / "meson.build").read_text(),
).group(1)
release = version

# --- Option for HTML output ---
import sphinx_rtd_theme

html_theme = "sphinx_rtd_theme"
html_logo = 'fig/logo.png'
html_theme_path = [sphinx_rtd_theme.get_html_theme_path()]

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.coverage",
    "sphinx.ext.doctest",
    "sphinx.ext.extlinks",
    "sphinx.ext.ifconfig",
    "sphinx.ext.napoleon",
    "sphinx.ext.todo",
    "sphinx.ext.viewcode",
    "sphinx.ext.mathjax",
    "sphinx.ext.autosectionlabel",
    "numpydoc",
    "nbsphinx"
]

# Section labels are "<document>:<title>", so pages may share section titles (e.g. docs/benchmarks/*)
autosectionlabel_prefix_document = True
