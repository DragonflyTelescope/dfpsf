# Configuration file for the Sphinx documentation builder.
#
# For the full list of built-in configuration values, see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html
import os
import sys

sys.path.insert(0, os.path.abspath("../../src"))  # or wherever your code lives

# -- Project information -----------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#project-information

project = "dfpsf"
copyright = "2025, Carter Lee Rhea"
author = "Carter Lee Rhea"
release = "v0.0.0"

# -- General configuration ---------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#general-configuration

# Extensions
extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sphinx.ext.mathjax",
    "sphinx_autodoc_typehints",
    "nbsphinx",
    "myst_parser",
]

# Theme
# html_theme = 'sphinx_rtd_theme'
html_theme = "sphinx_nefertiti"
html_theme_options = {
    "font_family": "'Roboto', sans-serif",
    "font_size": "1.0em",
    "headings_font_family": "'Montserrat', sans-serif",
    "code_font_family": "'Fira Code', monospace",
    "code_font_size": "0.9em",
}
# AutoDoc settings
autodoc_member_order = "bysource"  # 'alphabetical', 'groupwise', or 'bysource'
autodoc_default_options = {
    "members": True,
    "member-order": "bysource",
    "special-members": "__init__",
    "undoc-members": True,
    "exclude-members": "__weakref__",
    "show-inheritance": True,
}

# Napoleon settings (for Google/NumPy style docstrings)
napoleon_google_docstring = True
napoleon_numpy_docstring = True
napoleon_include_init_with_doc = False
napoleon_include_private_with_doc = False
napoleon_include_special_with_doc = True
napoleon_use_admonition_for_examples = True
napoleon_use_admonition_for_notes = True
napoleon_use_admonition_for_references = True
napoleon_use_ivar = False
napoleon_use_param = True
napoleon_use_rtype = True
napoleon_preprocess_types = False
napoleon_type_aliases = None
napoleon_attr_annotations = True


autosummary_generate = True  # Generate stub pages for each entry in autosummary

# For Jupyter notebooks
nbsphinx_execute = "auto"  # Execute notebooks during build
nbsphinx_allow_errors = True
# Add any paths that contain templates
templates_path = ["_templates"]
# Add any paths that contain images to be included in the docs
html_static_path = ["_static", "images"]
# List of patterns to exclude
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]

# Source file suffix
source_suffix = [".rst", ".md"]
