from typing import Any, List

import flashinfer  # noqa: F401

# import tlcpack_sphinx_addon
# Configuration file for the Sphinx documentation builder.
#
# For the full list of built-in configuration values, see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

# -- Project information -----------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#project-information

# FlashInfer's docs environment already includes PyTorch and Triton. Use
# the real modules so import-time decorators can load their submodules.
autodoc_mock_imports = [
    "flashinfer._build_meta",
    "cuda",
    "quack",
    "numpy",
    "einops",
    "mpi4py",
]

project = "FlashInfer"
author = "FlashInfer Contributors"
copyright = f"2023-2026, {author}"

version = flashinfer.__version__
release = flashinfer.__version__

# -- General configuration ---------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#general-configuration

extensions = [
    "sphinx_tabs.tabs",
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.autosummary",
    "sphinx.ext.mathjax",
    "sphinx_gallery.gen_gallery",
    "sphinx_reredirects",
]

autodoc_default_flags = ["members"]
autosummary_generate = True

source_suffix = [".rst"]

language = "en"

exclude_patterns = [
    "_build",
    "Thumbs.db",
    ".DS_Store",
    "tutorials/jax_tvm_ffi/README.rst",
]

# The name of the Pygments (syntax highlighting) style to use.
pygments_style = "sphinx"

sphinx_gallery_conf = {
    "examples_dirs": "tutorials/jax_tvm_ffi",
    "gallery_dirs": "tutorials/generated/jax_tvm_ffi",
    "filename_pattern": r".*\.py",
    "plot_gallery": "False",
    "download_all_examples": False,
}

# A list of ignored prefixes for module index sorting.
# If true, `todo` and `todoList` produce output, else they produce nothing.
todo_include_todos = False

# -- Options for HTML output ----------------------------------------------

html_theme = "furo"  # "sphinx_rtd_theme"

templates_path: List[Any] = ["_templates"]

html_static_path = ["_static"]

html_theme_options = {
    "logo_only": True,
    "light_logo": "FlashInfer-white-background.png",
    "dark_logo": "FlashInfer-black-background.png",
}

redirect_html_template_file = "_templates/redirect.html"
redirects = {
    "api/moe_ep_communication": "../generated/flashinfer.moe_ep.MoEEpCommunication.html",
    "generated/flashinfer.moe_ep.MoEEpDispatchResult": (
        "flashinfer.moe_ep.MoEEpCommunication.html#flashinfer.moe_ep.MoEEpDispatchResult"
    ),
}


def _moe_ep_signature(app, what, name, obj, options, signature, return_annotation):
    # Show the dispatch result as a field table and document the full config
    # constructor separately, below the recommended keyword arguments.
    if what == "class" and name in {
        "flashinfer.moe_ep.MoEEpDispatchResult",
        "flashinfer.moe_ep.NVLinkOneSidedConfig",
    }:
        return "", None
    return None


def _wrap_moe_ep_titles(app, pagename, templatename, context, doctree):
    # Add break opportunities after dots without changing copied names or search titles.
    prefix = "flashinfer.moe_ep."
    wrapped = prefix.replace(".", ".<wbr>")
    if "furo_navigation_tree" in context:
        context["furo_navigation_tree"] = context["furo_navigation_tree"].replace(
            ">" + prefix, ">" + wrapped
        )
    if pagename.startswith("generated/" + prefix):
        context["body"] = context["body"].replace("<h1>" + prefix, "<h1>" + wrapped, 1)


def setup(app):
    app.connect("autodoc-process-signature", _moe_ep_signature)
    app.connect("html-page-context", _wrap_moe_ep_titles, priority=600)
