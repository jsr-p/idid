project = "idid"
copyright = "2026, jsr-p"
author = "jsr-p"


extensions = [
    "sphinx.ext.napoleon",  # before autodoc2
    "myst_parser",
    "autodoc2",
    "sphinx.ext.intersphinx",
    "sphinx.ext.viewcode",
    "sphinx_copybutton",
    "idid._ext.fix_xrefs",
    "idid._ext.add_types_modules",
]

intersphinx_mapping = {
    # downloads objects.inv from python which allows for referencing their
    # objects using e.g. {py:attr}`polars.Series.dtype` see:
    # https://www.sphinx-doc.org/en/master/usage/extensions/intersphinx.html
    "python": ("https://docs.python.org/3", None),
}

autodoc2_packages = [
    "../../src/idid",
]

# Only document the public top-level API. The package modules contain many
# implementation helpers that are useful internally but too noisy for users.
autodoc2_module_all_regexes = [
    r"idid$",
    r"idid\.estimators$",
    r"idid\.aggregate$",
    r"idid\.dridid$",
    r"idid\.dmlidid$",
]

autodoc2_hidden_objects = [
    "inherited",
]
autodoc2_module_summary = True
autodoc2_no_index = False

autodoc2_render_plugin = "myst"
autodoc2_hidden_objects = [
    "inherited",
    "dunder",
    "private",
]

autodoc2_hidden_regexes = [
    # These are implementation-level aggregation helpers. Users should call
    # `agg_latt(..., method=...)` rather than constructing IDidAggParams.
    r"idid\.agg_calendar$",
    r"idid\.agg_dynamic$",
    r"idid\.agg_sel$",
    r"idid\.agg_simple$",
    r"idid\.aggregate\.agg_calendar$",
    r"idid\.aggregate\.agg_dynamic$",
    r"idid\.aggregate\.agg_sel$",
    r"idid\.aggregate\.agg_simple$",
    r"idid\.aggregate\.agg_calendar_cumu$",
    r"idid\.aggregate\.agg_calendar_cumu_nw$",
    r"idid\.aggregate\.agg_calendar_nw$",
    r"idid\.aggregate\.agg_cohort_nw$",
    r"idid\.aggregate\.agg_dynamic_nw$",
    r"idid\.aggregate\.agg_sel_custom$",
]


autodoc2_skip_module_regexes = [
    r"idid._ext*",
    r"idid\.(?!(estimators|aggregate|dridid|dmlidid)$).*",
]

myst_enable_extensions = [
    "attrs_block",
    "attrs_inline",
    "amsmath",
    "dollarmath",
    # for writing :param:`param_name` in docstrings
    "fieldlist",
]
myst_number_code_blocks = ["python"]
myst_heading_anchors = 2


# autodoc-typehints
always_use_bars_union = True
typehints_fully_qualified = False
always_document_param_types = False
typehints_defaults = "comma"  # Use braces for type hints


# python options:
# https://www.sphinx-doc.org/en/master/usage/configuration.html#confval-python_maximum_signature_line_length
python_maximum_signature_line_length = 80
python_use_unqualified_type_names = True


templates_path = ["_templates"]
html_static_path = ["_static"]
html_css_files = ["custom.css"]
exclude_patterns = []

source_suffix = {
    ".md": "markdown",
    ".qmd": "markdown",
    ".rst": "restructuredtext",
}


html_theme = "furo"
