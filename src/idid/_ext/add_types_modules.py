"""
Extension to append types to autodoc2 generated api docs.

Requires my PR:
    ~/gh-repos/documentation-stuff/sphinx-autodoc2
"""

import re

from sphinx.application import Sphinx
from sphinx.util.typing import ExtensionMetadata

EMPTY_VALUE_RE = re.compile(r"\n:value: >\n   (?:None|'field\(\.\.\.\)')\n")


def append_extra(app: Sphinx, docname: str, source: list[str]) -> None:
    source[0] = EMPTY_VALUE_RE.sub("", source[0])


def setup(app: Sphinx) -> ExtensionMetadata:
    app.connect("source-read", append_extra)

    return {
        "version": "0.1",
        "env_version": 1,
        "parallel_read_safe": True,
        "parallel_write_safe": True,
    }
