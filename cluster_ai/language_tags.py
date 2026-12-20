"""Conservative BCP 47 syntax validation for dataset language labels."""
from __future__ import annotations

import re

# Syntax-only subset; this does not verify IANA registry membership.
_TAG = re.compile(r"^[A-Za-z]{2,8}(?:-[A-Za-z0-9]{1,8})*$")


def is_well_formed_language_tag(value: object) -> bool:
    return isinstance(value, str) and bool(_TAG.fullmatch(value))
