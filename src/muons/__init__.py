# SPDX-License-Identifier: MPL-2.0 AND LicenseRef-Commons-Clause-License-Condition-1.0
# <!-- // /*  d a r k s h a p e s */ -->

"""Composable Python modules."""

import os
import sys
from importlib.metadata import entry_points

# Merge namespace portions of `muons` shipped by plugin distributions.
# The core package is regular (has __init__.py), so Python would otherwise
# stop at this directory and never see sibling `muons/` dirs on sys.path.
_here = os.path.dirname(__file__)
for _entry in sys.path:
    _candidate = os.path.join(_entry, "muons")
    if os.path.isdir(_candidate) and _candidate != _here and _candidate not in __path__:
        __path__.append(_candidate)

for _ep in entry_points(group="muons"):
    sys.modules.setdefault(f"muons.{_ep.name}", _ep.load())