"""Pytest bootstrap: make the repository root importable.

The library lives in ``mergeatlas/`` at the repository root; test files may
live in ``tests/`` without a package marker.  Inserting the root here keeps
``import mergeatlas`` working under both ``pytest`` and ``python -m pytest``.
"""

import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
