# -*- coding: utf-8 -*-
"""Calibration proxy — runtime layer for the calibration kit."""

import sys
import os

# Ensure the parent repo is on sys.path so proxy modules can import
# _calibrate_pipeline and _solve_pipeline when the package is run directly.
_PARENT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PARENT not in sys.path:
    sys.path.insert(0, _PARENT)

__version__ = "0.1.0"
