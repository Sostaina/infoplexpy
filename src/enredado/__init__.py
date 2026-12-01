"""enredado: machine learning on graphs with information theory."""

from __future__ import annotations

import logging

from enredado import exceptions, information

__version__ = "0.1.0.dev0"

logging.getLogger("enredado").addHandler(logging.NullHandler())

__all__ = ["__version__", "exceptions", "information"]
