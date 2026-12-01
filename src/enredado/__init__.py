"""enredado: machine learning on graphs with information theory."""

from __future__ import annotations

import logging

from enredado import datasets, exceptions, information
from enredado._api import cluster, similarity
from enredado._graphs.attributes import node_table
from enredado._graphs.construction import graph
from enredado._result import Clustering
from enredado.multiplex import Multiplex

__version__ = "0.1.0.dev0"

logging.getLogger("enredado").addHandler(logging.NullHandler())

__all__ = [
    "Clustering",
    "Multiplex",
    "__version__",
    "cluster",
    "datasets",
    "exceptions",
    "graph",
    "information",
    "node_table",
    "similarity",
]
