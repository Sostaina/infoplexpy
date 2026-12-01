"""InfoplexPy: machine learning on graphs with information theory."""

from __future__ import annotations

import logging

from infoplex import datasets, exceptions, information
from infoplex._api import cluster, similarity
from infoplex._graphs.attributes import node_table
from infoplex._graphs.construction import graph
from infoplex._result import Clustering
from infoplex.multiplex import Multiplex

__version__ = "0.1.0.dev0"

logging.getLogger("infoplex").addHandler(logging.NullHandler())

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
