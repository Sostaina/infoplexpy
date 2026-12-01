"""Information theory on numpy arrays: entropy and mutual information in bits.

This subpackage depends only on numpy (SPEC §5.2).
"""

from __future__ import annotations

from enredado.information.entropy import discrete_entropy, histogram_entropy
from enredado.information.mutual import adjusted_mutual_information, mutual_information

__all__ = [
    "adjusted_mutual_information",
    "discrete_entropy",
    "histogram_entropy",
    "mutual_information",
]
