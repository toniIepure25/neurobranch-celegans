"""Connectome-constrained mechanistic benchmark for *C. elegans*.

This package is deliberately separate from the frozen NeuroBranch Studio.  It
asks a narrow, falsifiable question: does a structural connectome constraint
improve held-out animal prediction of whole-brain calcium dynamics?  A positive
or negative answer is a predictive result, not a causal or digital-twin claim.
"""

from neurobranch.mechanistic.data import MechanisticDataset, build_dataset, split_animals
from neurobranch.mechanistic.model import DynamicsModel, fit_ridge

__all__ = [
    "DynamicsModel",
    "MechanisticDataset",
    "build_dataset",
    "fit_ridge",
    "split_animals",
]
