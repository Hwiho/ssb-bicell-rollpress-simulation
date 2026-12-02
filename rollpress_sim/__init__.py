"""Hybrid L0 + discrepancy model for multi-stage roll pressing (and belt pressing) of solid-state bicells.

See README_SIM.md for the data contract, model assumptions and the command line workflow.
"""
from .params import ParamSet, ParamSpec
from .stack import LayerSpec, StackSpec, StackState
from .process import BeltStage, Options, RollStage, simulate

__all__ = ["ParamSet", "ParamSpec", "LayerSpec", "StackSpec", "StackState", "RollStage", "BeltStage",
           "Options", "simulate"]
__version__ = "0.1.3"
