"""Fused indexer Q/W prologue implemented with CATLASS Python DSL."""

from .kernel import clear_caches, compile_for_shape, run

__all__ = ["clear_caches", "compile_for_shape", "run"]
