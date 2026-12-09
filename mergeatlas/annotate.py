"""Annotation record API alias module."""

from .annotation import (
    Annotation,
    TokenAnnotation,
    coerce_annotation,
    normalize_annotation,
)

__all__ = ['Annotation', 'TokenAnnotation', 'coerce_annotation',
           'normalize_annotation']
