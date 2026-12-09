"""Convenience module for annotation calibration.

The implementation lives in :mod:`mergeatlas.annotation` and
:mod:`mergeatlas.calibrated`; this module re-exports the public surface so
that ``from mergeatlas.calibration import ...`` keeps working.
"""

from .annotation import (
    Annotation,
    Calibration,
    PreferenceModel,
    PreferencePattern,
    TokenAnnotation,
    calibrate,
    build_calibration,
    calibrate_annotations,
    coerce_annotation,
    normalize_annotation,
)
from .calibrated import (
    AnnotatedBatcher,
    CalibratedPacker,
    CalibratedRow,
    Calibrator,
    Choice,
    UnbatchableRow,
    BatchTooLongError,
    calibrated_pack,
    candidate_distribution,
    distribution,
    sample_row,
    weighted_index,
)
from .lattice import Candidate, enumerate_candidates, minimum_tokens

CalibratorModel = Calibration

__all__ = [
    'Annotation', 'TokenAnnotation', 'Calibration', 'PreferenceModel',
    'PreferencePattern', 'CalibratorModel', 'calibrate', 'build_calibration',
    'calibrate_annotations', 'coerce_annotation', 'normalize_annotation',
    'Calibrator', 'AnnotatedBatcher', 'CalibratedPacker',
    'CalibratedRow', 'UnbatchableRow', 'Choice', 'BatchTooLongError',
    'calibrated_pack', 'candidate_distribution', 'distribution',
    'sample_row', 'weighted_index', 'Candidate', 'enumerate_candidates',
    'minimum_tokens',
]
