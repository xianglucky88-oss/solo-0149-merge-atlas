"""Train and serve lossless byte-pair tokenizers."""
from .annotation import (
    Annotation,
    Calibration,
    PreferenceModel,
    SegmentationAnnotation,
    TokenAnnotation,
    LabeledCut,
    build_calibration,
    calibrate,
    calibrate_annotations,
    coerce_annotation,
)
from .artifact import load, save
from .batch import pack
from .calibrated import (
    AnnotatedBatcher,
    AnnotatedRow,
    BatchFailure,
    BatchTooLongError,
    CalibratedPacker,
    CalibratedRow,
    Calibrator,
    Choice,
    SampledRow,
    Unbatchable,
    UnbatchableRow,
    annotated_pack,
    calibrated_pack,
    candidate_distribution,
    distribution,
    pack_annotated,
    pack_calibrated,
    sample_pack,
    sample_row,
    split_outcomes,
    weighted_index,
)
from .decode import decode
from .encode import encode
from .lattice import (
    Candidate,
    enumerate_candidates,
    enumerate_segmentations,
    minimum_tokens,
    vocabulary_surfaces,
)
from .training import fit
from .weights import CorpusEntry

__all__ = [
    # Core library (existing contract).
    'CorpusEntry', 'fit', 'save', 'load', 'encode', 'decode', 'pack',
    # Annotation-calibrated segmentation and batching.
    'Annotation', 'TokenAnnotation', 'SegmentationAnnotation', 'LabeledCut',
    'Calibration', 'PreferenceModel',
    'calibrate', 'build_calibration', 'calibrate_annotations', 'coerce_annotation',
    'Candidate', 'enumerate_candidates', 'enumerate_segmentations',
    'minimum_tokens', 'vocabulary_surfaces',
    'CalibratedRow', 'SampledRow', 'AnnotatedRow', 'UnbatchableRow', 'Unbatchable',
    'BatchFailure', 'BatchTooLongError', 'Choice',
    'Calibrator', 'AnnotatedBatcher', 'CalibratedPacker',
    'calibrated_pack', 'pack_calibrated', 'pack_annotated', 'annotated_pack',
    'candidate_distribution', 'distribution',
    'sample_row', 'sample_pack', 'weighted_index', 'split_outcomes',
]
