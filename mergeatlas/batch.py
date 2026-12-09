from .budget import budget
from .padding import pad

# Calibrated entry points are implemented in :mod:`mergeatlas.calibrated`;
# re-exported here so ``mergeatlas.batch`` offers both batching styles.
from .calibrated import (  # noqa: E402
    CalibratedRow,
    UnbatchableRow,
    calibrated_pack,
    sample_row,
)

pack_calibrated = calibrated_pack
pack_annotated = calibrated_pack
annotated_pack = calibrated_pack


def pack(texts, lexicon, width, *, truncate='right', annotations=None,
         calibration=None, rng=None, seed=None, on_unbatchable='result'):
    if type(width) is not int or width < 0 or truncate not in ('left', 'right'):
        raise ValueError('invalid batch budget')

    # Optional annotation-calibrated path.  Without a non-empty annotation
    # set or a prebuilt calibration the original deterministic truncating
    # packer below is used unchanged.
    if calibration is not None or annotations:
        return calibrated_pack(
            texts, lexicon, width,
            annotations=() if annotations is None else annotations,
            calibration=calibration, rng=rng, seed=seed,
            on_unbatchable=on_unbatchable,
        )

    rows = []
    for text in texts:
        kept, dropped = budget(text, lexicon, width, truncate)
        rows.append(pad(kept, width, dropped))
    return tuple(rows)
