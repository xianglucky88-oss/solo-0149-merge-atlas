from .lexicon import Lexicon
from .normalize import MODES, RAW, require_mode
from .reserved import Reserved

FORMAT_VERSION = 2
LEGACY_VERSION = 1


def payload(lexicon):
    return {'version': FORMAT_VERSION,
            'normalization': lexicon.normalization,
            'markers': list(lexicon.reserved.texts),
            'merges': lexicon.pairs}


def restore(document):
    if not isinstance(document, dict):
        raise ValueError('invalid lexicon envelope')
    if not isinstance(document.get('version'), int):
        raise ValueError('invalid lexicon envelope')
    version = document['version']
    if version == LEGACY_VERSION:
        if set(document) != {'version', 'markers', 'merges'}:
            raise ValueError('invalid lexicon envelope')
        normalization = RAW
    elif version == FORMAT_VERSION:
        if set(document) != {'version', 'normalization', 'markers', 'merges'}:
            raise ValueError('invalid lexicon envelope')
        normalization = document['normalization']
        if normalization not in MODES:
            raise ValueError('unknown normalization mode')
        require_mode(normalization)
    else:
        raise ValueError('unsupported lexicon version')
    if not isinstance(document['markers'], list) or not isinstance(document['merges'], list):
        raise ValueError('invalid lexicon layout')
    if any(not isinstance(pair, list) for pair in document['merges']):
        raise ValueError('invalid merge layout')
    return Lexicon(Reserved(tuple(document['markers'])),
                   tuple(tuple(pair) for pair in document['merges']),
                   normalization)
