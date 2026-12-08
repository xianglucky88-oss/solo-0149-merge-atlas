from .lexicon import Lexicon
from .reserved import Reserved

FORMAT_VERSION = 1

def payload(lexicon):
    return {'version': FORMAT_VERSION, 'markers': list(lexicon.reserved.texts), 'merges': lexicon.pairs}

def restore(document):
    if not isinstance(document, dict) or set(document) != {'version', 'markers', 'merges'}:
        raise ValueError('invalid lexicon envelope')
    if type(document['version']) is not int or document['version'] != FORMAT_VERSION:
        raise ValueError('unsupported lexicon version')
    if not isinstance(document['markers'], list) or not isinstance(document['merges'], list):
        raise ValueError('invalid lexicon layout')
    if any(not isinstance(pair, list) for pair in document['merges']):
        raise ValueError('invalid merge layout')
    return Lexicon(Reserved(tuple(document['markers'])), tuple(tuple(pair) for pair in document['merges']))
