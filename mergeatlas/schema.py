from .lexicon import Lexicon
from .reserved import Reserved

FORMAT_VERSION = 1
MARKED_VERSION = 2

def payload(lexicon):
    document = {'version': FORMAT_VERSION, 'markers': list(lexicon.reserved.texts),
                'merges': lexicon.pairs}
    if lexicon.reserved.explicit:
        document['version'] = MARKED_VERSION
        document['explicit'] = True
    return document

def restore(document):
    if not isinstance(document, dict):
        raise ValueError('invalid lexicon envelope')
    if set(document) == {'version', 'markers', 'merges'}:
        explicit = False
    elif set(document) == {'version', 'markers', 'merges', 'explicit'} and document['explicit'] is True:
        explicit = True
    else:
        raise ValueError('invalid lexicon envelope')
    version = MARKED_VERSION if explicit else FORMAT_VERSION
    if type(document['version']) is not int or document['version'] != version:
        raise ValueError('unsupported lexicon version')
    if not isinstance(document['markers'], list) or not isinstance(document['merges'], list):
        raise ValueError('invalid lexicon layout')
    if any(not isinstance(pair, list) for pair in document['merges']):
        raise ValueError('invalid merge layout')
    return Lexicon(Reserved(tuple(document['markers']), explicit=explicit),
                   tuple(tuple(pair) for pair in document['merges']))
