import hmac
import json
from .digest import canonical, identity
from .schema import payload, restore

def save(lexicon):
    body = payload(lexicon)
    return canonical({'model': body, 'digest': identity(body)})

def load(blob):
    document = json.loads(blob)
    if not isinstance(document, dict) or set(document) != {'model', 'digest'}:
        raise ValueError('invalid artifact envelope')
    digest = document['digest']
    if not isinstance(digest, str) or not digest.isascii() or not hmac.compare_digest(digest, identity(document['model'])):
        raise ValueError('lexicon content digest mismatch')
    return restore(document['model'])
