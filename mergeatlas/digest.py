import hashlib
import json

def canonical(document):
    return json.dumps(document, ensure_ascii=True, separators=(',', ':'), sort_keys=True).encode('ascii')

def identity(document):
    return hashlib.sha256(canonical(document)).hexdigest()
