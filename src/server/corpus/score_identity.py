"""Score provenance is checked independently of the provider requested for this run."""
from hashlib import sha256
import json


def fingerprint(settings):
    encoded = json.dumps(settings, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)
    return sha256(encoded.encode('utf-8')).hexdigest()


def text_digest(text):
    if not isinstance(text, str):
        raise ValueError('Expected dialogue text')
    return sha256(text.encode('utf-8')).hexdigest()


def identity_matches(entry, expected_text, scorer):
    if not isinstance(entry, dict) or entry.get('text_sha256') != expected_text:
        return False
    provider, model = entry.get('provider'), entry.get('model')
    if provider == 'regex':
        if 'model' in entry:
            return False
    elif provider == 'ollama':
        if not isinstance(model, str) or not model.strip():
            return False
    else:
        return False
    return entry.get('scorer_sha256') == scorer(provider, model)
